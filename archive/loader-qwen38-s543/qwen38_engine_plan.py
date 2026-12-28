#!/usr/bin/env python3
"""Qwen3.8 (qwen4exp) loader engine candidate — s543, synthetic.

Layered read-only over s110's strict validator
(loader-qwen38/qwen38_validate.py): validate() proves the file is a
coherent qwen4exp GGUF; plan_engine() turns it into the deterministic
binding plan an engine loads from — every tensor bound exactly once
to a role + kernel dispatch, per-layer op schedule, exact active /
dormant (MTP) weight-byte accounting, and exact state-byte formulas
(KV, QSA indexer cache, GDN state, conv state, HC residual) at a
requested context. No weights are read, no inference is claimed, no
real Qwen3.8 file was read (download gated).

Engine fences stricter than the validator (reject named, never plan
around silently): per_layer_token_embd.scale present (implies an FP8
PLE table; candidate has no dequant kernel), general.alignment < 32
(candidate SIMD loads assume 32-aligned tensor offsets), requested
ctx outside [indexer_top_k, context_length]. MTP/nextn tensors are
bound and accounted as dormant, never scheduled.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
from dataclasses import dataclass

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "loader-qwen38"))
sys.path.insert(0, os.path.join(_HERE, "..", "loader", "gguf"))
from gguf_ref import parse  # noqa: E402
from qwen38_validate import Qwen38Config, Qwen38Error, validate  # noqa: E402

F32, Q4_K, Q6_K = 0, 12, 14
MIN_ALIGNMENT = 32
_BLK = re.compile(r"^blk\.(\d+)\.(.+)$")
# F32 tensors that are projections (matvec), not params/norms/convs.
_F32_PROJ = ("attn_gate", "ssm_beta", "ssm_alpha", "ssm_beta_alpha",
             "indexer.q_proj", "indexer.k_proj", "ffn_gate_inp",
             "ple_key", "ple_value")


@dataclass(frozen=True)
class Binding:
    name: str
    layer: int          # -1 = global, >= n_layer = dormant MTP block
    role: str
    kernel: str
    dims: tuple
    type_id: int
    byte_size: int
    abs_offset: int
    slice_bytes: int    # per-expert stride for 3D expert tensors, else 0


@dataclass(frozen=True)
class LayerPlan:
    index: int
    kind: str           # "linear" (gated delta net) | "full" (QSA attn)
    ops: tuple
    weight_bytes: int
    kv_bytes: int
    indexer_bytes: int
    gdn_state_bytes: int
    conv_state_bytes: int


@dataclass(frozen=True)
class EnginePlan:
    config: Qwen38Config
    ctx: int
    kv: str             # "f32" | "f16"
    bindings: tuple     # Binding, canonical (layer, name) order
    layers: tuple       # LayerPlan, trunk only (MTP never scheduled)
    total_weight_bytes: int
    active_weight_bytes: int
    dormant_weight_bytes: int
    hc_residual_bytes: int   # per token, decode
    manifest_sha256: str     # canonical, directory-order independent

    @property
    def state_bytes(self) -> int:
        return sum(l.kv_bytes + l.indexer_bytes + l.gdn_state_bytes
                   + l.conv_state_bytes for l in self.layers)


def _kernel(name: str, role: str, dims: tuple, type_id: int) -> str:
    if name == "token_embd.weight":
        return "embedding_gather"
    if name == "output.weight":
        return "logits_matvec"
    if name == "per_layer_token_embd.weight":
        return "ple_gather"
    if len(dims) == 3 and role.endswith("_exps"):  # expert stack
        return {Q4_K: "q4k_expert_matvec",
                Q6_K: "q6k_expert_matvec"}[type_id]
    if type_id == Q4_K:
        return "q4k_matvec"
    if type_id == Q6_K:
        return "q6k_matvec"
    if type_id == F32:
        proj = role in _F32_PROJ or role.endswith("_inject")
        return "f32_matvec" if proj and len(dims) == 2 else "f32_param"
    raise Qwen38Error(f"tensor {name}: no candidate kernel for "
                      f"type_id {type_id}")  # validator fences first


def plan_engine(data: bytes, ctx: int = 4096, kv: str = "f32") -> EnginePlan:
    cfg = validate(data)  # Qwen38Error propagates named, no partial plan
    if kv not in ("f32", "f16"):
        raise Qwen38Error(f"kv={kv!r} not in ('f32', 'f16')")
    if type(ctx) is not int or ctx <= 0:
        raise Qwen38Error(f"ctx={ctx!r} not a positive int")
    if ctx > cfg.context_length:
        raise Qwen38Error(f"ctx {ctx} > context_length {cfg.context_length}")
    if ctx < cfg.indexer_top_k:
        raise Qwen38Error(f"ctx {ctx} < indexer_top_k {cfg.indexer_top_k}")
    g = parse(data)
    if g.alignment < MIN_ALIGNMENT:
        raise Qwen38Error(f"general.alignment {g.alignment} < "
                          f"{MIN_ALIGNMENT}: candidate SIMD loads assume "
                          f"32-aligned tensor offsets")
    names = {t.name for t in g.tensors}
    if "per_layer_token_embd.scale" in names:
        raise Qwen38Error("per_layer_token_embd.scale present: implies "
                          "FP8 PLE table, no dequant kernel in candidate")

    bindings = []
    for t in g.tensors:
        m = _BLK.match(t.name)
        layer = int(m.group(1)) if m else -1
        role = (m.group(2) if m else t.name)
        role = re.sub(r"\.(weight|bias)$", "", role)
        slice_bytes = 0
        if len(t.dims) == 3 and role.endswith("_exps"):
            if cfg.n_expert == 0 or t.byte_size % cfg.n_expert:
                raise Qwen38Error(f"tensor {t.name}: byte_size "
                                  f"{t.byte_size} not divisible by "
                                  f"n_expert {cfg.n_expert}")
            slice_bytes = t.byte_size // cfg.n_expert
        bindings.append(Binding(
            name=t.name, layer=layer, role=role,
            kernel=_kernel(t.name, role, t.dims, t.type_id),
            dims=t.dims, type_id=t.type_id, byte_size=t.byte_size,
            abs_offset=t.abs_offset, slice_bytes=slice_bytes))
    bindings.sort(key=lambda b: (b.layer, b.name))
    bindings = tuple(bindings)
    if len({b.name for b in bindings}) != len(bindings):
        raise Qwen38Error("duplicate tensor binding")  # parse fences first

    kv_elem = 4 if kv == "f32" else 2
    pooled = -(-ctx // cfg.indexer_kpool) if cfg.indexer_kpool else ctx
    layers = []
    for i in range(cfg.n_layer):
        linear = bool(cfg.recurrent[i])
        ops = ["hc_attn"]
        if linear:
            ops.append("gdn")
        else:
            ops += ["indexer", "qsa_attn"]
        if i == cfg.ple_layer:
            ops.append("ple")
        ops += ["hc_ffn", "moe" if cfg.n_expert else "dense_ffn"]
        layers.append(LayerPlan(
            index=i, kind="linear" if linear else "full", ops=tuple(ops),
            weight_bytes=sum(b.byte_size for b in bindings if b.layer == i),
            kv_bytes=0 if linear else
                ctx * cfg.head_count_kv * cfg.key_length * 2 * kv_elem,
            indexer_bytes=0 if linear else
                pooled * cfg.indexer_key_length * 4,
            gdn_state_bytes=cfg.ssm_time_step_rank
                * cfg.ssm_state_size ** 2 * 4 if linear else 0,
            conv_state_bytes=(cfg.ssm_conv_kernel - 1) * cfg.conv_dim * 4
                if linear else 0))

    total = sum(b.byte_size for b in bindings)
    dormant = sum(b.byte_size for b in bindings if b.layer >= cfg.n_layer)
    manifest = hashlib.sha256("\n".join(
        f"{b.name}|{b.dims}|{b.type_id}|{b.role}|{b.kernel}"
        for b in sorted(bindings, key=lambda b: b.name)
    ).encode()).hexdigest()
    return EnginePlan(
        config=cfg, ctx=ctx, kv=kv, bindings=bindings,
        layers=tuple(layers), total_weight_bytes=total,
        active_weight_bytes=total - dormant, dormant_weight_bytes=dormant,
        hc_residual_bytes=cfg.hc_dim * 4, manifest_sha256=manifest)
