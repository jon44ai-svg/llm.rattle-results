#!/usr/bin/env python3
"""Qwen4 (qwen4exp) loader engine candidate — s544, synthetic.

Layered read-only over s114's strict validator
(loader-qwen4/qwen4_validate.py). Adds what an engine/load path
needs beyond validation, Qwen4-specifically: four-quant kernel
dispatch with the Q5_K/Q8_0 missing-kernel fence (s321/s322),
decode active-bytes/token accounting (MoE used/count expert
discount, shared expert full, PLE gathered rows only, MTP zero),
and a deterministic parallel-load shard plan with repack/mmap
classification. No weights read, no inference claimed, no real
Qwen4 file read (download gated tonight).
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
from dataclasses import dataclass

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "loader-qwen4"))
sys.path.insert(0, os.path.join(_HERE, "..", "loader", "gguf"))
from gguf_ref import parse  # noqa: E402
from qwen4_validate import Qwen4Config, Qwen4Error, validate  # noqa: E402

F32, Q8_0, Q4_K, Q5_K, Q6_K, I8 = 0, 8, 12, 13, 14, 24
_QUANT_KERNEL = {Q4_K: "q4k", Q5_K: "q5k", Q6_K: "q6k", Q8_0: "q8_0"}
_MISSING = {Q5_K: "Q5_K (s321)", Q8_0: "Q8_0 (s322)"}
_ELEM = {F32: 4, I8: 1}
_BLK = re.compile(r"^blk\.(\d+)\.(.+)$")
# F32 roles that are projections (matvec), not norms/params/convs.
_F32_PROJ = ("attn_gate", "ssm_beta", "ssm_alpha", "ssm_beta_alpha",
             "indexer.q_proj", "indexer.k_proj", "ffn_gate_inp",
             "ple_key", "ple_value", "nextn.eh_proj")


@dataclass(frozen=True)
class Binding:
    name: str
    layer: int            # -1 global, >= n_layer dormant MTP
    role: str
    kernel: str
    dims: tuple
    type_id: int
    byte_size: int
    abs_offset: int
    slice_bytes: int      # per-expert stride for _exps stacks, else 0
    active_bytes: int     # decode bytes/token contribution
    blocked: bool         # kernel missing (Q5_K/Q8_0)
    load_mode: str        # "repack" | "mmap"


@dataclass(frozen=True)
class Shard:
    index: int
    names: tuple          # canonical sorted
    byte_size: int


@dataclass(frozen=True)
class EnginePlan:
    config: Qwen4Config
    bindings: tuple       # canonical (layer, name) order
    shards: tuple         # Shard, active tensors only
    dormant_names: tuple  # MTP tensors, never loaded/scheduled
    total_weight_bytes: int
    active_weight_bytes: int    # trunk+global (excl. dormant)
    dormant_weight_bytes: int
    decode_active_bytes: int    # per token, MoE-discounted
    repack_bytes: int
    mmap_bytes: int
    manifest_sha256: str


def _is_f32_proj(role: str) -> bool:
    return (role in _F32_PROJ or "_inject" in role
            or role.endswith(("_up", "_down", "_down_inject")))


def _kernel(name, role, dims, type_id, tied):
    if name == "token_embd.weight":
        return "logits_matvec" if tied else "embedding_gather"
    if name == "output.weight":
        return "logits_matvec"
    if name == "per_layer_token_embd.weight":
        return "ple_gather"
    if type_id in _QUANT_KERNEL:
        expert = len(dims) == 3 and role.endswith("_exps")
        return _QUANT_KERNEL[type_id] + ("_expert_matvec" if expert
                                         else "_matvec")
    if type_id == F32:
        return "f32_matvec" if _is_f32_proj(role) and len(dims) == 2 \
            else "f32_param"
    if type_id == I8:
        return "i8_param"
    raise Qwen4Error(f"tensor {name}: no candidate kernel for "
                     f"type_id {type_id}")  # validator fences first


def plan_engine(data: bytes, shards: int = 4,
                allow_missing: bool = False) -> EnginePlan:
    cfg = validate(data)  # Qwen4Error propagates named, no partial plan
    if type(shards) is not int or not (1 <= shards <= 64):
        raise Qwen4Error(f"shards={shards!r} not an int in [1, 64]")
    if cfg.kernel_missing and not allow_missing:
        raise Qwen4Error(
            "no rattle kernel yet for " + ", ".join(
                _MISSING[t] for t in (Q5_K, Q8_0)
                if _MISSING[t].split()[0] in cfg.kernel_missing)
            + "; strict plan rejects (allow_missing=True plans with "
              "those bindings flagged blocked)")
    g = parse(data)

    bindings = []
    for t in g.tensors:
        m = _BLK.match(t.name)
        layer = int(m.group(1)) if m else -1
        role = re.sub(r"\.(weight|bias)$", "",
                      m.group(2) if m else t.name)
        kernel = _kernel(t.name, role, t.dims, t.type_id,
                         cfg.tied_embeddings)
        expert = len(t.dims) == 3 and role.endswith("_exps")
        slice_bytes = 0
        if expert:
            if cfg.expert_count == 0 or t.byte_size % cfg.expert_count:
                raise Qwen4Error(
                    f"tensor {t.name}: byte_size {t.byte_size} not "
                    f"divisible by expert_count {cfg.expert_count}")
            slice_bytes = t.byte_size // cfg.expert_count
        if layer >= cfg.n_layer:
            active = 0                       # dormant MTP
        elif expert:
            active = slice_bytes * cfg.expert_used_count
        elif t.name == "per_layer_token_embd.weight":
            active = (cfg.ple_n_heads * cfg.ple_head_dim
                      * _ELEM[t.type_id])    # gathered rows only
        elif t.name == "token_embd.weight" and not cfg.tied_embeddings:
            if t.byte_size % cfg.vocab:
                raise Qwen4Error(f"tensor {t.name}: byte_size "
                                 f"{t.byte_size} not divisible by "
                                 f"vocab {cfg.vocab}")
            active = t.byte_size // cfg.vocab  # one embedding row
        else:
            active = t.byte_size             # incl. tied logits, shexp
        blocked = t.type_id in _MISSING
        load_mode = "repack" if kernel.startswith(("q4k_", "q6k_")) \
            or kernel == "logits_matvec" and t.type_id in (Q4_K, Q6_K) \
            else "mmap"
        bindings.append(Binding(
            name=t.name, layer=layer, role=role, kernel=kernel,
            dims=t.dims, type_id=t.type_id, byte_size=t.byte_size,
            abs_offset=t.abs_offset, slice_bytes=slice_bytes,
            active_bytes=active, blocked=blocked, load_mode=load_mode))
    bindings.sort(key=lambda b: (b.layer, b.name))
    bindings = tuple(bindings)
    if len({b.name for b in bindings}) != len(bindings):
        raise Qwen4Error("duplicate tensor binding")  # parse fences first

    # Deterministic LPT shard partition of active (non-dormant)
    # tensors: largest first, name tiebreak, least-loaded shard.
    active_b = [b for b in bindings if b.layer < cfg.n_layer]
    loads = [0] * shards
    members = [[] for _ in range(shards)]
    for b in sorted(active_b, key=lambda b: (-b.byte_size, b.name)):
        i = min(range(shards), key=lambda j: (loads[j], j))
        members[i].append(b.name)
        loads[i] += b.byte_size
    shard_tuple = tuple(Shard(index=i, names=tuple(sorted(members[i])),
                              byte_size=loads[i])
                        for i in range(shards))

    total = sum(b.byte_size for b in bindings)
    dormant = sum(b.byte_size for b in bindings
                  if b.layer >= cfg.n_layer)
    manifest = hashlib.sha256("\n".join(
        f"{b.name}|{b.dims}|{b.type_id}|{b.role}|{b.kernel}|"
        f"{b.active_bytes}|{b.load_mode}"
        for b in sorted(bindings, key=lambda b: b.name)
    ).encode()).hexdigest()
    return EnginePlan(
        config=cfg, bindings=bindings, shards=shard_tuple,
        dormant_names=tuple(sorted(
            b.name for b in bindings if b.layer >= cfg.n_layer)),
        total_weight_bytes=total,
        active_weight_bytes=total - dormant,
        dormant_weight_bytes=dormant,
        decode_active_bytes=sum(b.active_bytes for b in bindings),
        repack_bytes=sum(b.byte_size for b in bindings
                         if b.load_mode == "repack"),
        mmap_bytes=sum(b.byte_size for b in bindings
                       if b.load_mode == "mmap"),
        manifest_sha256=manifest)
