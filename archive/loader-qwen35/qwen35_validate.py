#!/usr/bin/env python3
"""Strict Qwen3.5 (arch "qwen35") GGUF loader/validator — s106.

Synthetic/no-download slice: validates metadata + tensor directory
against the contract in README.md (llama.cpp qwen35.cpp +
conversion/qwen.py derived, no real file read). Reuses the reference
GGUF parser in loader/gguf/gguf_ref.py for format-level checks
(magic, bounds, overlap, alignment, duplicate names/keys); this
module adds the architecture layer: required keys with strict types,
hybrid layer kinds, exact tensor sets/shapes/types, no extras, no
unknown qwen35.* semantic keys (arch-audit H6 lesson).

It does not run inference and does not claim engine support: types
are fenced to what llm.rattle kernels dispatch today (F32 norms /
small ssm tensors, Q4_K/Q6_K matvec, quantized ne0 % 256 == 0).
Norm weights are stored +1 by the converter except ssm_norm
(config.norm_plus_one); values are not inspected here.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "loader", "gguf"))
from gguf_ref import GgufError, parse  # noqa: E402

F32, Q4_K, Q6_K = 0, 12, 14
ARCH = "qwen35"
P = ARCH + "."

REQUIRED_U32 = [
    "context_length", "embedding_length", "block_count",
    "feed_forward_length", "attention.head_count",
    "attention.head_count_kv", "attention.key_length",
    "rope.dimension_count", "ssm.conv_kernel", "ssm.inner_size",
    "ssm.state_size", "ssm.time_step_rank", "ssm.group_count",
]
OPTIONAL_U32 = ["attention.value_length", "full_attention_interval",
                "nextn_predict_layers"]
REQUIRED_F32 = ["attention.layer_norm_rms_epsilon", "rope.freq_base"]
ALLOWED_KEYS = {P + k for k in REQUIRED_U32 + OPTIONAL_U32 + REQUIRED_F32} | {
    P + "rope.dimension_sections", P + "attention.recurrent_layers",
}


class Qwen35Error(ValueError):
    pass


@dataclass(frozen=True)
class Qwen35Config:
    context_length: int
    embedding_length: int
    block_count: int          # trunk + nextn, as stored
    n_layer: int              # trunk layers
    n_nextn: int
    feed_forward_length: int
    head_count: int
    head_count_kv: int
    key_length: int
    value_length: int
    rms_eps: float
    rope_freq_base: float
    rope_dimension_count: int
    rope_dimension_sections: tuple
    full_attention_interval: int
    recurrent: tuple          # per trunk layer, True = gated delta net
    ssm_conv_kernel: int
    ssm_inner_size: int
    ssm_state_size: int
    ssm_time_step_rank: int   # n_v_heads
    ssm_group_count: int      # n_k_heads
    key_dim: int
    value_dim: int
    conv_dim: int
    vocab: int
    tied_embeddings: bool
    norm_plus_one: bool = True  # except ssm_norm (converter rule)


def _u32(md, key, required=True, default=None):
    if P + key not in md:
        if required:
            raise Qwen35Error(f"metadata {P + key} missing")
        return default
    v = md[P + key]
    if type(v) is not int or not (0 < v <= 0xFFFFFFFF):
        raise Qwen35Error(f"metadata {P + key}={v!r} not a positive u32")
    return v


def _f32(md, key):
    if P + key not in md:
        raise Qwen35Error(f"metadata {P + key} missing")
    v = md[P + key]
    if type(v) is not float:
        raise Qwen35Error(f"metadata {P + key}={v!r} not f32")
    return v


def validate(data: bytes) -> Qwen35Config:
    try:
        g = parse(data)
    except GgufError as e:
        raise Qwen35Error(f"gguf format: {e}") from e
    md = g.metadata

    arch = md.get("general.architecture")
    if arch != ARCH:
        raise Qwen35Error(
            f'general.architecture is {arch!r}, expected "qwen35" '
            "(qwen35moe/qwen3 are separate loaders)")
    for key in md:
        if key.startswith(P) and key not in ALLOWED_KEYS:
            raise Qwen35Error(
                f"unknown semantic metadata {key} (unimplemented; "
                "refusing to silently ignore it)")

    v = {k: _u32(md, k) for k in REQUIRED_U32}
    value_length = _u32(md, "attention.value_length", False,
                        v["attention.key_length"])
    interval = _u32(md, "full_attention_interval", False, 4)
    n_nextn = _u32(md, "nextn_predict_layers", False, 0)
    eps = _f32(md, "attention.layer_norm_rms_epsilon")
    theta = _f32(md, "rope.freq_base")
    if not (0.0 < eps < 1.0):
        raise Qwen35Error(f"layer_norm_rms_epsilon {eps} not in (0,1)")
    if not (0.0 < theta < 1e30):
        raise Qwen35Error(f"rope.freq_base {theta} not in (0,1e30)")

    h, layers_all, ffn = (v["embedding_length"], v["block_count"],
                          v["feed_forward_length"])
    nq, nkv, d = (v["attention.head_count"], v["attention.head_count_kv"],
                  v["attention.key_length"])
    if nkv > nq or nq % nkv:
        raise Qwen35Error(f"head_count {nq} not a multiple of head_count_kv {nkv}")
    if value_length != d:
        raise Qwen35Error(f"value_length {value_length} != key_length {d} (unsupported)")
    if d % 2:
        raise Qwen35Error(f"key_length {d} is odd (RoPE pairs need even head_dim)")
    rope_dim = v["rope.dimension_count"]
    if rope_dim % 2 or rope_dim > d:
        raise Qwen35Error(
            f"rope.dimension_count {rope_dim} not even/<= key_length {d} "
            "(partial RoPE)")
    sections = md.get(P + "rope.dimension_sections")
    if (not isinstance(sections, list) or len(sections) != 4
            or any(type(s) is not int or s < 0 for s in sections)):
        raise Qwen35Error(
            f"rope.dimension_sections {sections!r} not 4 non-negative ints")
    if sum(sections) != rope_dim // 2:
        raise Qwen35Error(
            f"rope.dimension_sections sum {sum(sections)} != "
            f"rope.dimension_count/2 {rope_dim // 2} (interleaved M-RoPE)")

    conv_k, inner, state = v["ssm.conv_kernel"], v["ssm.inner_size"], v["ssm.state_size"]
    n_v, n_k = v["ssm.time_step_rank"], v["ssm.group_count"]
    if inner != state * n_v:
        raise Qwen35Error(
            f"ssm.inner_size {inner} != ssm.state_size*ssm.time_step_rank "
            f"{state}*{n_v} (value head dim must equal key head dim)")
    key_dim, value_dim = state * n_k, state * n_v
    conv_dim = 2 * key_dim + value_dim

    if n_nextn >= layers_all:
        raise Qwen35Error(
            f"nextn_predict_layers {n_nextn} >= block_count {layers_all}")
    n_layer = layers_all - n_nextn

    # Layer kinds: recurrent_layers array overrides the interval rule.
    if P + "attention.recurrent_layers" in md:
        rec = md[P + "attention.recurrent_layers"]
        if (not isinstance(rec, list) or len(rec) != layers_all
                or any(not (type(x) is bool or x in (0, 1)) for x in rec)):
            raise Qwen35Error(
                f"attention.recurrent_layers len/type mismatch vs "
                f"block_count {layers_all}: {rec!r:.80}")
        if any(rec[n_layer:]):
            raise Qwen35Error("nextn/MTP layers must be non-recurrent")
        recurrent = tuple(bool(x) for x in rec[:n_layer])
    else:
        if interval < 1:
            raise Qwen35Error("full_attention_interval must be >= 1")
        recurrent = tuple((i + 1) % interval != 0 for i in range(n_layer))

    tensors = {t.name: t for t in g.tensors}
    expected = {}

    def expect(name, dims, kind):
        """kind: 'f32' small/norm tensor, 'matvec' Q4_K/Q6_K."""
        expected[name] = (dims, kind)

    embd = tensors.get("token_embd.weight")
    if embd is None or len(embd.dims) != 2 or embd.dims[0] != h:
        raise Qwen35Error(
            f"token_embd.weight dims={getattr(embd, 'dims', None)} "
            f"expected ({h},vocab)")
    vocab = embd.dims[1]
    expect("token_embd.weight", (h, vocab), "matvec")
    expect("output_norm.weight", (h,), "f32")
    tied = "output.weight" not in tensors
    if not tied:
        expect("output.weight", (h, vocab), "matvec")

    def full_attn(p):
        # attn_q carries query + sigmoid output gate: 2*nq*d rows.
        # Fused attn_qkv XOR separate q/k/v (llama.cpp create_tensor_qkv).
        fused, separate = p + "attn_qkv.weight", p + "attn_q.weight"
        if fused in tensors and separate in tensors:
            raise Qwen35Error(f"{p}attn_qkv and attn_q both present (ambiguous)")
        if fused in tensors:
            expect(fused, (h, 2 * nq * d + 2 * nkv * d), "matvec")
        else:
            expect(separate, (h, 2 * nq * d), "matvec")
            expect(p + "attn_k.weight", (h, nkv * d), "matvec")
            expect(p + "attn_v.weight", (h, nkv * d), "matvec")
        expect(p + "attn_output.weight", (nq * d, h), "matvec")
        expect(p + "attn_q_norm.weight", (d,), "f32")
        expect(p + "attn_k_norm.weight", (d,), "f32")

    def linear_attn(p):
        fused, separate = p + "attn_qkv_gate.weight", p + "attn_qkv.weight"
        if fused in tensors and separate in tensors:
            raise Qwen35Error(f"{p}attn_qkv_gate and attn_qkv both present (ambiguous)")
        if fused in tensors:
            expect(fused, (h, 2 * key_dim + 2 * value_dim), "matvec")
            if p + "attn_gate.weight" in tensors:
                raise Qwen35Error(f"{p}attn_gate present beside fused attn_qkv_gate")
        else:
            expect(separate, (h, 2 * key_dim + value_dim), "matvec")
            expect(p + "attn_gate.weight", (h, value_dim), "matvec")
        expect(p + "ssm_conv1d.weight", (conv_k, conv_dim), "f32")
        expect(p + "ssm_dt.bias", (n_v,), "f32")
        expect(p + "ssm_a", (n_v,), "f32")
        cat, beta = p + "ssm_beta_alpha.weight", p + "ssm_beta.weight"
        if cat in tensors and beta in tensors:
            raise Qwen35Error(f"{p}ssm_beta_alpha and ssm_beta both present (ambiguous)")
        if cat in tensors:
            expect(cat, (h, 2 * n_v), "matvec")
            if p + "ssm_alpha.weight" in tensors:
                raise Qwen35Error(f"{p}ssm_alpha present beside fused ssm_beta_alpha")
        else:
            expect(beta, (h, n_v), "matvec")
            expect(p + "ssm_alpha.weight", (h, n_v), "matvec")
        expect(p + "ssm_norm.weight", (state,), "f32")
        expect(p + "ssm_out.weight", (value_dim, h), "matvec")

    def block(i, kind):
        p = f"blk.{i}."
        expect(p + "attn_norm.weight", (h,), "f32")
        # post_attention_norm is the pre-FFN norm on qwen35 (not ffn_norm).
        expect(p + "post_attention_norm.weight", (h,), "f32")
        if kind == "linear":
            linear_attn(p)
        else:
            full_attn(p)
        expect(p + "ffn_gate.weight", (h, ffn), "matvec")
        expect(p + "ffn_up.weight", (h, ffn), "matvec")
        expect(p + "ffn_down.weight", (ffn, h), "matvec")
        if kind == "mtp":
            expect(p + "nextn.eh_proj.weight", (2 * h, h), "matvec")
            expect(p + "nextn.enorm.weight", (h,), "f32")
            expect(p + "nextn.hnorm.weight", (h,), "f32")
            for opt, dims, kind2 in [
                    ("nextn.embed_tokens.weight", (h, vocab), "matvec"),
                    ("nextn.shared_head_head.weight", (h, vocab), "matvec"),
                    ("nextn.shared_head_norm.weight", (h,), "f32")]:
                if p + opt in tensors:
                    expect(p + opt, dims, kind2)

    for i in range(n_layer):
        block(i, "linear" if recurrent[i] else "full")
    for i in range(n_layer, layers_all):
        block(i, "mtp")

    for name, (dims, kind) in expected.items():
        t = tensors.get(name)
        if t is None:
            raise Qwen35Error(f"missing tensor {name}")
        if t.dims != dims:
            raise Qwen35Error(f"tensor {name} dims={t.dims} expected {dims}")
        if kind == "f32" and t.type_id != F32:
            raise Qwen35Error(f"tensor {name} ggml type {t.type_id}, expected F32(0)")
        if kind == "matvec":
            if t.type_id not in (Q4_K, Q6_K):
                raise Qwen35Error(
                    f"tensor {name} ggml type {t.type_id}, engine dispatches "
                    "only Q4_K(12)/Q6_K(14) matvec here")
            if dims[0] % 256:
                raise Qwen35Error(
                    f"tensor {name} shape policy: quantized ne0={dims[0]} "
                    "not a multiple of 256 (K block)")
    for name in tensors:
        if name not in expected:
            raise Qwen35Error(f"unexpected tensor {name}")

    # Tokenizer fences (s107 owns the template diff itself).
    model = md.get("tokenizer.ggml.model")
    if model is not None and model != "gpt2":
        raise Qwen35Error(f'tokenizer.ggml.model is {model!r}, expected "gpt2"')
    pre = md.get("tokenizer.ggml.pre")
    if pre is not None and pre != "qwen2":
        raise Qwen35Error(f'tokenizer.ggml.pre is {pre!r}, expected "qwen2"')
    tokens = md.get("tokenizer.ggml.tokens")
    if tokens is not None and (not isinstance(tokens, list)
                               or not tokens or len(tokens) > vocab):
        raise Qwen35Error(
            f"tokenizer.ggml.tokens len={len(tokens) if isinstance(tokens, list) else tokens!r} vs vocab {vocab}")
    for k in ("bos_token_id", "eos_token_id"):
        x = md.get(f"tokenizer.ggml.{k}")
        if x is not None and (type(x) is not int or not (0 <= x < vocab)):
            raise Qwen35Error(f"tokenizer.ggml.{k} {x!r} not in [0,vocab={vocab})")

    return Qwen35Config(
        context_length=v["context_length"], embedding_length=h,
        block_count=layers_all, n_layer=n_layer, n_nextn=n_nextn,
        feed_forward_length=ffn, head_count=nq, head_count_kv=nkv,
        key_length=d, value_length=value_length, rms_eps=eps,
        rope_freq_base=theta, rope_dimension_count=rope_dim,
        rope_dimension_sections=tuple(sections),
        full_attention_interval=interval, recurrent=recurrent,
        ssm_conv_kernel=conv_k, ssm_inner_size=inner, ssm_state_size=state,
        ssm_time_step_rank=n_v, ssm_group_count=n_k, key_dim=key_dim,
        value_dim=value_dim, conv_dim=conv_dim, vocab=vocab,
        tied_embeddings=tied)


def validate_file(path):
    with open(path, "rb") as f:
        return validate(f.read())


if __name__ == "__main__":
    try:
        cfg = validate_file(sys.argv[1])
    except Qwen35Error as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
    print(cfg)
