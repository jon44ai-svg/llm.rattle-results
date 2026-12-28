#!/usr/bin/env python3
"""Strict Qwen4 (arch "qwen4exp") GGUF loader/validator — s114.

Synthetic/no-download slice (Jon 2026-12-28: no Qwen4 download
tonight): validates metadata + tensor directory against README.md
(llama.cpp qwen4exp.cpp + conversion/qwen4exp.py derived, no real
file read). Reuses loader/gguf/gguf_ref.py for format checks; adds
the arch layer: HC modules instead of layer norms, hybrid linear/
full layers, QSA indexer on full layers, MoE+shared expert (dense
fallback), optional PLE n-gram module, nextn/MTP block, tokenizer
pre fence (qwen4 = tiktoken/ignore_merges, qwen35 = BPE merges).

No inference, no engine-support claim. Matvec types fenced to Jon's
four quants Q4_K/Q5_K/Q6_K/Q8_0; config.kernel_missing flags types
llm.rattle cannot dispatch yet (Q5_K s321, Q8_0 s322). Norm gammas
are stored folded (1+w) by the converter; values not inspected.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "loader", "gguf"))
from gguf_ref import GgufError, parse  # noqa: E402

F32, Q8_0, Q4_K, Q5_K, Q6_K, I8 = 0, 8, 12, 13, 14, 24
MATVEC = {Q4_K: "Q4_K", Q5_K: "Q5_K", Q6_K: "Q6_K", Q8_0: "Q8_0"}
KERNEL_MISSING = {"Q5_K", "Q8_0"}  # s321 / s322
ARCH = "qwen4exp"
P = ARCH + "."

REQUIRED_U32 = [
    "context_length", "embedding_length", "block_count",
    "feed_forward_length", "attention.head_count",
    "attention.head_count_kv", "attention.key_length",
    "rope.dimension_count", "ssm.conv_kernel", "ssm.inner_size",
    "ssm.state_size", "ssm.time_step_rank", "ssm.group_count",
    "hyper_connection.count", "hyper_connection.low_rank",
    "attention.indexer.head_count", "attention.indexer.key_length",
    "attention.indexer.top_k",
]
OPTIONAL_U32 = ["attention.value_length", "full_attention_interval",
                "nextn_predict_layers", "expert_count",
                "expert_used_count", "expert_shared_feed_forward_length"]
REQUIRED_F32 = ["attention.layer_norm_rms_epsilon", "rope.freq_base"]
PLE_U32 = ["ple.ngram_size", "ple.heads_per_ngram", "ple.conv_kernel",
           "ple.eos_token_id", "embedding_length_per_layer_input"]
ALLOWED_KEYS = {P + k for k in REQUIRED_U32 + OPTIONAL_U32
                + REQUIRED_F32 + PLE_U32} | {
    P + k for k in ("rope.dimension_sections",
                    "attention.recurrent_layers",
                    "attention.compress_ratios",
                    "expert_feed_forward_length", "ple.layers",
                    "ple.layer_multipliers", "ple.head_offsets",
                    "ple.head_vocab_sizes", "ple.image_token_id")}


class Qwen4Error(ValueError):
    pass


@dataclass(frozen=True)
class Qwen4Config:
    context_length: int
    embedding_length: int
    block_count: int
    n_layer: int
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
    recurrent: tuple
    ssm_conv_kernel: int
    ssm_inner_size: int
    ssm_state_size: int
    ssm_time_step_rank: int
    ssm_group_count: int
    key_dim: int
    value_dim: int
    conv_dim: int
    hc_count: int
    hc_low_rank: int
    hc_dim: int
    indexer_head_count: int
    indexer_key_length: int
    indexer_top_k: int
    compress_ratios: tuple     # per stored block, 0 = linear/dense
    indexer_kpool: int
    expert_count: int          # 0 = dense
    expert_used_count: int
    expert_feed_forward_length: tuple  # per stored block
    expert_shared_feed_forward_length: int
    ple_layer: int             # -1 = no PLE
    ple_ngram_size: int
    ple_n_heads: int
    ple_head_dim: int
    ple_rows: int
    vocab: int
    tied_embeddings: bool
    tokenizer_pre: object      # "qwen4" | "qwen35" | None (absent)
    quant_types: tuple         # matvec ggml types present, sorted
    kernel_missing: tuple      # subset with no rattle kernel yet


def _u32(md, key, required=True, default=None):
    if P + key not in md:
        if required:
            raise Qwen4Error(f"metadata {P + key} missing")
        return default
    v = md[P + key]
    if type(v) is not int or not (0 < v <= 0xFFFFFFFF):
        raise Qwen4Error(f"metadata {P + key}={v!r} not a positive u32")
    return v


def _f32(md, key):
    if P + key not in md:
        raise Qwen4Error(f"metadata {P + key} missing")
    v = md[P + key]
    if type(v) is not float:
        raise Qwen4Error(f"metadata {P + key}={v!r} not f32")
    return v


def _int_list(md, key, what):
    v = md.get(P + key)
    if (not isinstance(v, list)
            or any(type(x) is not int or x < 0 for x in v)):
        raise Qwen4Error(f"{what} {P + key} not a list of non-negative ints")
    return v


def validate(data: bytes) -> Qwen4Config:
    try:
        g = parse(data)
    except GgufError as e:
        raise Qwen4Error(f"gguf format: {e}") from e
    md = g.metadata

    arch = md.get("general.architecture")
    if arch != ARCH:
        raise Qwen4Error(
            f'general.architecture is {arch!r}, expected "qwen4exp" '
            "(qwen35/qwen35moe/qwen3 are separate loaders)")
    for key in md:
        if key.startswith(P) and key not in ALLOWED_KEYS:
            raise Qwen4Error(
                f"unknown semantic metadata {key} (unimplemented; "
                "refusing to silently ignore it)")

    v = {k: _u32(md, k) for k in REQUIRED_U32}
    value_length = _u32(md, "attention.value_length", False,
                        v["attention.key_length"])
    interval = _u32(md, "full_attention_interval", False, 4)
    n_nextn = md.get(P + "nextn_predict_layers", 0)
    if type(n_nextn) is not int or n_nextn < 0:
        raise Qwen4Error(f"nextn_predict_layers {n_nextn!r} not a u32")
    eps, theta = _f32(md, REQUIRED_F32[0]), _f32(md, REQUIRED_F32[1])
    if not (0.0 < eps < 1.0):
        raise Qwen4Error(f"layer_norm_rms_epsilon {eps} not in (0,1)")
    if not (0.0 < theta < 1e30):
        raise Qwen4Error(f"rope.freq_base {theta} not in (0,1e30)")

    h, layers_all, ffn = (v["embedding_length"], v["block_count"],
                          v["feed_forward_length"])
    nq, nkv, d = (v["attention.head_count"],
                  v["attention.head_count_kv"], v["attention.key_length"])
    if nkv > nq or nq % nkv:
        raise Qwen4Error(f"head_count {nq} not a multiple of head_count_kv {nkv}")
    if value_length != d:
        raise Qwen4Error(f"value_length {value_length} != key_length {d} (unsupported)")
    if d % 2:
        raise Qwen4Error(f"key_length {d} is odd (RoPE pairs need even head_dim)")
    rope_dim = v["rope.dimension_count"]
    if rope_dim % 2 or rope_dim > d:
        raise Qwen4Error(
            f"rope.dimension_count {rope_dim} not even/<= key_length {d} (partial RoPE)")
    sections = md.get(P + "rope.dimension_sections")
    if (not isinstance(sections, list) or len(sections) != 4
            or any(type(s) is not int or s < 0 for s in sections)):
        raise Qwen4Error(f"rope.dimension_sections {sections!r} not 4 non-negative ints")
    if sum(sections) != rope_dim // 2:
        raise Qwen4Error(
            f"rope.dimension_sections sum {sum(sections)} != "
            f"rope.dimension_count/2 {rope_dim // 2} (interleaved M-RoPE)")

    conv_k, inner, state = (v["ssm.conv_kernel"], v["ssm.inner_size"],
                            v["ssm.state_size"])
    n_v, n_k = v["ssm.time_step_rank"], v["ssm.group_count"]
    if inner != state * n_v:
        raise Qwen4Error(
            f"ssm.inner_size {inner} != ssm.state_size*ssm.time_step_rank {state}*{n_v}")
    key_dim, value_dim = state * n_k, state * n_v
    conv_dim = 2 * key_dim + value_dim

    hc, hc_lr = v["hyper_connection.count"], v["hyper_connection.low_rank"]
    if hc <= 1:
        raise Qwen4Error(
            f"hyper_connection.count {hc} must be > 1 (nothing to mix)")
    hc_dim = hc * h

    idx_heads = v["attention.indexer.head_count"]
    idx_dim = v["attention.indexer.key_length"]
    idx_topk = v["attention.indexer.top_k"]

    if n_nextn >= layers_all:
        raise Qwen4Error(f"nextn_predict_layers {n_nextn} >= block_count {layers_all}")
    n_layer = layers_all - n_nextn

    if P + "attention.recurrent_layers" in md:
        rec = md[P + "attention.recurrent_layers"]
        if (not isinstance(rec, list) or len(rec) != layers_all
                or any(not (type(x) is bool or x in (0, 1)) for x in rec)):
            raise Qwen4Error(
                f"attention.recurrent_layers len/type mismatch vs block_count {layers_all}")
        if any(rec[n_layer:]):
            raise Qwen4Error("nextn/MTP layers must be non-recurrent")
        recurrent = tuple(bool(x) for x in rec[:n_layer])
    else:
        recurrent = tuple((i + 1) % interval != 0 for i in range(n_layer))
    is_recr = recurrent + (False,) * n_nextn

    # QSA compress ratios: converter writes ratio on full layers, 0 else.
    if P + "attention.compress_ratios" in md:
        ratios = _int_list(md, "attention.compress_ratios", "metadata")
        if len(ratios) != layers_all:
            raise Qwen4Error(
                f"attention.compress_ratios len {len(ratios)} != block_count {layers_all}")
        for i, r in enumerate(ratios):
            if is_recr[i] and r != 0:
                raise Qwen4Error(f"compress_ratios[{i}]={r} on a linear layer")
            if not is_recr[i] and r == 0:
                raise Qwen4Error(f"compress_ratios[{i}]=0 on a full-attention layer")
        nonzero = {r for r in ratios if r}
        if len(nonzero) > 1:
            raise Qwen4Error(f"QSA layers must share one compress ratio, got {sorted(nonzero)}")
        kpool = nonzero.pop() if nonzero else 0
        if kpool == 1 or (kpool and idx_topk % kpool):
            raise Qwen4Error(
                f"QSA compress ratio {kpool} must be >1 and divide indexer top_k {idx_topk}")
    else:
        ratios, kpool = [0] * layers_all, 0

    # Experts: absent/0 = dense (loader fallback); else MoE + shared.
    n_exp = md.get(P + "expert_count", 0)
    n_used = md.get(P + "expert_used_count", 0)
    for name, x in (("expert_count", n_exp), ("expert_used_count", n_used)):
        if type(x) is not int or x < 0:
            raise Qwen4Error(f"{name} {x!r} not a u32")
    if n_exp == 0 and n_used:
        raise Qwen4Error("expert_used_count set but expert_count is 0/absent (dense)")
    if n_exp and not (1 <= n_used <= n_exp):
        raise Qwen4Error(f"expert_used_count {n_used} not in [1, expert_count={n_exp}]")
    raw_ff_exp = md.get(P + "expert_feed_forward_length")
    if raw_ff_exp is None:
        ff_exp = tuple([ffn // max(n_used, 1)] * layers_all)
    elif type(raw_ff_exp) is int and raw_ff_exp > 0:
        ff_exp = tuple([raw_ff_exp] * layers_all)
    elif isinstance(raw_ff_exp, list):
        ff_exp_list = _int_list(md, "expert_feed_forward_length", "metadata")
        if len(ff_exp_list) != layers_all or any(x == 0 for x in ff_exp_list):
            raise Qwen4Error(
                "expert_feed_forward_length array must be positive, len == block_count")
        ff_exp = tuple(ff_exp_list)
    else:
        raise Qwen4Error(f"expert_feed_forward_length {raw_ff_exp!r} not u32/array")
    ff_shexp = _u32(md, "expert_shared_feed_forward_length", False, ffn)

    # PLE: whole key group present or wholly absent.
    ple_keys = [k for k in PLE_U32 + ["ple.layers", "ple.layer_multipliers",
                                      "ple.head_offsets",
                                      "ple.head_vocab_sizes"]
                if P + k in md]
    ple_layer, ple_ngram, ple_heads, ple_dim, ple_rows_min = -1, 0, 0, 0, 0
    if ple_keys:
        if len(ple_keys) != 9:
            raise Qwen4Error(
                f"partial PLE metadata: present {sorted(ple_keys)}, "
                "converter emits the whole group or none")
        layers = _int_list(md, "ple.layers", "metadata")
        if len(layers) != 1:
            raise Qwen4Error(f"ple.layers lists {len(layers)} layers, only one supported")
        ple_layer = layers[0]
        if ple_layer >= n_layer:
            raise Qwen4Error(f"PLE layer {ple_layer} out of trunk range [0,{n_layer})")
        if not recurrent[ple_layer]:
            raise Qwen4Error(f"PLE layer {ple_layer} is not a linear attention layer")
        pv = {k: _u32(md, k) for k in PLE_U32}
        ple_ngram = pv["ple.ngram_size"]
        if ple_ngram < 2:
            raise Qwen4Error(f"ple.ngram_size {ple_ngram} < 2")
        ple_heads = (ple_ngram - 1) * pv["ple.heads_per_ngram"]
        ple_dim = pv["embedding_length_per_layer_input"]
        mult = _int_list(md, "ple.layer_multipliers", "metadata")
        offs = _int_list(md, "ple.head_offsets", "metadata")
        sizes = _int_list(md, "ple.head_vocab_sizes", "metadata")
        if len(mult) < ple_ngram:
            raise Qwen4Error("ple.layer_multipliers shorter than ple.ngram_size")
        if len(offs) < ple_heads or len(sizes) < ple_heads:
            raise Qwen4Error("ple.head_offsets/head_vocab_sizes shorter than PLE head count")
        ranges = sorted((offs[i], offs[i] + sizes[i]) for i in range(ple_heads))
        for i, (a, b) in enumerate(ranges):
            if b <= a:
                raise Qwen4Error(f"PLE head range [{a},{b}) empty")
            if i and a < ranges[i - 1][1]:
                raise Qwen4Error(f"PLE head ranges overlap at [{a},{b}) (corrupt metadata)")
        ple_rows_min = ranges[-1][1]
        ple_conv_k = pv["ple.conv_kernel"]
        ple_eos = pv["ple.eos_token_id"]
    else:
        ple_conv_k = ple_eos = 0

    tensors = {t.name: t for t in g.tensors}
    expected = {}

    def expect(name, dims, kind):
        expected[name] = (dims, kind)

    embd = tensors.get("token_embd.weight")
    if embd is None or len(embd.dims) != 2 or embd.dims[0] != h:
        raise Qwen4Error(
            f"token_embd.weight dims={getattr(embd, 'dims', None)} expected ({h},vocab)")
    vocab = embd.dims[1]
    expect("token_embd.weight", (h, vocab), "matvec")
    # No output_norm: final HC mixer carries it.
    expect("output_hc_norm.weight", (h, hc), "f32")
    expect("output_hc_down.weight", (hc_dim, hc_lr), "hc")
    expect("output_hc_up.weight", (hc_lr, hc_dim), "hc")
    tied = "output.weight" not in tensors
    if not tied:
        expect("output.weight", (h, vocab), "matvec")
    ple_rows = 0
    if ple_layer >= 0:
        ple_t = tensors.get("per_layer_token_embd.weight")
        if ple_t is None or len(ple_t.dims) != 2 or ple_t.dims[0] != ple_dim:
            raise Qwen4Error(
                f"per_layer_token_embd.weight dims={getattr(ple_t, 'dims', None)} "
                f"expected ({ple_dim},rows)")
        ple_rows = ple_t.dims[1]
        if ple_rows < ple_rows_min:
            raise Qwen4Error(
                f"per_layer_token_embd.weight has {ple_rows} rows, too few "
                f"for PLE head ranges ({ple_rows_min})")
        expect("per_layer_token_embd.weight", (ple_dim, ple_rows), "ple_table")
        if "per_layer_token_embd.scale" in tensors:
            expect("per_layer_token_embd.scale", (1,), "f32")

    def merged(p, merged_name, a_name, b_name, n_in, n_a, n_b, kind="matvec"):
        m, a = p + merged_name, p + a_name
        if m in tensors and a in tensors:
            raise Qwen4Error(f"{m} and {a} both present (ambiguous)")
        if m in tensors:
            expect(m, (n_in, n_a + n_b), kind)
            if p + b_name in tensors:
                raise Qwen4Error(f"{p + b_name} present beside merged {m}")
        else:
            expect(a, (n_in, n_a), kind)
            expect(p + b_name, (n_in, n_b), kind)

    def hc_module(p, tag):
        expect(p + f"hc_{tag}_norm.weight", (h, hc), "f32")
        expect(p + f"hc_{tag}_up.weight", (hc_lr, hc_dim), "hc")
        merged(p, f"hc_{tag}_down_inject.weight", f"hc_{tag}_down.weight",
               f"hc_{tag}_inject.weight", hc_dim, hc_lr, hc, "hc")

    def block(i):
        p = f"blk.{i}."
        hc_module(p, "attn")
        hc_module(p, "ffn")
        if not is_recr[i]:  # full attention + QSA indexer
            fused, sep = p + "attn_qkv.weight", p + "attn_q.weight"
            if fused in tensors and sep in tensors:
                raise Qwen4Error(f"{p}attn_qkv and attn_q both present (ambiguous)")
            if fused in tensors:
                expect(fused, (h, 2 * nq * d + 2 * nkv * d), "matvec")
            else:
                expect(sep, (h, 2 * nq * d), "matvec")  # q + sigmoid gate
                expect(p + "attn_k.weight", (h, nkv * d), "matvec")
                expect(p + "attn_v.weight", (h, nkv * d), "matvec")
            expect(p + "attn_output.weight", (nq * d, h), "matvec")
            expect(p + "attn_q_norm.weight", (d,), "f32")
            expect(p + "attn_k_norm.weight", (d,), "f32")
            expect(p + "indexer.q_proj.weight", (h, idx_heads * idx_dim), "matvec")
            expect(p + "indexer.k_proj.weight", (h, idx_dim), "matvec")
            expect(p + "indexer.q_norm.weight", (idx_dim,), "f32")
            expect(p + "indexer.k_norm.weight", (idx_dim,), "f32")
        else:  # gated delta net
            merged(p, "attn_qkv_gate.weight", "attn_qkv.weight",
                   "attn_gate.weight", h, 2 * key_dim + value_dim, value_dim)
            expect(p + "ssm_conv1d.weight", (conv_k, conv_dim), "f32")
            expect(p + "ssm_dt.bias", (n_v,), "f32")
            expect(p + "ssm_a", (n_v,), "f32")
            merged(p, "ssm_beta_alpha.weight", "ssm_beta.weight",
                   "ssm_alpha.weight", h, n_v, n_v)
            expect(p + "ssm_norm.weight", (state,), "f32")
            expect(p + "ssm_out.weight", (value_dim, h), "matvec")
        if i == ple_layer:
            expect(p + "ple_key.weight", (h, hc_dim), "matvec")
            expect(p + "ple_value.weight", (h, h), "matvec")
            for nm in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"):
                expect(p + nm + ".weight", (h, hc), "f32")
            expect(p + "ple_conv1d.weight", (ple_conv_k, 1, hc_dim), "f32")
        if n_exp == 0:
            expect(p + "ffn_gate.weight", (h, ffn), "matvec")
            expect(p + "ffn_up.weight", (h, ffn), "matvec")
            expect(p + "ffn_down.weight", (ffn, h), "matvec")
        else:
            fe = ff_exp[i]
            expect(p + "ffn_gate_inp.weight", (h, n_exp), "router")
            expect(p + "ffn_down_exps.weight", (fe, h, n_exp), "matvec")
            gu, gs = p + "ffn_gate_up_exps.weight", p + "ffn_gate_exps.weight"
            if gu in tensors and gs in tensors:
                raise Qwen4Error(f"{p}ffn_gate_up_exps and ffn_gate_exps both present (ambiguous)")
            if gu in tensors:
                expect(gu, (h, 2 * fe, n_exp), "matvec")
                if p + "ffn_up_exps.weight" in tensors:
                    raise Qwen4Error(f"{p}ffn_up_exps present beside merged ffn_gate_up_exps")
            else:
                expect(gs, (h, fe, n_exp), "matvec")
                expect(p + "ffn_up_exps.weight", (h, fe, n_exp), "matvec")
            expect(p + "ffn_gate_inp_shexp.weight", (h,), "f32")
            expect(p + "ffn_gate_shexp.weight", (h, ff_shexp), "matvec")
            expect(p + "ffn_up_shexp.weight", (h, ff_shexp), "matvec")
            expect(p + "ffn_down_shexp.weight", (ff_shexp, h), "matvec")
        if i >= n_layer:  # MTP block extras
            expect(p + "nextn.eh_proj.weight", (2 * h, h), "matvec")
            expect(p + "nextn.enorm.weight", (h,), "f32")
            expect(p + "nextn.hnorm.weight", (hc_dim,), "f32")
            expect(p + "nextn.hc_head_norm.weight", (h, hc), "f32")
            expect(p + "nextn.hc_head_down.weight", (hc_dim, hc_lr), "hc")
            expect(p + "nextn.hc_head_up.weight", (hc_lr, hc_dim), "hc")

    for i in range(layers_all):
        block(i)

    quant_types = set()
    for name, (dims, kind) in expected.items():
        t = tensors.get(name)
        if t is None:
            raise Qwen4Error(f"missing tensor {name}")
        if t.dims != dims:
            raise Qwen4Error(f"tensor {name} dims={t.dims} expected {dims}")
        if kind == "f32" and t.type_id != F32:
            raise Qwen4Error(f"tensor {name} ggml type {t.type_id}, expected F32(0)")
        elif kind in ("matvec", "router", "hc"):
            if t.type_id == F32 and kind in ("router", "hc"):
                pass  # small projections may stay F32 in real quants
            elif t.type_id in MATVEC:
                quant_types.add(MATVEC[t.type_id])
            else:
                raise Qwen4Error(
                    f"tensor {name} ggml type {t.type_id}, expected "
                    "Q4_K(12)/Q5_K(13)/Q6_K(14)/Q8_0(8)"
                    + (" or F32(0)" if kind != "matvec" else ""))
        elif kind == "ple_table" and t.type_id not in (F32, I8):
            raise Qwen4Error(
                f"tensor {name} ggml type {t.type_id}, expected F32(0) "
                "or I8(24) FP8-bytes table")
    for name in tensors:
        if name not in expected:
            raise Qwen4Error(f"unexpected tensor {name}")

    # Tokenizer fences (encoding itself not implemented here).
    model = md.get("tokenizer.ggml.model")
    if model is not None and model != "gpt2":
        raise Qwen4Error(f'tokenizer.ggml.model is {model!r}, expected "gpt2"')
    pre = md.get("tokenizer.ggml.pre")
    if pre is not None and pre not in ("qwen4", "qwen35"):
        raise Qwen4Error(
            f'tokenizer.ggml.pre is {pre!r}, expected "qwen4" '
            '(tiktoken/ignore_merges) or "qwen35" (BPE merges)')
    tokens = md.get("tokenizer.ggml.tokens")
    if tokens is not None and (not isinstance(tokens, list) or not tokens
                               or len(tokens) > vocab
                               or any(type(x) is not str for x in tokens)):
        raise Qwen4Error(
            f"tokenizer.ggml.tokens len/type vs vocab {vocab} mismatch")
    merges = md.get("tokenizer.ggml.merges")
    if merges is not None and (not isinstance(merges, list)
                               or any(type(x) is not str for x in merges)):
        raise Qwen4Error("tokenizer.ggml.merges not a list of strings")
    for k in ("bos_token_id", "eos_token_id"):
        x = md.get(f"tokenizer.ggml.{k}")
        if x is not None and (type(x) is not int or not (0 <= x < vocab)):
            raise Qwen4Error(f"tokenizer.ggml.{k} {x!r} not in [0,vocab={vocab})")
    if ple_layer >= 0 and not (0 <= ple_eos < vocab):
        raise Qwen4Error(f"ple.eos_token_id {ple_eos} not in [0,vocab={vocab})")
    img = md.get(P + "ple.image_token_id")
    if img is not None and (type(img) is not int or not (0 <= img < vocab)):
        raise Qwen4Error(f"ple.image_token_id {img!r} not in [0,vocab={vocab})")

    return Qwen4Config(
        context_length=v["context_length"], embedding_length=h,
        block_count=layers_all, n_layer=n_layer, n_nextn=n_nextn,
        feed_forward_length=ffn, head_count=nq, head_count_kv=nkv,
        key_length=d, value_length=value_length, rms_eps=eps,
        rope_freq_base=theta, rope_dimension_count=rope_dim,
        rope_dimension_sections=tuple(sections),
        full_attention_interval=interval, recurrent=recurrent,
        ssm_conv_kernel=conv_k, ssm_inner_size=inner, ssm_state_size=state,
        ssm_time_step_rank=n_v, ssm_group_count=n_k, key_dim=key_dim,
        value_dim=value_dim, conv_dim=conv_dim, hc_count=hc,
        hc_low_rank=hc_lr, hc_dim=hc_dim, indexer_head_count=idx_heads,
        indexer_key_length=idx_dim, indexer_top_k=idx_topk,
        compress_ratios=tuple(ratios), indexer_kpool=kpool,
        expert_count=n_exp, expert_used_count=n_used,
        expert_feed_forward_length=ff_exp,
        expert_shared_feed_forward_length=ff_shexp,
        ple_layer=ple_layer, ple_ngram_size=ple_ngram,
        ple_n_heads=ple_heads, ple_head_dim=ple_dim, ple_rows=ple_rows,
        vocab=vocab, tied_embeddings=tied, tokenizer_pre=pre,
        quant_types=tuple(sorted(quant_types)),
        kernel_missing=tuple(sorted(quant_types & KERNEL_MISSING)))


def validate_file(path):
    with open(path, "rb") as f:
        return validate(f.read())


if __name__ == "__main__":
    try:
        cfg = validate_file(sys.argv[1])
    except Qwen4Error as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
    print(cfg)
