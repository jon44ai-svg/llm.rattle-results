#!/usr/bin/env python3
"""Strict Qwen3.8 (GGUF arch "qwen4exp") loader/validator — s110.

Synthetic/no-download slice: validates metadata + tensor directory
against the contract in README.md (llama.cpp qwen4exp.cpp +
conversion/qwen4exp.py derived, no real file read; Qwen3.8-Flash-Next
is the converter's example model for this arch). Reuses the reference
GGUF parser in loader/gguf/gguf_ref.py for format-level checks; this
module adds the architecture layer: required keys with strict types,
hybrid layer kinds, HC in place of norms, QSA indexer on full layers,
single-layer PLE n-gram hash embeddings, dense-or-MoE FFN, exact
tensor sets/shapes/types, no extras, no unknown qwen4exp.* semantic
keys (arch-audit H6 lesson).

It does not run inference and does not claim engine support: types
are fenced to what llm.rattle kernels dispatch today (F32 norms /
small ssm tensors, Q4_K/Q6_K matvec; small projections may also be
F32, since hc_low_rank-sized tensors plausibly stay unquantized).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "loader", "gguf"))
from gguf_ref import GgufError, parse  # noqa: E402

F32, Q4_K, Q6_K = 0, 12, 14
ARCH = "qwen4exp"
P = ARCH + "."
MAX_PLE_NGRAM, MAX_PLE_HEADS = 8, 64  # llama-hparams.h

REQUIRED_U32 = [
    "context_length", "embedding_length", "block_count",
    "attention.head_count", "attention.head_count_kv",
    "attention.key_length", "rope.dimension_count",
    "ssm.conv_kernel", "ssm.inner_size", "ssm.state_size",
    "ssm.time_step_rank", "ssm.group_count",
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
ALLOWED_KEYS = {P + k for k in
                REQUIRED_U32 + OPTIONAL_U32 + REQUIRED_F32 + PLE_U32} | {
    P + "feed_forward_length", P + "expert_feed_forward_length",
    P + "rope.dimension_sections", P + "attention.recurrent_layers",
    P + "attention.compress_ratios", P + "ple.layers",
    P + "ple.image_token_id", P + "ple.layer_multipliers",
    P + "ple.head_offsets", P + "ple.head_vocab_sizes",
}


class Qwen38Error(ValueError):
    pass


@dataclass(frozen=True)
class Qwen38Config:
    context_length: int
    embedding_length: int
    block_count: int          # trunk + nextn, as stored
    n_layer: int              # trunk layers
    n_nextn: int
    feed_forward_length: tuple  # per block (scalar broadcast)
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
    hc_count: int
    hc_low_rank: int
    hc_dim: int               # hc_count * embedding_length
    indexer_head_count: int
    indexer_key_length: int
    indexer_top_k: int
    indexer_kpool: int        # shared compress ratio, 0 if absent
    n_expert: int             # 0 = dense FFN
    n_expert_used: int
    expert_feed_forward_length: tuple  # per block, () if dense
    shared_feed_forward_length: int    # 0 if dense
    ple_layer: int            # -1 = no PLE
    ple_ngram_size: int
    ple_n_heads: int
    ple_head_dim: int
    ple_rows: int             # per_layer_token_embd rows, 0 if no PLE
    vocab: int
    tied_embeddings: bool


def _u32(md, key, required=True, default=None, allow_zero=False):
    if P + key not in md:
        if required:
            raise Qwen38Error(f"metadata {P + key} missing")
        return default
    v = md[P + key]
    lo = 0 if allow_zero else 1
    if type(v) is not int or not (lo <= v <= 0xFFFFFFFF):
        raise Qwen38Error(f"metadata {P + key}={v!r} not a "
                          f"{'non-negative' if allow_zero else 'positive'} u32")
    return v


def _f32(md, key):
    if P + key not in md:
        raise Qwen38Error(f"metadata {P + key} missing")
    v = md[P + key]
    if type(v) is not float:
        raise Qwen38Error(f"metadata {P + key}={v!r} not f32")
    return v


def _per_block(md, key, n_block, required=True):
    """Scalar-or-array length (get_key_or_arr): broadcast to per-block."""
    if P + key not in md:
        if required:
            raise Qwen38Error(f"metadata {P + key} missing")
        return None
    v = md[P + key]
    if type(v) is int:
        if not (0 < v <= 0xFFFFFFFF):
            raise Qwen38Error(f"metadata {P + key}={v!r} not a positive u32")
        return (v,) * n_block
    if (isinstance(v, list) and len(v) == n_block
            and all(type(x) is int and 0 < x <= 0xFFFFFFFF for x in v)):
        return tuple(v)
    raise Qwen38Error(f"metadata {P + key}={v!r:.80} not a positive u32 "
                      f"or array of {n_block} positive u32")


def validate(data: bytes) -> Qwen38Config:
    try:
        g = parse(data)
    except GgufError as e:
        raise Qwen38Error(f"gguf format: {e}") from e
    md = g.metadata

    arch = md.get("general.architecture")
    if arch != ARCH:
        raise Qwen38Error(
            f'general.architecture is {arch!r}, expected "qwen4exp" '
            "(Qwen3.8's GGUF arch; qwen38/qwen35 are not this loader)")
    for key in md:
        if key.startswith(P) and key not in ALLOWED_KEYS:
            raise Qwen38Error(
                f"unknown semantic metadata {key} (unimplemented; "
                "refusing to silently ignore it)")

    v = {k: _u32(md, k) for k in REQUIRED_U32}
    value_length = _u32(md, "attention.value_length", False,
                        v["attention.key_length"])
    interval = _u32(md, "full_attention_interval", False, 4)
    n_nextn = _u32(md, "nextn_predict_layers", False, 0, allow_zero=True)
    eps = _f32(md, "attention.layer_norm_rms_epsilon")
    theta = _f32(md, "rope.freq_base")
    if not (0.0 < eps < 1.0):
        raise Qwen38Error(f"layer_norm_rms_epsilon {eps} not in (0,1)")
    if not (0.0 < theta < 1e30):
        raise Qwen38Error(f"rope.freq_base {theta} not in (0,1e30)")

    h, layers_all = v["embedding_length"], v["block_count"]
    nq, nkv, d = (v["attention.head_count"], v["attention.head_count_kv"],
                  v["attention.key_length"])
    if nkv > nq or nq % nkv:
        raise Qwen38Error(f"head_count {nq} not a multiple of head_count_kv {nkv}")
    if value_length != d:
        raise Qwen38Error(f"value_length {value_length} != key_length {d} (unsupported)")
    if d % 2:
        raise Qwen38Error(f"key_length {d} is odd (RoPE pairs need even head_dim)")
    rope_dim = v["rope.dimension_count"]
    if rope_dim % 2 or rope_dim > d:
        raise Qwen38Error(
            f"rope.dimension_count {rope_dim} not even/<= key_length {d} "
            "(partial RoPE)")
    sections = md.get(P + "rope.dimension_sections")
    if (not isinstance(sections, list) or len(sections) != 4
            or any(type(s) is not int or s < 0 for s in sections)):
        raise Qwen38Error(
            f"rope.dimension_sections {sections!r} not 4 non-negative ints")
    if sum(sections) != rope_dim // 2:
        raise Qwen38Error(
            f"rope.dimension_sections sum {sum(sections)} != "
            f"rope.dimension_count/2 {rope_dim // 2} (interleaved M-RoPE)")

    conv_k, inner, state = v["ssm.conv_kernel"], v["ssm.inner_size"], v["ssm.state_size"]
    n_v, n_k = v["ssm.time_step_rank"], v["ssm.group_count"]
    if inner != state * n_v:
        raise Qwen38Error(
            f"ssm.inner_size {inner} != ssm.state_size*ssm.time_step_rank "
            f"{state}*{n_v} (value head dim must equal key head dim)")
    key_dim, value_dim = state * n_k, state * n_v
    conv_dim = 2 * key_dim + value_dim

    hc, hc_lr = v["hyper_connection.count"], v["hyper_connection.low_rank"]
    if hc <= 1:
        raise Qwen38Error(f"hyper_connection.count {hc} must be > 1 "
                          "(a count of 1 has nothing to mix)")
    hc_dim = hc * h

    idx_heads = v["attention.indexer.head_count"]
    idx_dim = v["attention.indexer.key_length"]
    idx_topk = v["attention.indexer.top_k"]

    if n_nextn >= layers_all:
        raise Qwen38Error(
            f"nextn_predict_layers {n_nextn} >= block_count {layers_all}")
    n_layer = layers_all - n_nextn

    # Layer kinds: recurrent_layers array overrides the interval rule.
    if P + "attention.recurrent_layers" in md:
        rec = md[P + "attention.recurrent_layers"]
        if (not isinstance(rec, list) or len(rec) != layers_all
                or any(not (type(x) is bool or x in (0, 1)) for x in rec)):
            raise Qwen38Error(
                f"attention.recurrent_layers len/type mismatch vs "
                f"block_count {layers_all}: {rec!r:.80}")
        if any(rec[n_layer:]):
            raise Qwen38Error("nextn/MTP layers must be non-recurrent")
        recurrent = tuple(bool(x) for x in rec[:n_layer])
    else:
        recurrent = tuple((i + 1) % interval != 0 for i in range(n_layer))

    # QSA compress ratios: optional; when present, 0 on linear layers,
    # one shared ratio > 1 dividing top_k on full + MTP layers.
    kpool = 0
    if P + "attention.compress_ratios" in md:
        ratios = md[P + "attention.compress_ratios"]
        if (not isinstance(ratios, list) or len(ratios) != layers_all
                or any(type(r) is not int or r < 0 for r in ratios)):
            raise Qwen38Error(
                f"attention.compress_ratios {ratios!r:.80} not "
                f"{layers_all} non-negative ints")
        for i, r in enumerate(ratios):
            is_linear = i < n_layer and recurrent[i]
            if is_linear and r != 0:
                raise Qwen38Error(
                    f"attention.compress_ratios[{i}]={r} on a linear layer")
            if not is_linear:
                if r == 0:
                    raise Qwen38Error(
                        f"attention.compress_ratios[{i}]=0 on a full layer")
                if kpool and r != kpool:
                    raise Qwen38Error(
                        f"QSA layers must share one compress ratio, "
                        f"got {kpool} and {r}")
                kpool = r
        if kpool == 1 or (kpool and idx_topk % kpool):
            raise Qwen38Error(
                f"compress ratio {kpool} must be > 1 and divide "
                f"indexer top_k {idx_topk}")

    # Dense vs MoE.
    ffn = _per_block(md, "feed_forward_length", layers_all)
    n_expert = _u32(md, "expert_count", False, 0, allow_zero=True)
    n_used = _u32(md, "expert_used_count", False, 0, allow_zero=True)
    ff_exp = _per_block(md, "expert_feed_forward_length", layers_all,
                        required=False)
    ff_shexp = _u32(md, "expert_shared_feed_forward_length", False, 0,
                    allow_zero=True)
    if n_expert == 0:
        for key, val in [("expert_used_count", n_used),
                         ("expert_shared_feed_forward_length", ff_shexp)]:
            if val:
                raise Qwen38Error(f"{key}={val} set but expert_count is "
                                  "0/absent (dense file)")
        if ff_exp is not None:
            raise Qwen38Error("expert_feed_forward_length set but "
                              "expert_count is 0/absent (dense file)")
        ff_exp = ()
    else:
        if not (1 <= n_used <= n_expert):
            raise Qwen38Error(f"expert_used_count {n_used} not in "
                              f"[1, expert_count={n_expert}]")
        if ff_exp is None:  # loader default: n_ff / n_expert_used
            ff_exp = tuple(max(f // n_used, 1) for f in ffn)
        if not ff_shexp:    # loader default: n_ff
            ff_shexp = ffn[0]

    # PLE: all-or-nothing key group, exactly one linear trunk layer.
    ple_keys = [k for k in PLE_U32 + ["ple.layers", "ple.layer_multipliers",
                                      "ple.head_offsets",
                                      "ple.head_vocab_sizes"]
                if P + k in md]
    ple_layer, ple_ngram, ple_n_heads, ple_head_dim, ple_rows = -1, 0, 0, 0, 0
    ple_conv_k = 0
    if ple_keys:
        if P + "ple.layers" not in md:
            raise Qwen38Error(f"PLE keys {ple_keys} present but "
                              "ple.layers absent (partial PLE group)")
        layers = md[P + "ple.layers"]
        if (not isinstance(layers, list) or len(layers) != 1
                or type(layers[0]) is not int):
            raise Qwen38Error(f"ple.layers {layers!r} must list exactly "
                              "one layer (one hash-constant set)")
        ple_layer = layers[0]
        if not (0 <= ple_layer < n_layer):
            raise Qwen38Error(f"ple.layers[0]={ple_layer} not a trunk "
                              f"layer in [0,{n_layer})")
        if not recurrent[ple_layer]:
            raise Qwen38Error(f"PLE layer {ple_layer} is not a linear "
                              "attention layer (conv history is recurrent)")
        pv = {k: _u32(md, k) for k in PLE_U32}
        ple_ngram = pv["ple.ngram_size"]
        if not (2 <= ple_ngram <= MAX_PLE_NGRAM):
            raise Qwen38Error(f"ple.ngram_size {ple_ngram} not in "
                              f"[2,{MAX_PLE_NGRAM}]")
        ple_n_heads = (ple_ngram - 1) * pv["ple.heads_per_ngram"]
        if not (1 <= ple_n_heads <= MAX_PLE_HEADS):
            raise Qwen38Error(f"PLE head count {ple_n_heads} not in "
                              f"[1,{MAX_PLE_HEADS}]")
        ple_conv_k = pv["ple.conv_kernel"]
        ple_head_dim = pv["embedding_length_per_layer_input"]
        ranges = {}
        for key, want in [("ple.layer_multipliers", ple_ngram),
                          ("ple.head_offsets", ple_n_heads),
                          ("ple.head_vocab_sizes", ple_n_heads)]:
            arr = md.get(P + key)
            if (not isinstance(arr, list) or len(arr) != want
                    or any(type(x) is not int or x < 0 for x in arr)):
                raise Qwen38Error(f"{key} must be {want} non-negative "
                                  f"ints, got {arr!r:.80}")
            ranges[key] = arr
        offs, sizes = ranges["ple.head_offsets"], ranges["ple.head_vocab_sizes"]
        for a in range(ple_n_heads):
            if sizes[a] == 0:
                raise Qwen38Error(f"ple.head_vocab_sizes[{a}]=0")
            for b in range(a + 1, ple_n_heads):
                if (offs[a] < offs[b] + sizes[b]
                        and offs[b] < offs[a] + sizes[a]):
                    raise Qwen38Error(
                        f"PLE heads {a} and {b} have overlapping row "
                        f"ranges [{offs[a]},{offs[a]+sizes[a]}) and "
                        f"[{offs[b]},{offs[b]+sizes[b]})")
        ple_rows_min = max(o + s for o, s in zip(offs, sizes))
    else:
        ple_rows_min = 0
    if P + "ple.image_token_id" in md and ple_layer < 0:
        raise Qwen38Error("ple.image_token_id present but no PLE layer")

    tensors = {t.name: t for t in g.tensors}
    expected = {}

    def expect(name, dims, kind):
        """kind: f32 | matvec (Q4_K/Q6_K) | small (F32/Q4_K/Q6_K).
        dims may be a tuple of alternatives (ALLOW_RESHAPE tensors)."""
        expected[name] = (dims, kind)

    embd = tensors.get("token_embd.weight")
    if embd is None or len(embd.dims) != 2 or embd.dims[0] != h:
        raise Qwen38Error(
            f"token_embd.weight dims={getattr(embd, 'dims', None)} "
            f"expected ({h},vocab)")
    vocab = embd.dims[1]
    expect("token_embd.weight", (h, vocab), "matvec")
    tied = "output.weight" not in tensors
    if not tied:
        expect("output.weight", (h, vocab), "matvec")
    # No output_norm: the final HC mixer carries it.
    expect("output_hc_norm.weight", ((h, hc), (hc_dim,)), "f32")
    expect("output_hc_down.weight", (hc_dim, hc_lr), "small")
    expect("output_hc_up.weight", (hc_lr, hc_dim), "small")
    if ple_layer >= 0:
        ple_t = tensors.get("per_layer_token_embd.weight")
        if ple_t is None:
            raise Qwen38Error("missing tensor per_layer_token_embd.weight")
        if len(ple_t.dims) != 2 or ple_t.dims[0] != ple_head_dim:
            raise Qwen38Error(
                f"per_layer_token_embd.weight dims={ple_t.dims} expected "
                f"({ple_head_dim},rows)")
        if ple_t.dims[1] < ple_rows_min:
            raise Qwen38Error(
                f"per_layer_token_embd.weight has {ple_t.dims[1]} rows, "
                f"too few for the PLE head ranges ({ple_rows_min})")
        ple_rows = ple_t.dims[1]
        expect("per_layer_token_embd.weight", (ple_head_dim, ple_rows), "f32")
        if "per_layer_token_embd.scale" in tensors:
            expect("per_layer_token_embd.scale", (1,), "f32")
        for key in ("ple.eos_token_id", "ple.image_token_id"):
            x = md.get(P + key)
            if x is not None and not (0 <= x < vocab):
                raise Qwen38Error(f"{key} {x} not in [0,vocab={vocab})")

    def merged(p, t_merged, t_a, t_b, n_in, n_a, n_b, kind="small"):
        if p + t_merged in tensors and (p + t_a in tensors
                                        or p + t_b in tensors):
            raise Qwen38Error(f"{p}{t_merged} and {t_a}/{t_b} both "
                              "present (ambiguous)")
        if p + t_merged in tensors:
            expect(p + t_merged, (n_in, n_a + n_b), kind)
        else:
            expect(p + t_a, (n_in, n_a), kind)
            expect(p + t_b, (n_in, n_b), kind)

    def hc_module(p, which):
        expect(p + f"hc_{which}_norm.weight", ((h, hc), (hc_dim,)), "f32")
        expect(p + f"hc_{which}_up.weight", (hc_lr, hc_dim), "small")
        merged(p, f"hc_{which}_down_inject.weight", f"hc_{which}_down.weight",
               f"hc_{which}_inject.weight", hc_dim, hc_lr, hc)

    def full_attn(p):
        # attn_q carries query + sigmoid output gate: 2*nq*d rows.
        fused, separate = p + "attn_qkv.weight", p + "attn_q.weight"
        if fused in tensors and separate in tensors:
            raise Qwen38Error(f"{p}attn_qkv and attn_q both present (ambiguous)")
        if fused in tensors:
            expect(fused, (h, 2 * nq * d + 2 * nkv * d), "matvec")
        else:
            expect(separate, (h, 2 * nq * d), "matvec")
            expect(p + "attn_k.weight", (h, nkv * d), "matvec")
            expect(p + "attn_v.weight", (h, nkv * d), "matvec")
        expect(p + "attn_output.weight", (nq * d, h), "matvec")
        expect(p + "attn_q_norm.weight", (d,), "f32")
        expect(p + "attn_k_norm.weight", (d,), "f32")
        # QSA indexer, full layers only.
        expect(p + "indexer.q_proj.weight", (h, idx_heads * idx_dim), "small")
        expect(p + "indexer.k_proj.weight", (h, idx_dim), "small")
        expect(p + "indexer.q_norm.weight", (idx_dim,), "f32")
        expect(p + "indexer.k_norm.weight", (idx_dim,), "f32")

    def linear_attn(p):
        merged(p, "attn_qkv_gate.weight", "attn_qkv.weight",
               "attn_gate.weight", h, 2 * key_dim + value_dim, value_dim,
               kind="matvec")
        expect(p + "ssm_conv1d.weight", (conv_k, conv_dim), "f32")
        expect(p + "ssm_dt.bias", (n_v,), "f32")
        expect(p + "ssm_a", (n_v,), "f32")
        merged(p, "ssm_beta_alpha.weight", "ssm_beta.weight",
               "ssm_alpha.weight", h, n_v, n_v)
        expect(p + "ssm_norm.weight", (state,), "f32")
        expect(p + "ssm_out.weight", (value_dim, h), "matvec")

    def ffn_block(p, il):
        if n_expert == 0:
            expect(p + "ffn_gate.weight", (h, ffn[il]), "matvec")
            expect(p + "ffn_up.weight", (h, ffn[il]), "matvec")
            expect(p + "ffn_down.weight", (ffn[il], h), "matvec")
            return
        expect(p + "ffn_gate_inp.weight", (h, n_expert), "small")
        fused = p + "ffn_gate_up_exps.weight"
        separate = p + "ffn_gate_exps.weight"
        if fused in tensors and (separate in tensors
                                 or p + "ffn_up_exps.weight" in tensors):
            raise Qwen38Error(f"{p}ffn_gate_up_exps and ffn_gate_exps/"
                              "ffn_up_exps both present (ambiguous)")
        if fused in tensors:
            expect(fused, (h, 2 * ff_exp[il], n_expert), "matvec")
        else:
            expect(separate, (h, ff_exp[il], n_expert), "matvec")
            expect(p + "ffn_up_exps.weight", (h, ff_exp[il], n_expert),
                   "matvec")
        expect(p + "ffn_down_exps.weight", (ff_exp[il], h, n_expert),
               "matvec")
        expect(p + "ffn_gate_inp_shexp.weight", (h,), "small")
        expect(p + "ffn_gate_shexp.weight", (h, ff_shexp), "matvec")
        expect(p + "ffn_up_shexp.weight", (h, ff_shexp), "matvec")
        expect(p + "ffn_down_shexp.weight", (ff_shexp, h), "matvec")

    def block(il, kind):
        p = f"blk.{il}."
        hc_module(p, "attn")
        if kind == "linear":
            linear_attn(p)
        else:
            full_attn(p)
        if il == ple_layer:
            expect(p + "ple_key.weight", (h, hc_dim), "matvec")
            expect(p + "ple_value.weight", (h, h), "matvec")
            for nm in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"):
                expect(p + nm + ".weight", ((h, hc), (hc_dim,)), "f32")
            expect(p + "ple_conv1d.weight",
                   ((ple_conv_k, 1, hc_dim), (ple_conv_k, hc_dim)), "f32")
        hc_module(p, "ffn")
        ffn_block(p, il)
        if kind == "mtp":
            expect(p + "nextn.eh_proj.weight", (2 * h, h), "matvec")
            expect(p + "nextn.enorm.weight", (h,), "f32")
            # One RMS over the whole hc*h residual, not per stream.
            expect(p + "nextn.hnorm.weight", (hc_dim,), "f32")
            expect(p + "nextn.hc_head_norm.weight",
                   ((h, hc), (hc_dim,)), "f32")
            expect(p + "nextn.hc_head_down.weight", (hc_dim, hc_lr), "small")
            expect(p + "nextn.hc_head_up.weight", (hc_lr, hc_dim), "small")

    for il in range(n_layer):
        block(il, "linear" if recurrent[il] else "full")
    for il in range(n_layer, layers_all):
        block(il, "mtp")

    for name, (dims, kind) in expected.items():
        t = tensors.get(name)
        if t is None:
            raise Qwen38Error(f"missing tensor {name}")
        alts = dims if isinstance(dims[0], tuple) else (dims,)
        if t.dims not in alts:
            raise Qwen38Error(f"tensor {name} dims={t.dims} expected "
                              f"{' or '.join(str(a) for a in alts)}")
        if kind == "f32" and t.type_id != F32:
            raise Qwen38Error(f"tensor {name} ggml type {t.type_id}, expected F32(0)")
        if kind == "matvec" and t.type_id not in (Q4_K, Q6_K):
            raise Qwen38Error(
                f"tensor {name} ggml type {t.type_id}, engine dispatches "
                "only Q4_K(12)/Q6_K(14) matvec here")
        if kind == "small" and t.type_id not in (F32, Q4_K, Q6_K):
            raise Qwen38Error(
                f"tensor {name} ggml type {t.type_id}, expected "
                "F32(0)/Q4_K(12)/Q6_K(14) small projection")
    for name in tensors:
        if name not in expected:
            raise Qwen38Error(f"unexpected tensor {name}")

    # Tokenizer fences: pre is qwen4 (tiktoken) or qwen35 (hash only).
    model = md.get("tokenizer.ggml.model")
    if model is not None and model != "gpt2":
        raise Qwen38Error(f'tokenizer.ggml.model is {model!r}, expected "gpt2"')
    pre = md.get("tokenizer.ggml.pre")
    if pre is not None and pre not in ("qwen4", "qwen35"):
        raise Qwen38Error(f'tokenizer.ggml.pre is {pre!r}, expected '
                          '"qwen4" or "qwen35"')
    tokens = md.get("tokenizer.ggml.tokens")
    if tokens is not None and (not isinstance(tokens, list)
                               or not tokens or len(tokens) > vocab):
        raise Qwen38Error(
            f"tokenizer.ggml.tokens len={len(tokens) if isinstance(tokens, list) else tokens!r} vs vocab {vocab}")
    for k in ("bos_token_id", "eos_token_id"):
        x = md.get(f"tokenizer.ggml.{k}")
        if x is not None and (type(x) is not int or not (0 <= x < vocab)):
            raise Qwen38Error(f"tokenizer.ggml.{k} {x!r} not in [0,vocab={vocab})")

    return Qwen38Config(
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
        indexer_kpool=kpool, n_expert=n_expert, n_expert_used=n_used,
        expert_feed_forward_length=ff_exp,
        shared_feed_forward_length=ff_shexp, ple_layer=ple_layer,
        ple_ngram_size=ple_ngram, ple_n_heads=ple_n_heads,
        ple_head_dim=ple_head_dim, ple_rows=ple_rows, vocab=vocab,
        tied_embeddings=tied)


def validate_file(path):
    with open(path, "rb") as f:
        return validate(f.read())


if __name__ == "__main__":
    try:
        cfg = validate_file(sys.argv[1])
    except Qwen38Error as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
    print(cfg)
