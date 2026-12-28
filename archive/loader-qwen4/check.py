#!/usr/bin/env python3
"""s114 gate: synthetic qwen4exp GGUFs (zero weights, in-memory, no
download) vs qwen4_validate.validate. Run: python3 -I loader-qwen4/check.py"""
import copy
import struct
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from qwen4_validate import Qwen4Error, validate  # noqa: E402

F32, F16, Q8_0, Q4_K, Q5_K, Q6_K, I8 = 0, 1, 8, 12, 13, 14, 24
BLOCK = {F32: (1, 4), F16: (1, 2), Q8_0: (32, 34), Q4_K: (256, 144),
         Q5_K: (256, 176), Q6_K: (256, 210), I8: (1, 1)}
# h=256 hc=4 hc_dim=1024 hc_lr=64, 8 layers interval4, nq4 nkv2 d64,
# ssm state64 nk2 nv4 -> key128 value256 conv512, experts8 used2.
H, HC, HCD, HCLR, NQ, NKV, D, VOCAB = 256, 4, 1024, 64, 4, 2, 64, 512
NEXP, FEXP = 8, 256


def base_md():
    return {
        "general.architecture": "qwen4exp", "general.alignment": 32,
        "qwen4exp.context_length": 262144,
        "qwen4exp.embedding_length": H, "qwen4exp.block_count": 8,
        "qwen4exp.feed_forward_length": 512,
        "qwen4exp.attention.head_count": NQ,
        "qwen4exp.attention.head_count_kv": NKV,
        "qwen4exp.attention.key_length": D,
        "qwen4exp.attention.value_length": D,
        "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen4exp.rope.freq_base": 10000000.0,
        "qwen4exp.rope.dimension_count": 16,
        "qwen4exp.rope.dimension_sections": [3, 3, 2, 0],
        "qwen4exp.full_attention_interval": 4,
        "qwen4exp.ssm.conv_kernel": 4, "qwen4exp.ssm.inner_size": 256,
        "qwen4exp.ssm.state_size": 64, "qwen4exp.ssm.time_step_rank": 4,
        "qwen4exp.ssm.group_count": 2,
        "qwen4exp.hyper_connection.count": HC,
        "qwen4exp.hyper_connection.low_rank": HCLR,
        "qwen4exp.attention.indexer.head_count": 2,
        "qwen4exp.attention.indexer.key_length": 64,
        "qwen4exp.attention.indexer.top_k": 128,
        "qwen4exp.attention.compress_ratios": [0, 0, 0, 4, 0, 0, 0, 4],
        "qwen4exp.expert_count": NEXP, "qwen4exp.expert_used_count": 2,
        "qwen4exp.expert_feed_forward_length": FEXP,
        "qwen4exp.expert_shared_feed_forward_length": 256,
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen4",
        "tokenizer.ggml.tokens": ["<unk>"] * VOCAB,
        "tokenizer.ggml.bos_token_id": 0, "tokenizer.ggml.eos_token_id": 1,
    }


def ple_md():
    return {  # layer 1 (linear), ngram3 x heads2 = 4 heads, rows 4*100
        "qwen4exp.ple.layers": [1], "qwen4exp.ple.ngram_size": 3,
        "qwen4exp.ple.heads_per_ngram": 2, "qwen4exp.ple.conv_kernel": 4,
        "qwen4exp.ple.eos_token_id": 1,
        "qwen4exp.embedding_length_per_layer_input": 64,
        "qwen4exp.ple.layer_multipliers": ("u64", [2**45 + 7, 2**44 + 3, 12345678901234]),
        "qwen4exp.ple.head_offsets": ("u64", [0, 100, 200, 300]),
        "qwen4exp.ple.head_vocab_sizes": ("u64", [100, 100, 100, 100]),
    }


def block_tensors(i, kind, fused=True, moe=True, ple=False, mtp=False):
    p, t = f"blk.{i}.", {}
    for tag in ("attn", "ffn"):
        t[p + f"hc_{tag}_norm.weight"] = ((H, HC), F32)
        t[p + f"hc_{tag}_up.weight"] = ((HCLR, HCD), F32)
        if fused:
            t[p + f"hc_{tag}_down_inject.weight"] = ((HCD, HCLR + HC), F32)
        else:
            t[p + f"hc_{tag}_down.weight"] = ((HCD, HCLR), F32)
            t[p + f"hc_{tag}_inject.weight"] = ((HCD, HC), F32)
    if kind == "linear":
        if fused:
            t[p + "attn_qkv_gate.weight"] = ((H, 768), Q4_K)
            t[p + "ssm_beta_alpha.weight"] = ((H, 8), Q4_K)
        else:
            t[p + "attn_qkv.weight"] = ((H, 512), Q4_K)
            t[p + "attn_gate.weight"] = ((H, 256), Q4_K)
            t[p + "ssm_beta.weight"] = ((H, 4), Q4_K)
            t[p + "ssm_alpha.weight"] = ((H, 4), Q4_K)
        t[p + "ssm_conv1d.weight"] = ((4, 512), F32)
        t[p + "ssm_dt.bias"] = ((4,), F32)
        t[p + "ssm_a"] = ((4,), F32)
        t[p + "ssm_norm.weight"] = ((64,), F32)
        t[p + "ssm_out.weight"] = ((256, H), Q4_K)
    else:
        if fused:
            t[p + "attn_qkv.weight"] = ((H, 2 * NQ * D + 2 * NKV * D), Q4_K)
        else:
            t[p + "attn_q.weight"] = ((H, 2 * NQ * D), Q4_K)
            t[p + "attn_k.weight"] = ((H, NKV * D), Q4_K)
            t[p + "attn_v.weight"] = ((H, NKV * D), Q4_K)
        t[p + "attn_output.weight"] = ((NQ * D, H), Q4_K)
        t[p + "attn_q_norm.weight"] = ((D,), F32)
        t[p + "attn_k_norm.weight"] = ((D,), F32)
        t[p + "indexer.q_proj.weight"] = ((H, 128), Q4_K)
        t[p + "indexer.k_proj.weight"] = ((H, 64), Q4_K)
        t[p + "indexer.q_norm.weight"] = ((64,), F32)
        t[p + "indexer.k_norm.weight"] = ((64,), F32)
    if ple:
        t[p + "ple_key.weight"] = ((H, HCD), Q4_K)
        t[p + "ple_value.weight"] = ((H, H), Q4_K)
        for nm in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"):
            t[p + nm + ".weight"] = ((H, HC), F32)
        t[p + "ple_conv1d.weight"] = ((4, 1, HCD), F32)
    if moe:
        t[p + "ffn_gate_inp.weight"] = ((H, NEXP), F32)
        t[p + "ffn_down_exps.weight"] = ((FEXP, H, NEXP), Q6_K)
        if fused:
            t[p + "ffn_gate_up_exps.weight"] = ((H, 2 * FEXP, NEXP), Q4_K)
        else:
            t[p + "ffn_gate_exps.weight"] = ((H, FEXP, NEXP), Q4_K)
            t[p + "ffn_up_exps.weight"] = ((H, FEXP, NEXP), Q4_K)
        t[p + "ffn_gate_inp_shexp.weight"] = ((H,), F32)
        t[p + "ffn_gate_shexp.weight"] = ((H, 256), Q4_K)
        t[p + "ffn_up_shexp.weight"] = ((H, 256), Q4_K)
        t[p + "ffn_down_shexp.weight"] = ((256, H), Q6_K)
    else:
        t[p + "ffn_gate.weight"] = ((H, 512), Q4_K)
        t[p + "ffn_up.weight"] = ((H, 512), Q4_K)
        t[p + "ffn_down.weight"] = ((512, H), Q6_K)
    if mtp:
        t[p + "nextn.eh_proj.weight"] = ((2 * H, H), Q4_K)
        t[p + "nextn.enorm.weight"] = ((H,), F32)
        t[p + "nextn.hnorm.weight"] = ((HCD,), F32)
        t[p + "nextn.hc_head_norm.weight"] = ((H, HC), F32)
        t[p + "nextn.hc_head_down.weight"] = ((HCD, HCLR), F32)
        t[p + "nextn.hc_head_up.weight"] = ((HCLR, HCD), F32)
    return t


def base_tensors(fused=True, moe=True, ple=False, mtp=0, n_layer=8):
    t = {"token_embd.weight": ((H, VOCAB), Q6_K),
         "output_hc_norm.weight": ((H, HC), F32),
         "output_hc_down.weight": ((HCD, HCLR), F32),
         "output_hc_up.weight": ((HCLR, HCD), F32)}
    if ple:
        t["per_layer_token_embd.weight"] = ((64, 400), F32)
    for i in range(n_layer):
        t.update(block_tensors(i, "full" if (i + 1) % 4 == 0 else "linear",
                               fused, moe, ple and i == 1))
    for i in range(n_layer, n_layer + mtp):
        t.update(block_tensors(i, "full", fused, moe, mtp=True))
    return t


def enc_str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def enc_value(v):
    if isinstance(v, tuple) and v[0] == "u64":
        return (struct.pack("<I", 9) + struct.pack("<I", 10)
                + struct.pack("<Q", len(v[1]))
                + b"".join(struct.pack("<Q", x) for x in v[1]))
    if type(v) is bool:
        return struct.pack("<I", 7) + struct.pack("<B", v)
    if type(v) is int:
        return struct.pack("<I", 4) + struct.pack("<I", v)
    if type(v) is float:
        return struct.pack("<I", 6) + struct.pack("<f", v)
    if type(v) is str:
        return struct.pack("<I", 8) + enc_str(v)
    if type(v) is list:
        if v and type(v[0]) is bool:
            return (struct.pack("<I", 9) + struct.pack("<I", 7)
                    + struct.pack("<Q", len(v))
                    + b"".join(struct.pack("<B", x) for x in v))
        if v and type(v[0]) is str:
            return (struct.pack("<I", 9) + struct.pack("<I", 8)
                    + struct.pack("<Q", len(v))
                    + b"".join(enc_str(x) for x in v))
        return (struct.pack("<I", 9) + struct.pack("<I", 4)
                + struct.pack("<Q", len(v))
                + b"".join(struct.pack("<I", x) for x in v))
    raise TypeError(v)


def build(md, tensors):
    out = [b"GGUF", struct.pack("<IQQ", 3, len(tensors), len(md))]
    for k, v in md.items():
        out += [enc_str(k), enc_value(v)]
    offset, infos, blobs = 0, [], []
    for name, (dims, tid) in tensors.items():
        be, bb = BLOCK[tid]
        size = (dims[0] // be) * bb
        for d in dims[1:]:
            size *= d
        infos.append(enc_str(name) + struct.pack("<I", len(dims))
                     + b"".join(struct.pack("<Q", d) for d in dims)
                     + struct.pack("<IQ", tid, offset))
        pad = (-size) % 32
        blobs.append(b"\0" * (size + pad))
        offset += size + pad
    head = b"".join(out + infos)
    head += b"\0" * (-len(head) % 32)
    return head + b"".join(blobs)


CASES = []


def case(name, fn):
    CASES.append((name, fn))


def accept(md, tensors, **facts):
    cfg = validate(build(md, tensors))
    for k, want in facts.items():
        got = getattr(cfg, k)
        assert got == want, f"{k}={got!r} want {want!r}"
    return cfg


def reject(md, tensors, needle):
    try:
        validate(build(md, tensors))
    except Qwen4Error as e:
        assert needle in str(e), f"error {e!r} lacks {needle!r}"
        return
    raise AssertionError(f"accepted, want reject containing {needle!r}")


def mut_md(**kw):
    md = base_md()
    for k, v in kw.items():
        if v is ...:
            del md[k]
        else:
            md[k] = v
    return md


# H1 coherent accepts (fused MoE, separate, dense, untied, Q5/Q8 types)
case("H1 fused MoE", lambda: accept(
    base_md(), base_tensors(), recurrent=(1, 1, 1, 0, 1, 1, 1, 0),
    hc_dim=1024, key_dim=128, value_dim=256, conv_dim=512,
    indexer_kpool=4, tied_embeddings=True, tokenizer_pre="qwen4",
    quant_types=("Q4_K", "Q6_K"), kernel_missing=(), ple_layer=-1))
case("H2 separate forms", lambda: accept(base_md(), base_tensors(fused=False)))
def dense():
    md = mut_md(**{"qwen4exp.expert_count": ..., "qwen4exp.expert_used_count": ...,
                   "qwen4exp.expert_feed_forward_length": ...,
                   "qwen4exp.expert_shared_feed_forward_length": ...})
    accept(md, base_tensors(moe=False), expert_count=0)
case("H5 dense fallback", dense)
def untied_q5q8():
    t = base_tensors()
    t["output.weight"] = ((H, VOCAB), Q8_0)
    t["blk.0.attn_qkv_gate.weight"] = ((H, 768), Q5_K)
    accept(base_md(), t, tied_embeddings=False,
           quant_types=("Q4_K", "Q5_K", "Q6_K", "Q8_0"),
           kernel_missing=("Q5_K", "Q8_0"))
case("H1/H5 untied Q5_K+Q8_0 flagged kernel-missing", untied_q5q8)

# H2 ambiguous merged+separate
for extra, dims in [("blk.0.hc_attn_down.weight", (HCD, HCLR)),
                    ("blk.0.attn_qkv.weight", (H, 512)),
                    ("blk.0.ssm_beta.weight", (H, 4)),
                    ("blk.3.attn_q.weight", (H, 512)),
                    ("blk.0.ffn_gate_exps.weight", (H, FEXP, NEXP))]:
    def amb(extra=extra, dims=dims):
        t = base_tensors(); t[extra] = (dims, F32 if "hc_" in extra else Q4_K)
        reject(base_md(), t, "ambiguous")
    case(f"H2 ambiguous {extra}", amb)

# H3 HC / indexer / compress
for name, kw, needle in [
        ("hc count 1", {"qwen4exp.hyper_connection.count": 1}, "hyper_connection.count"),
        ("hc low_rank 0", {"qwen4exp.hyper_connection.low_rank": 0}, "low_rank"),
        ("indexer heads missing", {"qwen4exp.attention.indexer.head_count": ...}, "indexer.head_count"),
        ("indexer top_k 0", {"qwen4exp.attention.indexer.top_k": 0}, "indexer.top_k"),
        ("ratio mixed", {"qwen4exp.attention.compress_ratios": [0, 0, 0, 4, 0, 0, 0, 8]}, "share one"),
        ("ratio 1", {"qwen4exp.attention.compress_ratios": [0, 0, 0, 1, 0, 0, 0, 1]}, "compress ratio"),
        ("ratio not divide topk", {"qwen4exp.attention.compress_ratios": [0, 0, 0, 3, 0, 0, 0, 3]}, "divide"),
        ("ratio on linear", {"qwen4exp.attention.compress_ratios": [4, 0, 0, 4, 0, 0, 0, 4]}, "linear"),
        ("ratio 0 on full", {"qwen4exp.attention.compress_ratios": [0] * 8}, "full-attention"),
        ("ratio len", {"qwen4exp.attention.compress_ratios": [0, 0, 0, 4]}, "compress_ratios len")]:
    case(f"H3 {name}", lambda kw=kw, n=needle: reject(mut_md(**kw), base_tensors(), n))
case("H3 no compress_ratios accepts kpool=0", lambda: accept(
    mut_md(**{"qwen4exp.attention.compress_ratios": ...}),
    base_tensors(), indexer_kpool=0))

# H4 metadata strictness
for name, kw, needle in [
        ("arch qwen35moe", {"general.architecture": "qwen35moe"}, "qwen4exp"),
        ("block_count 0", {"qwen4exp.block_count": 0}, "block_count"),
        ("eps wrong type", {"qwen4exp.attention.layer_norm_rms_epsilon": 1}, "not f32"),
        ("rope_dim odd", {"qwen4exp.rope.dimension_count": 15}, "dimension_count"),
        ("sections sum", {"qwen4exp.rope.dimension_sections": [11, 11, 10, 0]}, "sections sum"),
        ("ssm inner", {"qwen4exp.ssm.inner_size": 128}, "inner_size"),
        ("heads not multiple", {"qwen4exp.attention.head_count": 5}, "multiple"),
        ("used>count", {"qwen4exp.expert_used_count": 9}, "expert_used_count"),
        ("used 0", {"qwen4exp.expert_used_count": 0}, "expert_used_count"),
        ("unknown scaling", {"qwen4exp.rope.scaling.type": "yarn"}, "unknown semantic"),
        ("unknown sinkhorn", {"qwen4exp.hyper_connection.sinkhorn_iterations": 4}, "unknown semantic"),
        ("unknown sliding", {"qwen4exp.attention.sliding_window": 128}, "unknown semantic")]:
    case(f"H4 {name}", lambda kw=kw, n=needle: reject(mut_md(**kw), base_tensors(), n))
def recurrent_override():
    md = mut_md(**{"qwen4exp.attention.recurrent_layers": [True] * 8,
                   "qwen4exp.attention.compress_ratios": ...})
    t = {"token_embd.weight": ((H, VOCAB), Q6_K),
         "output_hc_norm.weight": ((H, HC), F32),
         "output_hc_down.weight": ((HCD, HCLR), F32),
         "output_hc_up.weight": ((HCLR, HCD), F32)}
    for i in range(8):
        t.update(block_tensors(i, "linear"))
    accept(md, t, recurrent=(1,) * 8)
case("H4 recurrent_layers overrides interval", recurrent_override)

# H5 tensor exactness / types
for name, extra, dims, tid in [
        ("attn_norm leftover", "blk.0.attn_norm.weight", (H,), F32),
        ("post_attention_norm leftover", "blk.0.post_attention_norm.weight", (H,), F32),
        ("output_norm leftover", "output_norm.weight", (H,), F32),
        ("dense ffn beside experts", "blk.0.ffn_gate.weight", (H, 512), Q4_K),
        ("indexer on linear", "blk.0.indexer.q_proj.weight", (H, 128), Q4_K),
        ("ssm on full", "blk.3.ssm_a", (4,), F32),
        ("extra blk.8", "blk.8.hc_attn_norm.weight", (H, HC), F32),
        ("bias", "blk.3.attn_q.bias", (512,), F32)]:
    def extra_case(extra=extra, dims=dims, tid=tid):
        t = base_tensors(); t[extra] = (dims, tid)
        reject(base_md(), t, "unexpected tensor")
    case(f"H5 {name}", extra_case)
def missing_wrongdims_types():
    t = base_tensors(); del t["blk.3.indexer.k_proj.weight"]
    reject(base_md(), t, "missing tensor blk.3.indexer.k_proj")
    t = base_tensors(); t["blk.0.hc_attn_up.weight"] = ((HCD, HCLR), F32)
    reject(base_md(), t, "dims=")
    t = base_tensors(); t["blk.0.hc_attn_norm.weight"] = ((H, HC), Q8_0)
    reject(base_md(), t, "expected F32")
    t = base_tensors(); t["blk.0.ssm_out.weight"] = ((256, H), F16)
    reject(base_md(), t, "Q4_K(12)")
case("H5 missing/dims/type fences", missing_wrongdims_types)

# H6 PLE
def ple_accept():
    md = base_md(); md.update(ple_md())
    accept(md, base_tensors(ple=True), ple_layer=1, ple_n_heads=4,
           ple_head_dim=64, ple_rows=400)
case("H6 PLE coherent (u64 multipliers)", ple_accept)
def ple_rejects():
    for mutate, needle in [
            (lambda md: md.update({"qwen4exp.ple.layers": [1, 2]}), "only one"),
            (lambda md: md.update({"qwen4exp.ple.layers": [3]}), "not a linear"),
            (lambda md: md.update({"qwen4exp.ple.ngram_size": 1}), "ngram_size"),
            (lambda md: md.update({"qwen4exp.ple.head_offsets": ("u64", [0, 50, 200, 300])}), "overlap"),
            (lambda md: md.update({"qwen4exp.ple.head_vocab_sizes": ("u64", [100, 0, 100, 100])}), "empty"),
            (lambda md: md.update({"qwen4exp.ple.layer_multipliers": ("u64", [7])}), "multipliers"),
            (lambda md: md.pop("qwen4exp.ple.conv_kernel"), "partial PLE")]:
        md = base_md(); md.update(ple_md()); mutate(md)
        reject(md, base_tensors(ple=True), needle)
    md = base_md(); md.update(ple_md())
    t = base_tensors(ple=True); t["per_layer_token_embd.weight"] = ((64, 399), F32)
    reject(md, t, "too few")
    reject(base_md(), base_tensors(ple=True), "unexpected tensor")
    md = base_md(); md.update(ple_md())
    reject(md, base_tensors(ple=False), "per_layer_token_embd")
case("H6 PLE rejects", ple_rejects)

# H7 nextn/MTP
def mtp_accept():
    md = mut_md(**{"qwen4exp.block_count": 9,
                   "qwen4exp.nextn_predict_layers": 1,
                   "qwen4exp.attention.compress_ratios": [0, 0, 0, 4, 0, 0, 0, 4, 4],
                   "qwen4exp.expert_feed_forward_length": [FEXP] * 9})
    accept(md, base_tensors(mtp=1), n_layer=8, n_nextn=1)
case("H7 MTP coherent (hnorm hc_dim)", mtp_accept)
def mtp_rejects():
    md = mut_md(**{"qwen4exp.block_count": 9, "qwen4exp.nextn_predict_layers": 9})
    reject(md, base_tensors(mtp=1), "nextn_predict_layers")
    md = mut_md(**{"qwen4exp.block_count": 9, "qwen4exp.nextn_predict_layers": 1,
                   "qwen4exp.attention.compress_ratios": [0, 0, 0, 4, 0, 0, 0, 4, 4]})
    t = base_tensors(mtp=1); del t["blk.8.nextn.eh_proj.weight"]
    reject(md, t, "missing tensor blk.8.nextn.eh_proj")
    t = base_tensors(); t["blk.0.nextn.eh_proj.weight"] = ((2 * H, H), Q4_K)
    reject(base_md(), t, "unexpected tensor")
    t = base_tensors(mtp=1); t["blk.8.nextn.hnorm.weight"] = ((H,), F32)
    reject(md, t, "dims=")
case("H7 MTP rejects", mtp_rejects)

# H8 tokenizer
case("H8 pre qwen35 accepts distinct", lambda: accept(
    mut_md(**{"tokenizer.ggml.pre": "qwen35",
              "tokenizer.ggml.merges": ["a b"]}),
    base_tensors(), tokenizer_pre="qwen35"))
case("H8 absent tokenizer accepts", lambda: accept(
    mut_md(**{k: ... for k in list(base_md()) if k.startswith("tokenizer.")}),
    base_tensors(), tokenizer_pre=None))
for name, kw, needle in [
        ("pre qwen2", {"tokenizer.ggml.pre": "qwen2"}, "tokenizer.ggml.pre"),
        ("model not gpt2", {"tokenizer.ggml.model": "llama"}, "tokenizer.ggml.model"),
        ("tokens>vocab", {"tokenizer.ggml.tokens": ["x"] * (VOCAB + 1)}, "tokens"),
        ("eos>=vocab", {"tokenizer.ggml.eos_token_id": VOCAB}, "eos_token_id"),
        ("merges not strings", {"tokenizer.ggml.merges": [1, 2]}, "merges")]:
    case(f"H8 {name}", lambda kw=kw, n=needle: reject(mut_md(**kw), base_tensors(), n))


def main():
    failed = 0
    for name, fn in CASES:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001 - gate reports, then exits 1
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(CASES) - failed}/{len(CASES)} cases pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
