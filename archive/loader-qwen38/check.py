#!/usr/bin/env python3
"""s110 gate: synthetic qwen4exp (Qwen3.8) GGUFs (zero weights,
in-memory, no download) vs qwen38_validate.validate. Each case
asserts accept with config facts, or reject with Qwen38Error naming
the offender. Run: python3 -I loader-qwen38/check.py"""
import copy
import struct
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from qwen38_validate import Qwen38Error, validate  # noqa: E402

F32, Q4_K, Q6_K, Q8_0 = 0, 12, 14, 8
BLOCK = {F32: (1, 4), Q4_K: (256, 144), Q6_K: (256, 210), Q8_0: (32, 34)}

# Base geometry per README: h=256 ffn=512 nq=4 nkv=2 d=64 vocab=512,
# 8 trunk layers interval 4 -> L L L F L L L F; ssm conv4 state64
# n_k2 n_v4 inner256; hc=2 hc_dim=512 hc_lr=256; indexer 2x64 top8
# ratio4; MoE 4 experts used2 ff_exp=ff_shexp=256; PLE layer0.
H, FFN, NQ, NKV, D, VOCAB = 256, 512, 4, 2, 64, 512
HC, HC_DIM, HC_LR = 2, 512, 256


def base_md(moe=True, ple=True, mtp=0):
    md = {
        "general.architecture": "qwen4exp",
        "general.alignment": 32,
        "qwen4exp.context_length": 4096,
        "qwen4exp.embedding_length": H,
        "qwen4exp.block_count": 8 + mtp,
        "qwen4exp.feed_forward_length": FFN,
        "qwen4exp.attention.head_count": NQ,
        "qwen4exp.attention.head_count_kv": NKV,
        "qwen4exp.attention.key_length": D,
        "qwen4exp.attention.value_length": D,
        "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen4exp.rope.freq_base": 10000000.0,
        "qwen4exp.rope.dimension_count": 16,
        "qwen4exp.rope.dimension_sections": [3, 3, 2, 0],
        "qwen4exp.full_attention_interval": 4,
        "qwen4exp.attention.compress_ratios":
            [0, 0, 0, 4, 0, 0, 0, 4] + [4] * mtp,
        "qwen4exp.ssm.conv_kernel": 4,
        "qwen4exp.ssm.inner_size": 256,
        "qwen4exp.ssm.state_size": 64,
        "qwen4exp.ssm.time_step_rank": 4,
        "qwen4exp.ssm.group_count": 2,
        "qwen4exp.hyper_connection.count": HC,
        "qwen4exp.hyper_connection.low_rank": HC_LR,
        "qwen4exp.attention.indexer.head_count": 2,
        "qwen4exp.attention.indexer.key_length": 64,
        "qwen4exp.attention.indexer.top_k": 8,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen4",
        "tokenizer.ggml.tokens": ["<unk>"] * VOCAB,
        "tokenizer.ggml.bos_token_id": 0,
        "tokenizer.ggml.eos_token_id": 1,
    }
    if moe:
        md.update({
            "qwen4exp.expert_count": 4,
            "qwen4exp.expert_used_count": 2,
            "qwen4exp.expert_feed_forward_length": 256,
            "qwen4exp.expert_shared_feed_forward_length": 256,
        })
    if ple:
        md.update({
            "qwen4exp.ple.layers": [0],
            "qwen4exp.ple.ngram_size": 3,
            "qwen4exp.ple.heads_per_ngram": 2,
            "qwen4exp.ple.conv_kernel": 4,
            "qwen4exp.ple.eos_token_id": 1,
            "qwen4exp.embedding_length_per_layer_input": 64,
            # 45-bit multipliers: must survive as exact ints, not f32
            "qwen4exp.ple.layer_multipliers":
                [2**44 + 12345, 2**44 + 67890, 9876543210123],
            "qwen4exp.ple.head_offsets": [0, 100, 200, 300],
            "qwen4exp.ple.head_vocab_sizes": [100, 100, 100, 100],
        })
    if mtp:
        md["qwen4exp.nextn_predict_layers"] = mtp
    return md


def hc_module(p, which, fused, t):
    t[p + f"hc_{which}_norm.weight"] = ((H, HC), F32)
    t[p + f"hc_{which}_up.weight"] = ((HC_LR, HC_DIM), Q4_K)
    if fused:
        t[p + f"hc_{which}_down_inject.weight"] = ((HC_DIM, HC_LR + HC), Q4_K)
    else:
        t[p + f"hc_{which}_down.weight"] = ((HC_DIM, HC_LR), Q4_K)
        t[p + f"hc_{which}_inject.weight"] = ((HC_DIM, HC), F32)


def block_tensors(i, kind, fused=True, moe=True, ple=False):
    p, t = f"blk.{i}.", {}
    hc_module(p, "attn", fused, t)
    if kind == "linear":
        if fused:
            t[p + "attn_qkv_gate.weight"] = ((H, 768), Q4_K)  # 2*128+2*256
            t[p + "ssm_beta_alpha.weight"] = ((H, 8), F32)
        else:
            t[p + "attn_qkv.weight"] = ((H, 512), Q4_K)       # 2*128+256
            t[p + "attn_gate.weight"] = ((H, 256), Q4_K)
            t[p + "ssm_beta.weight"] = ((H, 4), F32)
            t[p + "ssm_alpha.weight"] = ((H, 4), F32)
        t[p + "ssm_conv1d.weight"] = ((4, 512), F32)
        t[p + "ssm_dt.bias"] = ((4,), F32)
        t[p + "ssm_a"] = ((4,), F32)
        t[p + "ssm_norm.weight"] = ((64,), F32)
        t[p + "ssm_out.weight"] = ((256, H), Q4_K)
    else:  # full / mtp
        if fused:
            t[p + "attn_q.weight"] = ((H, 2 * NQ * D), Q4_K)
            t[p + "attn_k.weight"] = ((H, NKV * D), Q4_K)
            t[p + "attn_v.weight"] = ((H, NKV * D), Q4_K)
        else:
            t[p + "attn_qkv.weight"] = ((H, 2 * NQ * D + 2 * NKV * D), Q4_K)
        t[p + "attn_output.weight"] = ((NQ * D, H), Q4_K)
        t[p + "attn_q_norm.weight"] = ((D,), F32)
        t[p + "attn_k_norm.weight"] = ((D,), F32)
        t[p + "indexer.q_proj.weight"] = ((H, 128), Q4_K)
        t[p + "indexer.k_proj.weight"] = ((H, 64), F32)
        t[p + "indexer.q_norm.weight"] = ((64,), F32)
        t[p + "indexer.k_norm.weight"] = ((64,), F32)
    if ple:
        t[p + "ple_key.weight"] = ((H, HC_DIM), Q4_K)
        t[p + "ple_value.weight"] = ((H, H), Q4_K)
        for nm in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"):
            t[p + nm + ".weight"] = ((H, HC), F32)
        t[p + "ple_conv1d.weight"] = ((4, 1, HC_DIM), F32)
    hc_module(p, "ffn", fused, t)
    if moe:
        t[p + "ffn_gate_inp.weight"] = ((H, 4), F32)
        if fused:
            t[p + "ffn_gate_up_exps.weight"] = ((H, 512, 4), Q4_K)
        else:
            t[p + "ffn_gate_exps.weight"] = ((H, 256, 4), Q4_K)
            t[p + "ffn_up_exps.weight"] = ((H, 256, 4), Q4_K)
        t[p + "ffn_down_exps.weight"] = ((256, H, 4), Q6_K)
        t[p + "ffn_gate_inp_shexp.weight"] = ((H,), F32)
        t[p + "ffn_gate_shexp.weight"] = ((H, 256), Q4_K)
        t[p + "ffn_up_shexp.weight"] = ((H, 256), Q4_K)
        t[p + "ffn_down_shexp.weight"] = ((256, H), Q6_K)
    else:
        t[p + "ffn_gate.weight"] = ((H, FFN), Q4_K)
        t[p + "ffn_up.weight"] = ((H, FFN), Q4_K)
        t[p + "ffn_down.weight"] = ((FFN, H), Q6_K)
    if kind == "mtp":
        t[p + "nextn.eh_proj.weight"] = ((2 * H, H), Q4_K)
        t[p + "nextn.enorm.weight"] = ((H,), F32)
        t[p + "nextn.hnorm.weight"] = ((HC_DIM,), F32)
        t[p + "nextn.hc_head_norm.weight"] = ((H, HC), F32)
        t[p + "nextn.hc_head_down.weight"] = ((HC_DIM, HC_LR), Q4_K)
        t[p + "nextn.hc_head_up.weight"] = ((HC_LR, HC_DIM), Q4_K)
    return t


def base_tensors(fused=True, moe=True, ple=True, mtp=0):
    t = {"token_embd.weight": ((H, VOCAB), Q6_K),
         "output_hc_norm.weight": ((H, HC), F32),
         "output_hc_down.weight": ((HC_DIM, HC_LR), Q4_K),
         "output_hc_up.weight": ((HC_LR, HC_DIM), Q4_K)}
    if ple:
        t["per_layer_token_embd.weight"] = ((64, 400), F32)
    for i in range(8):
        t.update(block_tensors(i, "full" if (i + 1) % 4 == 0 else "linear",
                               fused, moe, ple and i == 0))
    for i in range(8, 8 + mtp):
        t.update(block_tensors(i, "mtp", fused, moe))
    return t


def enc_str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def enc_value(v):
    if type(v) is bool:
        return struct.pack("<I", 7) + struct.pack("<B", v)
    if type(v) is int:
        if v > 0xFFFFFFFF:
            return struct.pack("<I", 10) + struct.pack("<Q", v)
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
        if v and max(v) > 0xFFFFFFFF:  # u64 array (PLE hash constants)
            return (struct.pack("<I", 9) + struct.pack("<I", 10)
                    + struct.pack("<Q", len(v))
                    + b"".join(struct.pack("<Q", x) for x in v))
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
        blobs.append(b"\0" * size)
        offset += (size + 31) // 32 * 32
        blobs[-1] += b"\0" * (offset - sum(len(b) for b in blobs))
    head = b"".join(out + infos)
    head += b"\0" * (-len(head) % 32)
    return head + b"".join(blobs)


CASES = []


def case(name):
    def deco(fn):
        CASES.append((name, fn))
        return fn
    return deco


def accept(md=None, tensors=None):
    return validate(build(md if md is not None else base_md(),
                          tensors if tensors is not None else base_tensors()))


def reject(substr, md=None, tensors=None):
    try:
        accept(md, tensors)
    except Qwen38Error as e:
        assert substr in str(e), f"{substr!r} not in error {e!r}"
        return str(e)
    raise AssertionError(f"silent accept, expected reject naming {substr!r}")


@case("H1 coherent MoE+PLE fused accepts, config echoes")
def _():
    c = accept()
    assert c.recurrent == (1, 1, 1, 0, 1, 1, 1, 0), c.recurrent
    assert (c.key_dim, c.value_dim, c.conv_dim) == (128, 256, 512)
    assert (c.hc_count, c.hc_dim, c.hc_low_rank) == (2, 512, 256)
    assert c.indexer_kpool == 4 and c.indexer_top_k == 8
    assert (c.n_expert, c.n_expert_used) == (4, 2)
    assert (c.ple_layer, c.ple_ngram_size, c.ple_n_heads,
            c.ple_head_dim, c.ple_rows) == (0, 3, 4, 64, 400)
    assert c.tied_embeddings and c.vocab == VOCAB and c.n_layer == 8


@case("H2 separate merge forms accept; flat HC norms accept")
def _():
    c = accept(tensors=base_tensors(fused=False))
    assert c.n_layer == 8
    t = base_tensors()  # ALLOW_RESHAPE: (hc_dim,) instead of (h,hc)
    t["output_hc_norm.weight"] = ((HC_DIM,), F32)
    t["blk.0.hc_attn_norm.weight"] = ((HC_DIM,), F32)
    t["blk.0.ple_conv1d.weight"] = ((4, HC_DIM), F32)
    assert accept(tensors=t).hc_dim == HC_DIM


@case("H2 fused+separate coexistence rejects ambiguous (each family)")
def _():
    for extra in [("blk.0.hc_attn_down.weight", ((HC_DIM, HC_LR), Q4_K)),
                  ("blk.0.attn_qkv.weight", ((H, 512), Q4_K)),
                  ("blk.0.ssm_beta.weight", ((H, 4), F32)),
                  ("blk.0.ffn_gate_exps.weight", ((H, 256, 4), Q4_K)),
                  ("blk.3.attn_qkv.weight", ((H, 768), Q4_K))]:
        t = base_tensors(); t[extra[0]] = extra[1]
        reject("ambiguous", tensors=t)


@case("H3 dense branch accepts; dense/MoE crossovers reject")
def _():
    c = accept(base_md(moe=False), base_tensors(moe=False))
    assert c.n_expert == 0 and c.expert_feed_forward_length == ()
    t = base_tensors(moe=False)
    t["blk.0.ffn_gate_exps.weight"] = ((H, 256, 4), Q4_K)
    reject("unexpected tensor blk.0.ffn_gate_exps",
           md=base_md(moe=False), tensors=t)
    t = base_tensors(); t["blk.0.ffn_gate.weight"] = ((H, FFN), Q4_K)
    reject("unexpected tensor blk.0.ffn_gate.weight", tensors=t)
    for key, val, sub in [
            ("qwen4exp.expert_used_count", 5, "expert_used_count"),
            ("qwen4exp.expert_used_count", 0, "expert_used_count")]:
        md = base_md(); md[key] = val
        reject(sub, md=md)
    md = base_md(moe=False); md["qwen4exp.expert_used_count"] = 2
    reject("dense", md=md, tensors=base_tensors(moe=False))
    md = base_md(); md["qwen4exp.expert_feed_forward_length"] = [256] * 8
    assert accept(md).expert_feed_forward_length == (256,) * 8
    md = base_md(); md["qwen4exp.expert_feed_forward_length"] = [256] * 7
    reject("expert_feed_forward_length", md=md)


@case("H4 HC/indexer/compress-ratio strictness rejects")
def _():
    for key, val, sub in [
            ("general.architecture", "qwen38", "qwen38"),
            ("general.architecture", "qwen35", "architecture"),
            ("qwen4exp.hyper_connection.count", 1, "hyper_connection.count"),
            ("qwen4exp.hyper_connection.count", 0, "hyper_connection.count"),
            ("qwen4exp.hyper_connection.low_rank", 0, "low_rank"),
            ("qwen4exp.attention.indexer.head_count", 0, "indexer.head_count"),
            ("qwen4exp.attention.indexer.top_k", 0, "indexer.top_k"),
            ("qwen4exp.attention.indexer.top_k", 6, "compress ratio"),
            ("qwen4exp.attention.compress_ratios",
             [0, 0, 0, 4, 0, 0, 0], "compress_ratios"),
            ("qwen4exp.attention.compress_ratios",
             [4, 0, 0, 4, 0, 0, 0, 4], "linear layer"),
            ("qwen4exp.attention.compress_ratios",
             [0, 0, 0, 0, 0, 0, 0, 4], "full layer"),
            ("qwen4exp.attention.compress_ratios",
             [0, 0, 0, 4, 0, 0, 0, 8], "share one compress ratio"),
            ("qwen4exp.attention.compress_ratios",
             [0, 0, 0, 1, 0, 0, 0, 1], "compress ratio")]:
        md = base_md(); md[key] = val
        reject(sub, md=md)
    for key in ["qwen4exp.hyper_connection.low_rank",
                "qwen4exp.attention.indexer.key_length"]:
        md = base_md(); del md[key]
        reject(key.split(".")[-1], md=md)
    md = base_md(); del md["qwen4exp.attention.compress_ratios"]
    assert accept(md).indexer_kpool == 0


@case("H5 PLE fences reject; scale/image-token accept")
def _():
    md = base_md(); md["qwen4exp.ple.image_token_id"] = 2
    t = base_tensors(); t["per_layer_token_embd.scale"] = ((1,), F32)
    assert accept(md, t).ple_rows == 400
    for mutate, sub in [
            (lambda m: m.update({"qwen4exp.ple.layers": [0, 1]}), "ple.layers"),
            (lambda m: m.update({"qwen4exp.ple.layers": [8]}), "ple.layers"),
            (lambda m: m.update({"qwen4exp.ple.layers": [3]}), "linear"),
            (lambda m: m.pop("qwen4exp.ple.ngram_size"), "ple.ngram_size"),
            (lambda m: m.update({"qwen4exp.ple.ngram_size": 1}), "ngram_size"),
            (lambda m: m.update({"qwen4exp.ple.ngram_size": 9}), "ngram_size"),
            (lambda m: m.update({"qwen4exp.ple.heads_per_ngram": 33}),
             "head count"),
            (lambda m: m.update({"qwen4exp.ple.head_offsets": [0, 50, 200, 300]}),
             "overlapping"),
            (lambda m: m.update(
                {"qwen4exp.ple.head_vocab_sizes": [100, 0, 100, 100]}),
             "head_vocab_sizes"),
            (lambda m: m.update(
                {"qwen4exp.ple.layer_multipliers": [1, 2]}),
             "layer_multipliers"),
            (lambda m: m.update({"qwen4exp.ple.eos_token_id": VOCAB}),
             "ple.eos_token_id")]:
        md = base_md(); mutate(md)
        reject(sub, md=md)
    md = base_md(ple=False); md["qwen4exp.ple.ngram_size"] = 3
    reject("ple.layers", md=md, tensors=base_tensors(ple=False))
    t = base_tensors(); t["per_layer_token_embd.weight"] = ((64, 399), F32)
    reject("too few", tensors=t)
    t = base_tensors(); t["per_layer_token_embd.weight"] = ((32, 400), F32)
    reject("per_layer_token_embd", tensors=t)
    t = base_tensors(); t["per_layer_token_embd.scale"] = ((1,), Q8_0)
    reject("per_layer_token_embd.scale", tensors=t)
    t = base_tensors(); t["blk.1.ple_key.weight"] = ((H, HC_DIM), Q4_K)
    reject("unexpected tensor blk.1.ple_key", tensors=t)
    t = base_tensors(); del t["blk.0.ple_value.weight"]
    reject("missing tensor blk.0.ple_value", tensors=t)
    c = accept(base_md(ple=False), base_tensors(ple=False))
    assert c.ple_layer == -1 and c.ple_rows == 0


@case("H6 inherited hybrid strictness; recurrent override")
def _():
    for key, val, sub in [
            ("qwen4exp.embedding_length", 0, "embedding_length"),
            ("qwen4exp.attention.head_count", 5, "head_count"),
            ("qwen4exp.attention.value_length", 32, "value_length"),
            ("qwen4exp.rope.dimension_count", 15, "dimension_count"),
            ("qwen4exp.rope.dimension_sections", [11, 11, 10, 0],
             "dimension_sections"),
            ("qwen4exp.ssm.inner_size", 512, "inner_size"),
            ("qwen4exp.full_attention_interval", 0, "full_attention_interval")]:
        md = base_md(); md[key] = val
        reject(sub, md=md)
    for key in ["qwen4exp.ssm.conv_kernel", "qwen4exp.context_length",
                "qwen4exp.rope.freq_base", "qwen4exp.feed_forward_length"]:
        md = base_md(); del md[key]
        reject(key.split(".")[-1], md=md)
    # indexer set on a linear layer / ssm set on a full layer
    t = base_tensors()
    t["blk.0.indexer.q_proj.weight"] = ((H, 128), Q4_K)
    reject("unexpected tensor blk.0.indexer", tensors=t)
    t = base_tensors(); del t["blk.3.indexer.k_norm.weight"]
    reject("missing tensor blk.3.indexer.k_norm", tensors=t)
    # recurrent_layers overrides interval (all-linear, no PLE/indexer)
    md = base_md(ple=False)
    md["qwen4exp.attention.recurrent_layers"] = [True] * 8
    del md["qwen4exp.attention.compress_ratios"]
    t = {"token_embd.weight": ((H, VOCAB), Q6_K),
         "output_hc_norm.weight": ((H, HC), F32),
         "output_hc_down.weight": ((HC_DIM, HC_LR), Q4_K),
         "output_hc_up.weight": ((HC_LR, HC_DIM), Q4_K)}
    for i in range(8):
        t.update(block_tensors(i, "linear"))
    assert accept(md, t).recurrent == (True,) * 8
    md2 = base_md(); md2["qwen4exp.attention.recurrent_layers"] = [True] * 7
    reject("recurrent_layers", md=md2)


@case("H7 unknown keys / extras / wrong types reject, zero silent")
def _():
    for key, val in [("qwen4exp.rope.scaling.type", "yarn"),
                     ("qwen4exp.attention.sliding_window", 128),
                     ("qwen4exp.hyper_connection.sinkhorn_iterations", 20),
                     ("qwen4exp.hyper_connection.epsilon", 1e-6),
                     ("qwen4exp.expert_gating_func", 2)]:
        md = base_md(); md[key] = val
        reject(key, md=md)
    for name, spec in [("output_norm.weight", ((H,), F32)),
                       ("blk.0.attn_norm.weight", ((H,), F32)),
                       ("blk.0.post_attention_norm.weight", ((H,), F32)),
                       ("blk.0.ffn_norm.weight", ((H,), F32)),
                       ("blk.8.hc_attn_norm.weight", ((H, HC), F32)),
                       ("cls_out.weight", ((H, H), Q4_K))]:
        t = base_tensors(); t[name] = spec
        reject(f"unexpected tensor {name}", tensors=t)
    t = base_tensors(); del t["blk.3.attn_q_norm.weight"]
    reject("missing tensor blk.3.attn_q_norm", tensors=t)
    t = base_tensors(); t["blk.3.attn_q.weight"] = ((H, 256), Q4_K)  # no gate
    reject("blk.3.attn_q.weight dims", tensors=t)
    for name, spec in [("blk.0.ssm_conv1d.weight", ((4, 512), Q8_0)),
                       ("blk.0.ffn_gate_up_exps.weight", ((H, 512, 4), Q8_0)),
                       ("blk.0.hc_attn_norm.weight", ((H, HC), Q8_0)),
                       ("blk.3.indexer.q_proj.weight", ((H, 128), Q8_0)),
                       ("blk.0.hc_attn_up.weight", ((HC_LR, HC_DIM), Q8_0))]:
        t = base_tensors(); t[name] = spec
        reject(name, tensors=t)


@case("H8 nextn/MTP shape accepts and fences")
def _():
    md, t = base_md(mtp=1), base_tensors(mtp=1)
    c = accept(md, t)
    assert (c.n_layer, c.n_nextn, c.block_count) == (8, 1, 9)
    t2 = base_tensors(mtp=1); del t2["blk.8.nextn.eh_proj.weight"]
    reject("missing tensor blk.8.nextn.eh_proj", md=md, tensors=t2)
    t2 = base_tensors(mtp=1); del t2["blk.8.nextn.hc_head_up.weight"]
    reject("missing tensor blk.8.nextn.hc_head_up", md=md, tensors=t2)
    t2 = base_tensors(mtp=1)
    t2["blk.8.nextn.hnorm.weight"] = ((H,), F32)  # qwen35 shape, wrong here
    reject("blk.8.nextn.hnorm.weight dims", md=md, tensors=t2)
    md2 = base_md(); md2["qwen4exp.nextn_predict_layers"] = 8
    reject("nextn_predict_layers", md=md2)
    t2 = base_tensors(); t2["blk.7.nextn.eh_proj.weight"] = ((2 * H, H), Q4_K)
    reject("unexpected tensor blk.7.nextn", tensors=t2)
    md3 = copy.deepcopy(md)
    md3["qwen4exp.attention.recurrent_layers"] = \
        [True, True, True, False] * 2 + [True]
    reject("non-recurrent", md=md3, tensors=base_tensors(mtp=1))


@case("H9 untied accepts; tokenizer pre fences")
def _():
    t = base_tensors(); t["output.weight"] = ((H, VOCAB), Q6_K)
    assert not accept(tensors=t).tied_embeddings
    md = base_md(); md["tokenizer.ggml.pre"] = "qwen35"
    assert accept(md).vocab == VOCAB
    for pre in ("qwen2", "llama3"):
        md = base_md(); md["tokenizer.ggml.pre"] = pre
        reject("tokenizer.ggml.pre", md=md)
    md = base_md(); md["tokenizer.ggml.tokens"] = ["x"] * (VOCAB + 1)
    reject("tokens", md=md)
    md = base_md(); md["tokenizer.ggml.eos_token_id"] = VOCAB
    reject("eos_token_id", md=md)
    md = {k: v for k, v in base_md().items()
          if not k.startswith("tokenizer.")}
    assert accept(md).vocab == VOCAB


@case("format errors surface as Qwen38Error, not tracebacks")
def _():
    for blob in [b"", b"GGUF", b"XXXX" + b"\0" * 64,
                 build(base_md(), base_tensors())[:100]]:
        try:
            validate(blob)
        except Qwen38Error:
            pass
        else:
            raise AssertionError("silent accept of truncated/bad file")


if __name__ == "__main__":
    for name, fn in CASES:
        fn()
        print(f"PASS {name}")
    print(f"s110 gate: {len(CASES)}/{len(CASES)} cases pass [VM t1]")
