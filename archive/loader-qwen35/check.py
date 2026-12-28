#!/usr/bin/env python3
"""s106 gate: synthetic qwen35 GGUFs (zero weights, in-memory, no
download) vs qwen35_validate.validate. Each case asserts accept with
config facts, or reject with Qwen35Error naming the offender.
Run: python3 -I loader-qwen35/check.py"""
import copy
import struct
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from qwen35_validate import Qwen35Error, validate  # noqa: E402

F32, Q4_K, Q6_K, Q8_0 = 0, 12, 14, 8
BLOCK = {F32: (1, 4), Q4_K: (256, 144), Q6_K: (256, 210), Q8_0: (32, 34)}

# Base coherent shape: h=256 ffn=512 nq=4 nkv=2 d=64 vocab=512,
# 8 trunk layers interval 4 -> kinds L L L F L L L F.
# ssm: conv4 state64 n_k2 n_v4 inner256 -> key128 value256 conv512.
H, FFN, NQ, NKV, D, VOCAB = 256, 512, 4, 2, 64, 512


def base_md():
    return {
        "general.architecture": "qwen35",
        "general.alignment": 32,
        "qwen35.context_length": 4096,
        "qwen35.embedding_length": H,
        "qwen35.block_count": 8,
        "qwen35.feed_forward_length": FFN,
        "qwen35.attention.head_count": NQ,
        "qwen35.attention.head_count_kv": NKV,
        "qwen35.attention.key_length": D,
        "qwen35.attention.value_length": D,
        "qwen35.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen35.rope.freq_base": 10000000.0,
        "qwen35.rope.dimension_count": 16,
        "qwen35.rope.dimension_sections": [3, 3, 2, 0],
        "qwen35.full_attention_interval": 4,
        "qwen35.ssm.conv_kernel": 4,
        "qwen35.ssm.inner_size": 256,
        "qwen35.ssm.state_size": 64,
        "qwen35.ssm.time_step_rank": 4,
        "qwen35.ssm.group_count": 2,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen2",
        "tokenizer.ggml.tokens": ["<unk>"] * VOCAB,
        "tokenizer.ggml.bos_token_id": 0,
        "tokenizer.ggml.eos_token_id": 1,
    }


def block_tensors(i, kind, fused=True):
    p, t = f"blk.{i}.", {}
    t[p + "attn_norm.weight"] = ((H,), F32)
    t[p + "post_attention_norm.weight"] = ((H,), F32)
    if kind == "linear":
        if fused:
            t[p + "attn_qkv_gate.weight"] = ((H, 768), Q4_K)   # 2*128+2*256
            t[p + "ssm_beta_alpha.weight"] = ((H, 8), Q4_K)
        else:
            t[p + "attn_qkv.weight"] = ((H, 512), Q4_K)        # 2*128+256
            t[p + "attn_gate.weight"] = ((H, 256), Q4_K)
            t[p + "ssm_beta.weight"] = ((H, 4), Q4_K)
            t[p + "ssm_alpha.weight"] = ((H, 4), Q4_K)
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
    t[p + "ffn_gate.weight"] = ((H, FFN), Q4_K)
    t[p + "ffn_up.weight"] = ((H, FFN), Q4_K)
    t[p + "ffn_down.weight"] = ((FFN, H), Q6_K)
    if kind == "mtp":
        t[p + "nextn.eh_proj.weight"] = ((2 * H, H), Q4_K)
        t[p + "nextn.enorm.weight"] = ((H,), F32)
        t[p + "nextn.hnorm.weight"] = ((H,), F32)
    return t


def base_tensors(n_layer=8, fused=True, mtp=0):
    t = {"token_embd.weight": ((H, VOCAB), Q6_K),
         "output_norm.weight": ((H,), F32)}
    for i in range(n_layer):
        t.update(block_tensors(i, "full" if (i + 1) % 4 == 0 else "linear", fused))
    for i in range(n_layer, n_layer + mtp):
        t.update(block_tensors(i, "mtp", fused))
    return t


def enc_str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def enc_value(v):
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
    return validate(build(md or base_md(), tensors or base_tensors()))


def reject(substr, md=None, tensors=None):
    try:
        accept(md, tensors)
    except Qwen35Error as e:
        assert substr in str(e), f"{substr!r} not in error {e!r}"
        return str(e)
    raise AssertionError(f"silent accept, expected reject naming {substr!r}")


@case("H1 coherent hybrid fused accepts, config echoes")
def _():
    c = accept()
    assert c.recurrent == (1, 1, 1, 0, 1, 1, 1, 0), c.recurrent
    assert (c.key_dim, c.value_dim, c.conv_dim) == (128, 256, 512)
    assert c.tied_embeddings and c.vocab == VOCAB and c.n_layer == 8
    assert c.rope_dimension_sections == (3, 3, 2, 0) and c.norm_plus_one


@case("H2 separate linear forms accept; fused full qkv accepts")
def _():
    t = base_tensors(fused=False)  # linear separate + full fused qkv
    c = accept(tensors=t)
    assert c.n_layer == 8


@case("H2 fused+separate coexistence rejects ambiguous")
def _():
    t = base_tensors(); t["blk.0.attn_qkv.weight"] = ((H, 512), Q4_K)
    reject("ambiguous", tensors=t)
    t = base_tensors(); t["blk.0.ssm_beta.weight"] = ((H, 4), Q4_K)
    reject("ambiguous", tensors=t)
    t = base_tensors(); t["blk.3.attn_qkv.weight"] = ((H, 768), Q4_K)
    reject("ambiguous", tensors=t)


@case("H3 layer-kind mismatches reject")
def _():
    t = base_tensors()  # full set on linear layer 0: drop ssm, add attn_q
    del t["blk.0.ssm_out.weight"]; t["blk.0.attn_q.weight"] = ((H, 512), Q4_K)
    reject("blk.0", tensors=t)
    md = base_md(); md["qwen35.full_attention_interval"] = 1
    reject("missing tensor blk.0.attn_q", md=md)
    md = base_md(); md["qwen35.full_attention_interval"] = 0
    reject("full_attention_interval", md=md)


@case("H3 recurrent_layers overrides interval; bad arrays reject")
def _():
    md = base_md()
    md["qwen35.attention.recurrent_layers"] = [True] * 8
    t = {"token_embd.weight": ((H, VOCAB), Q6_K),
         "output_norm.weight": ((H,), F32)}
    for i in range(8):
        t.update(block_tensors(i, "linear"))
    assert accept(md, t).recurrent == (True,) * 8
    md2 = base_md(); md2["qwen35.attention.recurrent_layers"] = [True] * 7
    reject("recurrent_layers", md=md2)


@case("H4 metadata strictness rejects")
def _():
    for key, val, sub in [
            ("general.architecture", "qwen35moe", "qwen35moe"),
            ("general.architecture", "qwen3", "architecture"),
            ("qwen35.embedding_length", 0, "embedding_length"),
            ("qwen35.embedding_length", "256", "embedding_length"),
            ("qwen35.attention.head_count", 5, "head_count"),
            ("qwen35.attention.value_length", 32, "value_length"),
            ("qwen35.rope.dimension_count", 15, "dimension_count"),
            ("qwen35.rope.dimension_count", 128, "dimension_count"),
            ("qwen35.rope.dimension_sections", [11, 11, 10, 0], "dimension_sections"),
            ("qwen35.rope.dimension_sections", [3, 3, 2], "dimension_sections"),
            ("qwen35.ssm.inner_size", 512, "inner_size"),
            ("qwen35.attention.layer_norm_rms_epsilon", 2.0, "epsilon"),
            ("qwen35.rope.freq_base", -1.0, "freq_base")]:
        md = base_md(); md[key] = val
        reject(sub, md=md)
    for key in ["qwen35.ssm.conv_kernel", "qwen35.rope.dimension_sections",
                "qwen35.context_length", "qwen35.rope.freq_base"]:
        md = base_md(); del md[key]
        reject(key.split(".")[-1], md=md)


@case("H5 unknown keys / extras / wrong types reject, zero silent")
def _():
    for key, val in [("qwen35.rope.scaling.type", "yarn"),
                     ("qwen35.attention.sliding_window", 128),
                     ("qwen35.expert_count", 8),
                     ("qwen35.attention.query_pre_attn_scalar", 64)]:
        md = base_md(); md[key] = val
        reject(key, md=md)
    t = base_tensors(); t["blk.0.ffn_norm.weight"] = ((H,), F32)
    reject("unexpected tensor blk.0.ffn_norm", tensors=t)
    t = base_tensors(); t["cls_out.weight"] = ((H, H), Q4_K)
    reject("unexpected tensor cls_out", tensors=t)
    t = base_tensors(); t["blk.8.attn_norm.weight"] = ((H,), F32)
    reject("unexpected tensor blk.8", tensors=t)
    t = base_tensors(); del t["blk.3.attn_q_norm.weight"]
    reject("missing tensor blk.3.attn_q_norm", tensors=t)
    t = base_tensors(); t["blk.3.attn_q.weight"] = ((H, 256), Q4_K)  # no gate
    reject("blk.3.attn_q.weight dims", tensors=t)
    t = base_tensors(); t["blk.0.ssm_conv1d.weight"] = ((4, 512), Q8_0)
    reject("ssm_conv1d", tensors=t)
    t = base_tensors(); t["blk.0.ffn_gate.weight"] = ((H, FFN), Q8_0)
    reject("ffn_gate", tensors=t)
    t = base_tensors(); t["blk.0.attn_norm.weight"] = ((H,), Q8_0)
    reject("attn_norm", tensors=t)


@case("H5 shape policy: quantized ne0 % 256 rejects")
def _():
    md = base_md(); md["qwen35.embedding_length"] = 128
    t = base_tensors(); t["token_embd.weight"] = ((128, VOCAB), Q6_K)
    # K-block format itself requires ne0 % 256, so the reference
    # parser rejects before the validator shape-policy line: either
    # way a named reject, never a silent accept.
    reject("token_embd", md=md, tensors=t)


@case("H6 nextn/MTP shape accepts and fences")
def _():
    md = base_md(); md["qwen35.block_count"] = 9
    md["qwen35.nextn_predict_layers"] = 1
    c = accept(md, base_tensors(mtp=1))
    assert (c.n_layer, c.n_nextn, c.block_count) == (8, 1, 9)
    t = base_tensors(mtp=1); del t["blk.8.nextn.eh_proj.weight"]
    reject("missing tensor blk.8.nextn.eh_proj", md=md, tensors=t)
    md2 = base_md(); md2["qwen35.nextn_predict_layers"] = 8
    reject("nextn_predict_layers", md=md2)
    t = base_tensors(); t["blk.7.nextn.eh_proj.weight"] = ((2 * H, H), Q4_K)
    reject("unexpected tensor blk.7.nextn", tensors=t)
    md3 = copy.deepcopy(md)
    md3["qwen35.attention.recurrent_layers"] = [True, True, True, False] * 2 + [True]
    reject("non-recurrent", md=md3, tensors=base_tensors(mtp=1))


@case("H7 untied accepts; tokenizer fences reject")
def _():
    t = base_tensors(); t["output.weight"] = ((H, VOCAB), Q6_K)
    assert not accept(tensors=t).tied_embeddings
    md = base_md(); md["tokenizer.ggml.tokens"] = ["x"] * (VOCAB + 1)
    reject("tokens", md=md)
    md = base_md(); md["tokenizer.ggml.eos_token_id"] = VOCAB
    reject("eos_token_id", md=md)
    md = base_md(); md["tokenizer.ggml.pre"] = "llama3"
    reject("tokenizer.ggml.pre", md=md)
    md = {k: v for k, v in base_md().items()
          if not k.startswith("tokenizer.")}
    assert accept(md).vocab == VOCAB


@case("format errors surface as Qwen35Error, not tracebacks")
def _():
    for blob in [b"", b"GGUF", b"XXXX" + b"\0" * 64,
                 build(base_md(), base_tensors())[:100]]:
        try:
            validate(blob)
        except Qwen35Error:
            pass
        else:
            raise AssertionError("silent accept of truncated/bad file")


if __name__ == "__main__":
    for name, fn in CASES:
        fn()
        print(f"PASS {name}")
    print(f"s106 gate: {len(CASES)}/{len(CASES)} cases pass [VM t1]")
