#!/usr/bin/env python3
"""s109 gate: synthetic Qwen3.5 (qwen35) vs Qwen3.8 (qwen4exp) inventory diff.

Inventories are transcribed from local llama.cpp load_arch_tensors /
load_arch_hparams (qwen35.cpp, qwen4exp.cpp, llama-arch.cpp names).
Zero weights, no files read, no download. Asserts the exact set
differences DIFF.md claims (H1-H3, H5, H6 in README.md).
Run: python3 -I arch-qwen38/check.py
"""
import sys

# synthetic dims [VM t1]
H, VOCAB, N_LAYER, INTERVAL = 256, 1024, 8, 4
N_HEAD, N_HEAD_KV, HEAD = 4, 2, 64
FF = 512
SSM_STATE, SSM_GROUP, SSM_RANK, SSM_CONV = 64, 2, 4, 4
KEY_DIM, VAL_DIM = SSM_STATE * SSM_GROUP, SSM_STATE * SSM_RANK
CONV_DIM = KEY_DIM * 2 + VAL_DIM
HC, HC_LR = 4, 32
IDX_HEADS, IDX_DIM = 2, 32
N_EXP, FF_EXP, FF_SHEXP = 8, 128, 256
PLE_LAYER, PLE_DIM, PLE_ROWS, PLE_CONV = 1, 64, 4096, 3

def kinds(n=N_LAYER, interval=INTERVAL):
    return ["L" if (i + 1) % interval else "F" for i in range(n)]

def mixer(il, kind):
    """Shared hybrid mixer tensors (identical names/shapes both archs)."""
    p = f"blk.{il}."
    if kind == "F":
        return {
            p + "attn_q.weight": (H, 2 * N_HEAD * HEAD),  # q + sigmoid gate
            p + "attn_k.weight": (H, N_HEAD_KV * HEAD),
            p + "attn_v.weight": (H, N_HEAD_KV * HEAD),
            p + "attn_output.weight": (N_HEAD * HEAD, H),
            p + "attn_q_norm.weight": (HEAD,),
            p + "attn_k_norm.weight": (HEAD,),
        }
    return {
        p + "attn_qkv_gate.weight": (H, KEY_DIM * 2 + VAL_DIM * 2),  # fused
        p + "ssm_conv1d.weight": (SSM_CONV, CONV_DIM),
        p + "ssm_dt.bias": (SSM_RANK,),
        p + "ssm_a": (SSM_RANK,),
        p + "ssm_beta_alpha.weight": (H, SSM_RANK * 2),  # fused
        p + "ssm_norm.weight": (SSM_STATE,),
        p + "ssm_out.weight": (VAL_DIM, H),
    }

def dense_ffn(il):
    p = f"blk.{il}."
    return {p + "ffn_gate.weight": (H, FF), p + "ffn_up.weight": (H, FF),
            p + "ffn_down.weight": (FF, H)}

def moe_ffn(il):
    p = f"blk.{il}."
    return {
        p + "ffn_gate_inp.weight": (H, N_EXP),
        p + "ffn_gate_up_exps.weight": (H, 2 * FF_EXP, N_EXP),
        p + "ffn_down_exps.weight": (FF_EXP, H, N_EXP),
        p + "ffn_gate_inp_shexp.weight": (H,),
        p + "ffn_gate_shexp.weight": (H, FF_SHEXP),
        p + "ffn_up_shexp.weight": (H, FF_SHEXP),
        p + "ffn_down_shexp.weight": (FF_SHEXP, H),
    }

def hc_module(il, which):
    p = f"blk.{il}.hc_{which}_"
    return {p + "norm.weight": (H, HC), p + "up.weight": (HC_LR, HC * H),
            p + "down_inject.weight": (HC * H, HC_LR + HC)}  # merged form

def indexer(il):
    p = f"blk.{il}.indexer."
    return {p + "q_proj.weight": (H, IDX_HEADS * IDX_DIM),
            p + "k_proj.weight": (H, IDX_DIM),
            p + "q_norm.weight": (IDX_DIM,), p + "k_norm.weight": (IDX_DIM,)}

def ple(il):
    p = f"blk.{il}."
    return {p + "ple_key.weight": (H, HC * H), p + "ple_value.weight": (H, H),
            p + "ple_norm_key.weight": (H, HC),
            p + "ple_norm_query.weight": (H, HC),
            p + "ple_norm_conv.weight": (H, HC),
            p + "ple_conv1d.weight": (PLE_CONV, 1, HC * H)}

COMMON_KEYS = {  # arch-prefixed in file: qwen35.* vs qwen4exp.*
    "context_length", "embedding_length", "block_count",
    "feed_forward_length", "attention.head_count",
    "attention.head_count_kv", "attention.key_length",
    "attention.value_length", "attention.layer_norm_rms_epsilon",
    "rope.freq_base", "rope.dimension_count", "rope.dimension_sections",
    "ssm.conv_kernel", "ssm.inner_size", "ssm.state_size",
    "ssm.time_step_rank", "ssm.group_count", "full_attention_interval",
    "attention.recurrent_layers", "nextn_predict_layers",
}

def qwen35(mtp=False):
    t = {"token_embd.weight": (H, VOCAB), "output_norm.weight": (H,)}
    for il, k in enumerate(kinds()):
        t[f"blk.{il}.attn_norm.weight"] = (H,)
        t[f"blk.{il}.post_attention_norm.weight"] = (H,)
        t.update(mixer(il, k)); t.update(dense_ffn(il))
    if mtp:
        il = N_LAYER; p = f"blk.{il}."
        t[p + "attn_norm.weight"] = (H,)
        t[p + "post_attention_norm.weight"] = (H,)
        t.update(mixer(il, "F")); t.update(dense_ffn(il))
        t[p + "nextn.eh_proj.weight"] = (2 * H, H)
        t[p + "nextn.enorm.weight"] = (H,)
        t[p + "nextn.hnorm.weight"] = (H,)
        # optional in qwen35, absent in qwen4exp:
        t[p + "nextn.embed_tokens.weight"] = (H, VOCAB)
        t[p + "nextn.shared_head_head.weight"] = (H, VOCAB)
        t[p + "nextn.shared_head_norm.weight"] = (H,)
    return t, set(COMMON_KEYS)

def qwen4exp(moe=False, with_ple=True, mtp=False):
    t = {"token_embd.weight": (H, VOCAB),
         "output_hc_norm.weight": (H, HC),
         "output_hc_down.weight": (HC * H, HC_LR),
         "output_hc_up.weight": (HC_LR, HC * H)}
    if with_ple:
        t["per_layer_token_embd.weight"] = (PLE_DIM, PLE_ROWS)
        t["per_layer_token_embd.scale"] = (1,)  # optional, FP8 table only
    for il, k in enumerate(kinds()):
        t.update(hc_module(il, "attn")); t.update(hc_module(il, "ffn"))
        t.update(mixer(il, k))
        if k == "F":
            t.update(indexer(il))
        if with_ple and il == PLE_LAYER:
            t.update(ple(il))
        t.update(moe_ffn(il) if moe else dense_ffn(il))
    if mtp:
        il = N_LAYER; p = f"blk.{il}."
        t.update(hc_module(il, "attn")); t.update(hc_module(il, "ffn"))
        t.update(mixer(il, "F")); t.update(indexer(il))
        t.update(moe_ffn(il) if moe else dense_ffn(il))
        t[p + "nextn.eh_proj.weight"] = (2 * H, H)
        t[p + "nextn.enorm.weight"] = (H,)
        t[p + "nextn.hnorm.weight"] = (HC * H,)  # widened vs qwen35
        t[p + "nextn.hc_head_norm.weight"] = (H, HC)
        t[p + "nextn.hc_head_down.weight"] = (HC * H, HC_LR)
        t[p + "nextn.hc_head_up.weight"] = (HC_LR, HC * H)
    keys = set(COMMON_KEYS) | {
        "hyper_connection.count", "hyper_connection.low_rank",
        "attention.indexer.head_count", "attention.indexer.key_length",
        "attention.indexer.top_k", "attention.compress_ratios",
    }
    if moe:
        keys |= {"expert_count", "expert_used_count",
                 "expert_feed_forward_length",
                 "expert_shared_feed_forward_length"}
    if with_ple:
        keys |= {"ple.layers", "ple.ngram_size", "ple.heads_per_ngram",
                 "ple.conv_kernel", "ple.eos_token_id",
                 "ple.image_token_id", "ple.layer_multipliers",
                 "ple.head_offsets", "ple.head_vocab_sizes",
                 "embedding_length_per_layer_input"}
    return t, keys

fails = []
def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  {detail}" if detail else ""))
    if not cond:
        fails.append(name)

# H1: arch identity (transcribed constants, llama-arch.cpp:46-52)
ARCHS = {"qwen35", "qwen35moe", "qwen4exp"}
check("H1 no qwen38 arch; Qwen3.8-Flash-Next -> qwen4exp",
      "qwen38" not in ARCHS and "qwen4exp" in ARCHS)
check("H1 layer kinds 8/interval4 = LLLFLLLF", kinds() == list("LLLFLLLF"))

a, ak = qwen35()
b, bk = qwen4exp()  # dense + PLE
shared = set(a) & set(b)
# H2: shared core = token_embd + every mixer + dense FFN, shapes equal
expect_shared = {"token_embd.weight"}
for il, k in enumerate(kinds()):
    expect_shared |= set(mixer(il, k)) | set(dense_ffn(il))
check("H2 shared tensor core exact", shared == expect_shared,
      f"shared={len(shared)}")
check("H2 shared shapes identical", all(a[n] == b[n] for n in shared))
check("H2 shared keys exact (modulo arch prefix)", ak <= bk and
      bk - ak == {"hyper_connection.count", "hyper_connection.low_rank",
                  "attention.indexer.head_count",
                  "attention.indexer.key_length", "attention.indexer.top_k",
                  "attention.compress_ratios", "ple.layers",
                  "ple.ngram_size", "ple.heads_per_ngram",
                  "ple.conv_kernel", "ple.eos_token_id",
                  "ple.image_token_id", "ple.layer_multipliers",
                  "ple.head_offsets", "ple.head_vocab_sizes",
                  "embedding_length_per_layer_input"})

# H3a: norms removed, HC added
removed = set(a) - set(b)
expect_removed = {"output_norm.weight"} | {
    f"blk.{il}.{n}.weight" for il in range(N_LAYER)
    for n in ("attn_norm", "post_attention_norm")}
check("H3a only norms removed vs qwen35", removed == expect_removed,
      f"removed={len(removed)}")
added = set(b) - set(a)
hc_names = {n for n in added if ".hc_" in n or n.startswith("output_hc_")}
check("H3a HC tensors: 2 modules/layer x3 + head x3",
      len(hc_names) == N_LAYER * 6 + 3, f"hc={len(hc_names)}")
# H3b: indexer only on full layers
idx = {n for n in added if ".indexer." in n}
check("H3b indexer only on full layers 3,7",
      idx == set(indexer(3)) | set(indexer(7)))
# H3c: PLE exactly one linear layer + global table
ple_names = {n for n in added if ".ple_" in n or n.startswith("per_layer_")}
check("H3c PLE on layer 1 (linear) + global table",
      ple_names == set(ple(PLE_LAYER)) |
      {"per_layer_token_embd.weight", "per_layer_token_embd.scale"})
check("H3c nothing else added", added == hc_names | idx | ple_names,
      f"added={len(added)}")

# PLE off: keys/tensors omitted entirely, not zeroed
b0, bk0 = qwen4exp(with_ple=False)
check("H3c PLE absent = no ple keys/tensors",
      not any("ple" in n for n in b0) and
      not any(k.startswith("ple.") for k in bk0))

# H5: same arch, MoE branch selected by expert_count metadata
bm, bmk = qwen4exp(moe=True)
check("H5 MoE swaps dense FFN for experts+shared, rest identical",
      set(bm) - set(b) == set().union(*[set(moe_ffn(i)) for i in range(N_LAYER)])
      and set(b) - set(bm) ==
      set().union(*[set(dense_ffn(i)) for i in range(N_LAYER)]))
check("H5 MoE keys are the only key delta",
      bmk - bk == {"expert_count", "expert_used_count",
                   "expert_feed_forward_length",
                   "expert_shared_feed_forward_length"})

# H6: MTP delta
am, _ = qwen35(mtp=True)
bm2, _ = qwen4exp(mtp=True)
mtp_a = {n for n in am if n.startswith(f"blk.{N_LAYER}.")}
mtp_b = {n for n in bm2 if n.startswith(f"blk.{N_LAYER}.")}
check("H6 MTP qwen35-only: norms + embed/shared_head",
      mtp_a - mtp_b == {f"blk.{N_LAYER}.attn_norm.weight",
                        f"blk.{N_LAYER}.post_attention_norm.weight",
                        f"blk.{N_LAYER}.nextn.embed_tokens.weight",
                        f"blk.{N_LAYER}.nextn.shared_head_head.weight",
                        f"blk.{N_LAYER}.nextn.shared_head_norm.weight"})
check("H6 MTP qwen4exp-only: HC modules + indexer + nextn.hc_head_*",
      mtp_b - mtp_a == set(hc_module(N_LAYER, "attn")) |
      set(hc_module(N_LAYER, "ffn")) | set(indexer(N_LAYER)) |
      {f"blk.{N_LAYER}.nextn.hc_head_{s}.weight"
       for s in ("norm", "down", "up")})
check("H6 hnorm widens H -> HC*H, eh_proj/enorm unchanged",
      am[f"blk.{N_LAYER}.nextn.hnorm.weight"] == (H,) and
      bm2[f"blk.{N_LAYER}.nextn.hnorm.weight"] == (HC * H,) and
      am[f"blk.{N_LAYER}.nextn.eh_proj.weight"] ==
      bm2[f"blk.{N_LAYER}.nextn.eh_proj.weight"])

print(f"\n{14 - len(fails)}/14 cases pass" if not fails else
      f"\nFAILURES: {fails}")
sys.exit(1 if fails else 0)
