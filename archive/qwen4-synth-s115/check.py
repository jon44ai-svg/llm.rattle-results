"""s115 correctness gate: synthetic qwen4exp trunk vs independent oracles.

Run: python3 -I qwen4-synth-s115/check.py   (from repo root)
"""
import copy
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Model, default_config, is_recurrent, sigmoid, silu, rmsnorm, rope

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        FAILS.append(name)


def maxdiff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


PROMPT = [(i * 37 + 11) % 128 for i in range(37)]

m = Model()
c = m.c

# H1 chunked == single-shot bitwise, snapshot/restore between chunks
logits_all, st_all = m.run(PROMPT)
st = m.new_state()
logits_chunk = []
for chunk in (PROMPT[:1], PROMPT[1:8], PROMPT[8:]):
    lg, st = m.run(chunk, st)
    logits_chunk.extend(lg)
    st = m.snapshot(st)  # restore-from-copy must be lossless
d = max(maxdiff(a, b) for a, b in zip(logits_all, logits_chunk))
check("H1 chunked==single-shot logits bitwise", d == 0.0, f"maxdiff={d}")
check("H1 final state identical", st == st_all)
check("H1 logits finite", all(math.isfinite(v) for lg in logits_all for v in lg))

# H2 causality
alt = PROMPT[:20] + [(t + 1) % 128 for t in PROMPT[20:]]
logits_alt, _ = m.run(alt)
d_past = max(maxdiff(a, b) for a, b in zip(logits_all[:20], logits_alt[:20]))
check("H2 future change leaves past logits bitwise", d_past == 0.0,
      f"maxdiff={d_past}")
d_at = maxdiff(logits_all[20], logits_alt[20])
check("H2 token change moves its own logits", d_at > 1e-6, f"maxdiff={d_at:.3g}")

# H3 QSA sparse == dense when top_k covers; sparse drops cells otherwise
m_dense = Model({"qsa": False})
logits_dense, _ = m_dense.run(PROMPT)
m_cover = Model({"indexer_top_k": 64})
logits_cover, _ = m_cover.run(PROMPT)
d = max(maxdiff(a, b) for a, b in zip(logits_dense, logits_cover))
check("H3 QSA covering == dense bitwise", d == 0.0, f"maxdiff={d}")
d = max(maxdiff(a, b) for a, b in zip(logits_dense, logits_all))
check("H3 QSA top_k=8 differs from dense", d > 1e-9, f"maxdiff={d:.3g}")
# rerun: H2's alt prompt overwrote last_selection/last_full_input
logits_all, st_all = m.run(PROMPT)
sel = m.last_selection
check("H3 kept cells <= top_k + tail", len(sel) <= 8 + 1, f"kept={sel}")
# independent indexer selection recomputation at final position
il_full = [i for i in range(c["n_layer"]) if not is_recurrent(c, i)][0]
L = m.layers[il_full]
st37 = st_all["layers"][il_full]
ratio = c["compress_ratio"]
x_last, pos_last = m.last_full_input
idim = c["indexer_dim"]
q_raw = [sum(L["idx_q"][r][j] * x_last[j] for j in range(c["hidden"]))
         for r in range(c["indexer_heads"] * idim)]
q_heads = [rope(rmsnorm(q_raw[h * idim:(h + 1) * idim], L["idx_q_norm"]),
                pos_last, c) for h in range(c["indexer_heads"])]
scores_ref = []
for b in range(len(PROMPT) // ratio):
    mean = [sum(st37["idx_raw"][b * ratio + mm][i] for mm in range(ratio)) / ratio
            for i in range(idim)]
    pooled = rope(rmsnorm(mean, L["idx_k_norm"]), b * ratio, c)
    scores_ref.append(
        sum(max(sum(qh[i] * pooled[i] for i in range(idim)), 0.0)
            for qh in q_heads) / math.sqrt(idim))
top_ref = sorted(range(len(scores_ref)),
                 key=lambda b: (-scores_ref[b], b))[:c["indexer_top_k"] // ratio]
cells_ref = sorted([b * ratio + mm for b in top_ref for mm in range(ratio)]
                   + list(range((len(PROMPT) // ratio) * ratio, len(PROMPT))))
check("H3 indexer selection oracle", cells_ref == sel,
      f"ref={cells_ref} model={sel} scores={[round(s, 4) for s in scores_ref]}")
n_blocks = len(PROMPT) // ratio
tail = list(range(n_blocks * ratio, len(PROMPT)))
kept_blocks = sorted({t // ratio for t in sel if t < n_blocks * ratio})
check("H3 selection = whole blocks + tail",
      all(t in sel for t in tail)
      and all(b * ratio + mm in sel for b in kept_blocks for mm in range(ratio))
      and len(kept_blocks) == c["indexer_top_k"] // ratio,
      f"blocks={kept_blocks} tail={tail}")

# H4 component oracles, recomputed from spec formulas
res = [[math.sin(s * 3 + i * 0.7) for i in range(c["hidden"])]
       for s in range(c["hc"])]
w = m.layers[0]["hc_attn"]
mixed, inject = m.hc_mix(res, w)
xn = [rmsnorm(res[s], w["norm"][s]) for s in range(c["hc"])]
flat = [v for s in range(c["hc"]) for v in xn[s]]
lo = [silu(sum(w["down"][r][j] * flat[j] for j in range(len(flat))) / c["hc"])
      for r in range(c["hc_low_rank"])]
gate = [sum(w["up"][r][j] * lo[j] for j in range(len(lo)))
        for r in range(c["hc"] * c["hidden"])]
mixed_ref = [sum(sigmoid(gate[s * c["hidden"] + i]) * xn[s][i]
                 for s in range(c["hc"])) / c["hc"]
             for i in range(c["hidden"])]
inject_ref = [sum(w["inject"][r][j] * flat[j] for j in range(len(flat))) / c["hc"]
              for r in range(c["hc"])]
check("H4 HC mix oracle", maxdiff(mixed, mixed_ref) < 1e-12
      and maxdiff(inject, inject_ref) < 1e-12,
      f"d={maxdiff(mixed, mixed_ref):.3g}/{maxdiff(inject, inject_ref):.3g}")
cur = [0.01 * i for i in range(c["hidden"])]
comb = Model.hc_combine(res, cur, [0.0] * c["hc"])
check("H4 zero-inject combine = plain residual",
      all(comb[s][i] == res[s][i] + cur[i]
          for s in range(c["hc"]) for i in range(c["hidden"])))

# MoE oracle: route + renormalise + shared sigmoid, from spec
x = [math.cos(i * 1.3) * 0.5 for i in range(c["hidden"])]
L0 = m.layers[0]
y = m.moe_layer(x, L0)
rl = [sum(L0["router"][e][j] * x[j] for j in range(c["hidden"]))
      for e in range(c["n_expert"])]
sel_e = sorted(range(c["n_expert"]), key=lambda e: (-rl[e], e))[:c["n_expert_used"]]
mx = max(rl[e] for e in sel_e)
ws = {e: math.exp(rl[e] - mx) for e in sel_e}
tot = sum(ws.values())
y_ref = [0.0] * c["hidden"]
for e in sel_e:
    yy = Model.expert_ffn(L0["experts"][e], x)
    for i in range(c["hidden"]):
        y_ref[i] += (ws[e] / tot) * yy[i]
sg = sigmoid(sum(L0["shexp_gate"][0][j] * x[j] for j in range(c["hidden"])))
sh = Model.expert_ffn(L0["shexp"], x)
y_ref = [y_ref[i] + sg * sh[i] for i in range(c["hidden"])]
check("H4 MoE+shared oracle", maxdiff(y, y_ref) < 1e-12,
      f"d={maxdiff(y, y_ref):.3g} sel={sel_e}")

# PLE hash oracle + EOS reset
rows = m.ple_rows(42, [7, 9])
ctx = [42, 9, 7]
rows_ref = []
for gram in (2, 3):
    mixed_h = (ctx[0] * m.ple_multipliers[0]) & (2**64 - 1)
    for j in range(1, gram):
        mixed_h ^= (ctx[j] * m.ple_multipliers[j]) & (2**64 - 1)
    for g in range(c["ple_heads_per"]):
        h = (gram - 2) * c["ple_heads_per"] + g
        rows_ref.append(mixed_h % m.ple_vocab_sizes[h] + m.ple_offsets[h])
check("H4 PLE hash oracle", rows == rows_ref, f"rows={rows}")
check("H4 PLE EOS reset == truncated",
      m.ple_rows(42, [5, c["ple_eos"]]) == m.ple_rows(42, []))
check("H4 PLE missing predecessor == EOS",
      m.ple_rows(42, [9]) == m.ple_rows(42, [c["ple_eos"], 9]))

# rope tail bitwise + pos0 identity (partial IMROPE contract)
v = [math.sin(i) for i in range(c["head_dim"])]
rv = rope(v, 5, c)
check("H4 rope tail bitwise, pos0 identity",
      rv[c["rope_dim"]:] == v[c["rope_dim"]:] and rope(v, 0, c) == v)

# H7 state-size formula vs allocated count
def formula_floats(state):
    n = 0
    for il in range(c["n_layer"]):
        if is_recurrent(c, il):
            conv_dim = 2 * c["ssm_nk"] * c["ssm_d"] + c["ssm_nv"] * c["ssm_d"]
            n += (c["conv_k"] - 1) * conv_dim + c["ssm_nv"] * c["ssm_d"] ** 2
        else:
            t = state["pos"]
            n += t * (2 * c["n_head_kv"] * c["head_dim"] + c["indexer_dim"])
    n += (c["ple_conv_k"] - 1) * c["ple_ngram"] * c["hc"] * c["hidden"]
    return n

check("H7 state floats formula == allocated",
      formula_floats(st_all) == m.state_floats(st_all),
      f"{formula_floats(st_all)} vs {m.state_floats(st_all)}")

# H8 guards
def rejects(name, cfg):
    try:
        Model(cfg)
        check(name, False, "silent accept")
    except ValueError as e:
        check(name, True, str(e))

rejects("H8 hc<=1", {"hc": 1})
rejects("H8 expert_used>count", {"n_expert_used": 9})
rejects("H8 expert_used=0", {"n_expert_used": 0})
rejects("H8 n_head%n_head_kv", {"n_head": 5})
rejects("H8 rope sections sum", {"rope_sections": (2, 2, 2, 0)})
rejects("H8 top_k%ratio", {"indexer_top_k": 7})
rejects("H8 PLE on full layer", {"ple_layer": 3})
try:
    m.step(c["vocab"], m.new_state())
    check("H8 token>=vocab", False, "silent accept")
except ValueError as e:
    check("H8 token>=vocab", True, str(e))

print("ALL PASS" if not FAILS else f"FAILURES: {FAILS}")
sys.exit(1 if FAILS else 0)
