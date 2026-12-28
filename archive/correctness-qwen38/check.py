"""s111 gate: hand-computed + property cases for qwen38_ref. Synthetic only."""
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen38_ref as R

FAIL = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


def close(a, b, tol=1e-12):
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    return abs(a - b) <= tol


rng = random.Random(111)

# H1 HC mix: grouped norm + zero weights hand case
streams = [[3.0, 4.0], [1.0, 0.0]]
gamma = [[1.0, 1.0], [2.0, 2.0]]
xn = R.grouped_rms_norm(streams, gamma, 0.0)
check("H1 grouped norm per-stream",
      close(xn[0], [3 / math.sqrt(12.5), 4 / math.sqrt(12.5)]) and
      close(xn[1], [2 / math.sqrt(0.5), 0.0]), f"xn={xn}")
# flat norm over hc_dim would differ (gate can tell grouping apart)
flat_ms = (9 + 16 + 1) / 4
check("H1 grouped != flat norm", abs(xn[0][0] - 3 / math.sqrt(flat_ms)) > 0.1)

lr, hc, h = 3, 2, 2
zero_down = [[0.0] * 4 for _ in range(lr)]
zero_up = [[0.0] * lr for _ in range(4)]
zero_inj = [[0.0] * 4 for _ in range(hc)]
mixed, inject = R.hc_mix(streams, gamma, zero_down, zero_up, zero_inj, 0.0)
expect_mixed = [0.5 * (xn[0][i] + xn[1][i]) / 2 for i in range(h)]
check("H1 zero-weight mix = 0.5*mean(xn), inject 0",
      close(mixed, expect_mixed) and close(inject, [0.0, 0.0]),
      f"mixed={mixed}")

# H1 fused == separate, seeded random; and 1/hc placement matters
down = [[rng.uniform(-1, 1) for _ in range(4)] for _ in range(lr)]
up = [[rng.uniform(-1, 1) for _ in range(lr)] for _ in range(4)]
inj = [[rng.uniform(-1, 1) for _ in range(4)] for _ in range(hc)]
m1, i1 = R.hc_mix(streams, gamma, down, up, inj, 1e-6)
m2, i2 = R.hc_mix(streams, gamma, None, up, None, 1e-6,
                  fused_down_inject=down + inj)
check("H1 fused down_inject == separate (bitwise)",
      m1 == m2 and i1 == i2)
check("H1 inject scaled 1/hc",
      close(i1, [v / hc for v in R.matvec(inj, [v for s in R.grouped_rms_norm(streams, gamma, 1e-6) for v in s])]))

# H2 HC combine factors
res = [[1.0, 2.0], [3.0, 4.0]]
out = R.hc_combine(res, [10.0, -10.0], [0.0, 0.0])
check("H2 inject=0 factor exactly 1", out == [[11.0, -8.0], [13.0, -6.0]])
out = R.hc_combine(res, [10.0, -10.0], [40.0, -40.0])
check("H2 inject=+large factor->2, -large ->0, streams independent",
      close(out[0], [21.0, -18.0], 1e-9) and close(out[1], res[1], 1e-9),
      f"out={out}")

# H3 QSA pooling order: mean-then-norm vs norm-then-mean
raw = [[3.0, 0.0], [0.0, 4.0], [1.0, 1.0], [1.0, -1.0]]
pooled = R.qsa_pool(raw, 2, [1.0, 1.0], 0.0)
mean0 = [1.5, 2.0]
expect0 = R.rms_norm(mean0, [1.0, 1.0], 0.0)
norm_then_mean = [(R.rms_norm(raw[0], [1, 1], 0)[i] +
                   R.rms_norm(raw[1], [1, 1], 0)[i]) / 2 for i in range(2)]
check("H3 pooled = norm(mean(raw))", close(pooled[0], expect0))
check("H3 order distinguishable", not close(pooled[0], norm_then_mean, 1e-6),
      f"pooled={pooled[0]} alt={norm_then_mean}")

# H4 QSA score relu + selection causality/tail/short
q = [[1.0, 0.0], [-1.0, 0.0]]  # head2 dot negative -> relu 0
score = R.qsa_score(q, [2.0, 0.0])
check("H4 relu head score", close(score, 2.0 / math.sqrt(2)), f"{score}")
# 8 cells, kpool=2, top_k=2 -> 1 pool picked + tail; future pool huge but invisible
keys = [[1.0, 0.0], [1.0, 0.0],   # pool0
        [0.0, 1.0], [0.0, 1.0],   # pool1 (orthogonal, score 0)
        [9.0, 0.0], [9.0, 0.0],   # pool2 future at t=5? last=5 visible at t=5
        [9.0, 0.0], [9.0, 0.0]]   # pool3 future
cells, scores = R.qsa_select([[1.0, 0.0]], keys, t=4, kpool=2, top_k=2,
                             k_norm_gamma=[1.0, 1.0], eps=0.0)
check("H4 causal: invisible pools -inf, tail cell 4 kept, pool0 picked",
      scores[2] == -math.inf and scores[3] == -math.inf and
      cells == [0, 1, 4], f"cells={cells} scores={scores}")
cells, _ = R.qsa_select([[1.0, 0.0]], keys, t=1, kpool=2, top_k=8,
                        k_norm_gamma=[1.0, 1.0], eps=0.0)
check("H4 short selection: only existing pool, no padding leak",
      cells == [0, 1], f"cells={cells}")
cells, _ = R.qsa_select([[0.0, 1.0]], keys, t=3, kpool=2, top_k=2,
                        k_norm_gamma=[1.0, 1.0], eps=0.0)
check("H4 completed block is pool not tail (pool1 picked, pool0 dropped)",
      cells == [2, 3], f"cells={cells}")

# H5 PLE hash hand case: ngram=3, heads_per_ngram=2 -> 4 heads
# multipliers [10,100,1000], offsets [0,100,200,300], vocab [7,11,13,17]
rows = R.ple_rows([5, 6, 7], eos=99, multipliers=[10, 100, 1000],
                  offsets=[0, 100, 200, 300], vocab_sizes=[7, 11, 13, 17],
                  heads_per_ngram=2)
# token0 ctx=[5,99,99]: n2 mixed=50^9900=9950? 50^9900: 9900=0x26AC, 50=0x32 -> 0x269E=9886
m = (5 * 10) ^ (99 * 100)
exp0 = [m % 7, m % 11 + 100]
m3 = m ^ (99 * 1000)
exp0 += [m3 % 13 + 200, m3 % 17 + 300]
check("H5 missing predecessors read as EOS", rows[0] == exp0, f"{rows[0]} vs {exp0}")
# token2 ctx=[7,6,5]
m = (7 * 10) ^ (6 * 100)
exp2 = [m % 7, m % 11 + 100]
m3 = m ^ (5 * 1000)
exp2 += [m3 % 13 + 200, m3 % 17 + 300]
check("H5 full window hash + head order", rows[2] == exp2, f"{rows[2]} vs {exp2}")
# EOS reset: [5, 99, 7] token2 ctx=[7,99,99] (99 cuts, older 5 hidden)
rows_e = R.ple_rows([5, 99, 7], 99, [10, 100, 1000],
                    [0, 100, 200, 300], [7, 11, 13, 17], 2)
m = (7 * 10) ^ (99 * 100)
exp_e = [m % 7, m % 11 + 100, (m ^ 99000) % 13 + 200, (m ^ 99000) % 17 + 300]
check("H5 EOS in window resets older context", rows_e[2] == exp_e,
      f"{rows_e[2]} vs {exp_e}")
# current EOS keeps own context: [5,6,99] ctx=[99,6,5]
rows_c = R.ple_rows([5, 6, 99], 99, [10, 100, 1000],
                    [0, 100, 200, 300], [7, 11, 13, 17], 2)
m = (99 * 10) ^ (6 * 100)
exp_c = [m % 7, m % 11 + 100, (m ^ 5000) % 13 + 200, (m ^ 5000) % 17 + 300]
check("H5 current EOS does not cut own context", rows_c[2] == exp_c)

# H6 PLE gate + conv
g = R.ple_gate([[4.0, 0.0], [-4.0, 0.0], [0.0, 0.0]],
               [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])  # h=2, s=+-4/sqrt2
s = 4 / math.sqrt(2)
check("H6 signed-sqrt gate", close(g, [R.sigmoid(math.sqrt(s)),
                                       R.sigmoid(-math.sqrt(s)), 0.5]),
      f"g={g}")
xs = [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0]]
w = [[1.0], [0.0], [1.0]]  # K=3, dilation=3: out t = silu(x[t-6]+x[t])
conv = R.ple_conv(xs, w, dilation=3)
check("H6 dilated causal conv hand case",
      close([r[0] for r in conv],
            [R.silu(v) for v in [1, 2, 3, 4, 5, 6, 8]]),
      f"{[r[0] for r in conv]}")
chunked = R.ple_conv(xs[:4], w, 3) + R.ple_conv(xs[4:], w, 3, history=xs[:4])
check("H6 chunked conv == single-shot", chunked == conv)

# H7 MoE routing + shared gate
route = R.moe_route([math.log(4), math.log(2), math.log(1), math.log(1)], 2)
check("H7 top2 renormalised 2/3,1/3",
      [i for i, _ in route] == [0, 1] and
      close([w for _, w in route], [2 / 3, 1 / 3]), f"{route}")
route = R.moe_route([1.0, 1.0, 1.0], 2, weights_scale=2.5)
check("H7 tie -> lower index, weights sum to scale",
      [i for i, _ in route] == [0, 1] and
      close(sum(w for _, w in route), 2.5))
check("H7 shared gate sigmoid", close(R.shared_gate([1.0, -1.0], [2.0, 2.0]), 0.5))

# H8 logits diff
a = [3.0, 1.0, 0.0, -1.0, 2.0, 0.5]
d = R.logits_diff(a, a)
check("H8 identical logits", d["max_abs"] == 0 and close(d["cosine"], 1.0) and
      abs(d["kl"]) < 1e-15 and d["top1_agree"] and d["top5_overlap"] == 1.0)
d = R.logits_diff([v + 5.0 for v in a], a)
check("H8 constant shift: KL 0/top agree but max_abs=5 (max_abs must not gate)",
      abs(d["kl"]) < 1e-12 and d["top1_agree"] and d["max_abs"] == 5.0)
b = list(a); b[0], b[4] = a[4] + 0.01, a[0]  # tiny rmse, top1 flips 0->4? b[4]=3 > b[0]=2.01
d = R.logits_diff(b, a)
check("H8 top1 flip caught at small rmse",
      not d["top1_agree"] and d["rmse"] < 0.6, f"{d}")

# H9 QA scorer + agreement + bench gate (synthetic stubs)
qs = [{"id": "cap", "category": "geo", "expect_any": ["Paris"]},
      {"id": "au", "category": "sci", "expect_regex": [r"\bAu\b"]},
      {"id": "add", "category": "math", "expect_any": ["42"]}]
passed, total, per = R.qa_score(qs, {"cap": "paris.", "au": "au", "add": "42"})
check("H9 QA ci substring passes, cs regex 'au' fails",
      (passed, total) == (2, 3) and per["sci"] == [0, 1], f"{passed}/{total} {per}")
check("H9 gen agreement", R.gen_agreement([1, 2, 3, 4], [1, 9, 3]) == (2, 3))
try:
    R.bench_verdict({"label": "VM t1", "pp": 10, "tg": 5},
                    {"label": "Colab t4", "pp": 20, "tg": 10})
    check("H9 cross-machine bench refused", False)
except ValueError:
    check("H9 cross-machine bench refused", True)
v = R.bench_verdict({"label": "VM t1", "pp": 15, "tg": 5, "aa_spread": 0.01},
                    {"label": "VM t1", "pp": 20, "tg": 10, "aa_spread": 0.01})
check("H9 same-label ratios", v["verdict"] == "ok" and
      close([v["pp_ratio"], v["tg_ratio"]], [0.75, 0.5]))
v = R.bench_verdict({"label": "VM t1", "pp": 15, "tg": 5, "aa_spread": 0.05},
                    {"label": "VM t1", "pp": 20, "tg": 10})
check("H9 A/A spread >2% inconclusive", v["verdict"] == "inconclusive")

print(f"\n{ 'ALL PASS' if not FAIL else 'FAILURES: ' + str(FAIL) }")
sys.exit(1 if FAIL else 0)
