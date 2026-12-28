# s514 — Correctness: KL position outliers [VM t1, analysis of s430 raw logs]

Scope (disjoint from s515 ppl corpus / s516 greedy diff / s517
tokenizer golden / s518 sampler seeded): characterise the
per-position KL(ggml||ours) outliers from s430 (`../quality-kl/`,
32 positions, alice.txt pos 16..47, engine-v19-kvauto `--kv f32`
vs ggml b13368, exact full-vocab KL). Analysis only over the
committed s430 artifacts (`results.json` rows, `raw_top1000.txt`,
`ggml_ids.txt`) — no new engine/ggml runs, no engine change, no
downloads, no promotion. Question: are the outliers a few
pathological positions (gate on median/trimmed mean) or a broad
shift (mean is the honest gate), and what covaries with them —
entropy gap, tail mass, top-20 churn, top-1 flips, context type?

## Hypotheses

Written and committed before running `analyze.py` (CLAUDE rule
12). Known going in from s430 README only: mean 0.0498, median
0.0279, max 0.3183 (pos30), then pos32 0.194, pos18 0.145,
pos26 0.129; top-1 28/32; ours flatter by +0.117 nats entropy.

- H1 concentration [VM t1, s430 data]: top-4 positions carry
  >= 40% of total KL mass (sum over 32), and trimmed mean
  (drop top-4) <= 0.6x raw mean. Why: max/median = 11x, so
  the mean is outlier-driven; if true, a hard mean-KL gate
  would mostly gate 4 positions.
- H2 entropy-gap covariation: Spearman rho(KL, entropy_ours -
  entropy_ggml) >= 0.5. Why: ours is systematically flatter
  (+0.117 mean); positions where flattening is extreme should
  be exactly the high-KL ones if the mechanism is a scale/
  temperature-like numerics difference rather than token-
  specific errors.
- H3 not just top-1 flips: at most 2 of the top-4 KL positions
  have top1 disagreement, and Spearman rho(KL, top20_overlap)
  <= -0.3 but > -0.9 (churn covaries, does not explain).
  Why: pos18 already known top1-agree at KL 0.145 (s430
  rows); distribution-wide flattening moves KL without
  necessarily flipping argmax.
- H4 head-driven, not tail-driven: at the top-4 positions,
  >= 70% of KL(ggml||ours) is contributed by tokens in the
  union of both top-1000 sets (partial sum from
  raw_top1000.txt; remainder bounded by tail masses). Why:
  tail1000 masses are ~0.01-0.13, and p*log(p/q) over a
  diffuse tail rarely dominates unless q tail is near-zero
  where p is not.
- H5 no positional/context pattern: outliers are not confined
  to early positions (cold start) — at least 2 of top-4 are
  pos >= 26 — and Spearman rho(KL, pos) within [-0.4, 0.4].
  Why: KV/attention numerics differences should not grow
  systematically over 16..47 if they are per-layer rounding;
  a strong pos trend would point at KV accumulation instead.
- H6 target NLL not worse at outliers: mean (nll_ours -
  nll_ggml) over top-4 KL positions <= +0.3 nats (ours not
  much worse on the actual next token where KL is worst).
  Why: s430 mean NLL was lower ours overall; flattening
  hurts confident-correct positions but helps when ggml is
  confidently wrong, and alice targets at high-entropy
  positions are often not ggml's top-1.

## Results [VM t1] 2026-12-28 (analysis of s430 artifacts, analyze.py/analyze.log)

Distribution is heavy-tailed, not a broad shift: mean 0.0498,
median 0.0279, p75 0.0543, max 0.3183; 10/32 positions
KL <= 0.02, 5/32 <= 0.01. The same 4 positions are both
KL > 0.1 and KL > 3x median: pos30 0.318, pos32 0.194,
pos18 0.145, pos26 0.129. Top-4 = 49.3% of total KL mass
(top-1 20.0%, top-8 65.9%); drop-top4 trimmed mean 0.0289
(0.58x raw mean, ~= median).

Mechanism at 3 of 4 outliers is single-token top-probability
suppression, not rank churn: the largest KL contributor is
ggml's top token with ours assigning it 0.6-1.6 nats less
logprob, its contribution alone exceeding total KL (rest of
vocab nets negative): pos30 tok700 lp -1.42 vs -3.00,
contrib 0.384 (KL 0.318, ov20 19); pos18 tok311 -0.67 vs
-1.25, contrib 0.297 (KL 0.145, ov20 19, top1 agrees);
pos26 tok1030 -1.57 vs -2.49, contrib 0.190 (KL 0.129).
pos32 is the different animal: diffuse high-entropy
(H_ggml 6.22, tail1000 0.135, ov20 15, dH -0.30 — ours
*sharper*), top contributor only 0.029. Head-driven overall:
ggml-top1000 contribution lower bound / KL = 1.01, 0.75,
1.10, 1.02 for pos30/32/18/26 (tail nets <= 0 except pos32).

Covariation (Spearman, n=32): rho(KL, H_ggml) = +0.61,
rho(KL, tail1000_ggml) = +0.54, rho(KL, nll_ggml) = +0.49,
rho(KL, dEntropy) = +0.24, rho(KL, top20_overlap) = +0.24
(positive! worst positions keep ov20 18-19), rho(KL, pos)
= -0.18. Top-1 flips are 3 of the top-4 (all 4 flips in the
32: pos26/30/32 + pos33 KL 0.054); mean KL at flips 0.174
vs 0.032 at agrees (5.4x). Target NLL at top-4 is worse
ours by +0.36 mean (+0.71/+0.43/-0.60/+0.92) vs -0.08 over
all 32 — the s430 "NLL lower ours" is carried by the
non-outlier positions.

Gate implication: do NOT trim. The outliers are real
top-token suppression events that flip argmax and hurt
target NLL, not measurement noise; a trimmed/median-only
gate would hide exactly the failure mode. Report mean +
median + max + top4-share together; widen positions/texts
(s515 corpus) before a hard threshold, since 4 positions
carry half the mean at n=32. Cheapest isolation next:
single-position probes at pos30/18/26 (top-token lp gap
1.58/0.58/0.92 nats) under `--attn exact` / exact-activation
variants — one position, one number, no full KL rerun —
plus pos32 as the diffuse control.

## Hypotheses checked

| # | predicted | measured [VM t1] | verdict | what it changes |
|---|---|---|---|---|
| H1 | top4 >=40% of KL mass; trimmed <=0.6x mean | 49.3%; 0.0289 = 0.58x | held | mean is outlier-carried; report top4-share with any KL gate |
| H2 | rho(KL,dEntropy) >= 0.5 | +0.24 (rho vs H_ggml +0.61) | **failed** | not a uniform temperature/flattening knob; high-entropy positions diverge most, pos32 even sharpens — drop scale-only theory |
| H3 | <=2/4 flips; rho(KL,ov20) in (-0.9,-0.3] | 3/4 flips; rho +0.24 | **failed** | ov20 is blind to this failure (ov20 19 at KL 0.32); flips concentrate at outliers, mean KL 5.4x at flips |
| H4 | >=70% KL from top-1000 union at top4 | lb/KL 1.01/0.75/1.10/1.02 | held | head/top-token driven, tail nets ~0 except diffuse pos32; top-K harness would have seen it |
| H5 | >=2/4 pos>=26; rho(KL,pos) in [-0.4,0.4] | 3/4; rho -0.18 | held | no cold-start/KV-accumulation trend over 16..47 |
| H6 | top4 mean dnll <= +0.3 | +0.36 | **failed** | outliers hurt the actual target too; trimming them from a gate would hide real quality loss |
