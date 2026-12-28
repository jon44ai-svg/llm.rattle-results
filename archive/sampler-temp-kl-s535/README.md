# s535 — Sampler temperature quality KL [VM t1, analysis of s430 artifacts]

Scope (disjoint from s518 seeded-expand / s526 sampler bench /
s536 top-p / s537 repetition-penalty; no engine/crate/kanban edit,
no downloads, no promotion): the shipped sampler
(`engine-v19-kvauto/engine.rt` `sample_token`) draws from
`softmax((v-mx)/temp)` over the masked top-k candidates, f32
denom/cumulative walk, 24-bit uniform `r`. s430 measured the
T=1 distribution gap KL(ggml||ours) mean 0.0498 / median 0.0279 /
max 0.3183 (32 alice positions 16..47, exact full-vocab) and kept
top-1000 logprobs per side per position
(`../quality-kl/raw_top1000.txt`, `results.json`). s514 showed
that gap is outlier/top-token driven at T=1. Open quality
question this row answers: at operating temperatures (0.7
typical, grid 0.3..2.0) does temperature amplify or shrink the
engine-vs-ggml KL, what does the shipped top-20 truncation add,
and is the f32 sampler arithmetic itself a measurable KL term?

Method (planned): per position, logits up to a constant =
s430 logprobs. KL_T = KL(softmax(ggml_lp/T) || softmax(ours_lp/T))
over the union of both top-1000 sets, renormalised; a token
missing from one side is imputed at that side's 1000th logprob
(floor), with a floor-2 sensitivity bracket. Tail beyond top-1000:
for T<1 an upper bound on tail mass_T from the exact T=1 tail
mass (results.json) via exp(lp/T) <= exp(lp)*exp(floor*(1/T-1))
for lp<=floor<0; for T>1 only the loose count*floor bound exists,
so T>1 rows are labelled estimates. Top-20 sampler variant:
each side's own top-20 (mask applied: control/unused ranges from
`sampler/reference.py`, EOS 151643/151645 allowed), mass captured
at each T, support mismatch count, and the finite directions
KL(ours_top20_T || ggml_full_T) / KL(ggml_top20_T || ours_full_T)
(full = union+tail-bound normaliser). f32 arithmetic: simulate
shipped denom/cum in f32 (exp via f64 exp rounded to f32, ~1ulp
libm caveat) on ours top-20 at T in {0.5,0.7,1.0}; implied
distribution from f32 cum thresholds (+fallback last token), and
24-bit-r quantised effective distribution; KL vs exact f64
softmax over the same support.

## Hypotheses

Written and committed before running `analyze.py` (CLAUDE rule
12). Known going in: s430/s514 T=1 numbers above; ours flatter
by +0.117 nats entropy at T=1; top-4 positions = 49.3% of KL
mass at T=1.

- H1 temperature scaling [VM t1, s430 data]: mean KL_T is
  monotone decreasing over T in {0.3,0.5,0.7,1.0,1.5,2.0}, with
  mean KL_0.7 in [0.06, 0.13] (1.2-2.6x the T=1 mean 0.0498),
  mean KL_0.5 in [0.09, 0.25], mean KL_1.5 in [0.015, 0.035],
  mean KL_2.0 in [0.008, 0.025]. Why: small-delta approx
  KL_T ~ 0.5*Var_{p_T}(delta/T); the 1/T^2 factor amplifies
  below 1, partly offset by p_T concentrating on the head
  where delta may be smaller.
- H2 truncation of the measurement is not the story at T<=1:
  union-renormalised mean KL_1.0 within +/-15% of exact 0.0498,
  floor vs floor-2 imputation changes mean KL_0.7 by <10%, and
  the T=0.7 tail-mass upper bound is <0.02 mean. Why: s514
  head share ~1.0 at outliers; tail1000 masses ~0.01-0.13 at
  T=1 shrink under T<1 sharpening.
- H3 outliers persist under temperature: pos30 remains the max
  KL position at T=0.7 and top-4 share of KL_0.7 mass >= 40%.
  Why: s514 mechanism is single-top-token logprob suppression
  (0.6-1.6 nats), which temperature divides by T, amplifying
  exactly those positions.
- H4 top-20 truncation cost at operating point: ours top-20
  mass at T=0.7 mean >= 0.90, min >= 0.75 over 32 positions;
  KL(ours_top20_0.7 || ggml_full_0.7) mean in [0.08, 0.30]
  (approx -log captured mass + head KL_0.7). Why: entropy
  ~3.4 nats at T=1 sharpens at 0.7; truncation renormalisation
  is a real quality term comparable to the numerics KL itself.
- H5 support mismatch makes own-top20-vs-own-top20 KL
  ill-posed: ggml top-20 set != ours top-20 set at >= 16/32
  positions, so KL(ggml_top20 || ours_top20) is infinite
  (zero-probability tokens) at those positions and must not be
  quoted as a finite gate; only truncated-vs-full directions
  are finite. Why: s430 top20 overlap mean < 20 (flips at
  4/32, churn in ranks 10-20).
- H6 f32 sampler arithmetic is negligible: KL(f32-implied ||
  exact f64, same top-20 support, T in {0.5,0.7,1.0}) max over
  positions < 1e-9 nats, and 24-bit-r quantisation KL max
  < 1e-7 nats — >5 orders below KL_0.7. Why: expf/denom/cum
  relative errors ~1e-7, KL ~ 0.5*Var(rel err); cum-threshold
  rounding ~6e-8 absolute against p_j >= ~1e-4 in top-20.
  If H6 fails, the sampler arithmetic, not engine numerics,
  would be a quality term worth fixing.

## Results [VM t1] 2026-12-28 (analyze.py / run.txt, s430 artifacts only)

Mean KL_T (union-renorm; T<=1 tight per H2, T>1 estimate only —
tail bound useless there, floor-2 bracket 0.048/0.043 at
T=1.5/2.0 vs floor 0.035/0.024, so do not quote T>1 as exact):

| T | mean | median | max | top4 share |
|---|---|---|---|---|
| 0.3 | 0.2372 | 0.0090 | 3.1475 pos30 | 0.872 |
| 0.5 | 0.1217 | 0.0184 | 1.4436 pos30 | 0.771 |
| 0.7 | 0.0762 | 0.0214 | 0.7388 pos30 | 0.659 |
| 1.0 | 0.0491 (exact 0.0498) | 0.0275 | 0.3185 pos30 | 0.494 |
| 1.5 | 0.0353 est | 0.0210 | 0.1302 pos19 | 0.354 |
| 2.0 | 0.0235 est | 0.0152 | 0.0953 pos19 | 0.349 |

Temperature amplifies the mean but concentrates it: at the
operating T=0.7 mean KL is 1.53x the T=1 value, yet the median
position improves (0.0214 vs 0.0275) — low T makes most
positions agree harder (both sharpen onto the same top token)
while the s514 top-token-suppression outliers blow up
(pos30 0.32 -> 0.74 at 0.7 -> 3.15 at 0.3; top-4 share
49% -> 66% -> 87%). A mean-KL gate at sampler temperature is
therefore even more outlier-dominated than at T=1; report
mean+median+max+top4-share together (extends s514), and a
T=0.7 mean gate would mostly gate pos30-class events.

Top-20 truncation (mask applied; 0 masked tokens in any raw
top-20): ours mass captured mean/min = 0.9966/0.9347 at T=0.5,
0.9774/0.7592 at T=0.7, 0.8855/0.4638 at T=1.0.
KL(ours_top20 || ggml_full) mean = 0.124 / 0.100 / 0.175 at
T=0.5/0.7/1.0 (median 0.018/0.033/0.080): at operating 0.7
truncation adds only ~0.024 over full KL_0.7 (0.076 -> 0.100),
but at T=1.0 truncation dominates (0.049 -> 0.175) — top-20
without temperature is the quality-expensive configuration,
not top-20 at 0.7. Support mismatch is 32/32 positions:
own-top20-vs-own-top20 KL is infinite everywhere, never a
finite gate; truncated-vs-full is the only quotable direction.

f32 arithmetic: KL(f32-implied || exact) max = 2.6e-7 /
1.6e-8 / 2.3e-10 at T=0.5/0.7/1.0; 24-bit-r max = 2.6e-7 /
1.2e-7 / 3.6e-7. Larger than predicted (f32 cum rounding
~3e-8 absolute swamps deep top-20 probs ~1e-6..1e-8 at low T,
relative error O(1) on those tokens), still ~6 orders below
KL_0.7=0.076. Sampler arithmetic is not a quality term; no
f64 sampler change is justified by KL. (Entropy/top1p lines in
run.txt are union-renorm approximations, biased at T>=1 where
the tail is cut — not quoted here.)

## Hypotheses checked

| # | predicted | measured [VM t1] | verdict | what it changes |
|---|---|---|---|---|
| H1 | mean KL_T monotone; 0.7 in [0.06,0.13], 0.5 in [0.09,0.25], 1.5 in [0.015,0.035], 2.0 in [0.008,0.025] | monotone 0.237>0.122>0.076>0.049>0.035>0.024; 0.7=0.0762, 0.5=0.1217 in range; 1.5=0.0353 est just above range, 2.0=0.0235 est in range but floor-2 bracket 0.043 outside | held T<=1; T>1 inconclusive (estimate, wide bracket) | quote KL_T exact-ish only T<=1 from top-1000 artifacts; T>1 needs full-vocab dump |
| H2 | union KL_1 within 15% of 0.0498; floor-2 shift <10% at 0.7; tail bound mean <0.02 at 0.7 | 0.0491 (-1.4%); 0.0768 vs 0.0762 (+0.8%); tail bound mean 0.0011 (max 0.0222) | held | top-1000 artifacts suffice for sampler-temp KL at T<=1 |
| H3 | pos30 max at 0.7; top4 share >=40% | pos30 0.7388 max; share 0.659 | held | temperature concentrates KL into s514 outliers; mean-only gate at 0.7 misleading |
| H4 | top20 mass T0.7 mean>=0.90 min>=0.75; KL(ours20\|\|ggml_full) mean in [0.08,0.30] | 0.9774 / 0.7592; 0.1000 | held | shipped 0.7/top20 truncation cost ~+0.024 over full KL; T=1/top20 is the expensive config (0.175) |
| H5 | support mismatch >=16/32 | 32/32 | held, stronger | own-top20 KL infinite everywhere; only truncated-vs-full quotable |
| H6 | f32 KL max <1e-9; 24-bit <1e-7; >5 orders below KL_0.7 | f32 max 1.6e-8 @0.7 (2.6e-7 @0.5); 24-bit 1.2e-7 @0.7; ~6 orders below 0.076 | **failed** on magnitude, held on conclusion | deep top-20 probs are cum-rounding-dominated at low T, but absolute KL negligible; no f64 sampler change justified |

Changes: no engine change. Gate guidance: sampler-temperature
quality = KL_0.7 mean 0.076 / median 0.021 / max 0.739 /
top4 66% (full) and 0.100 mean truncated-vs-full at shipped
0.7/top20; never own-top20 KL; T>1 KL needs a full-vocab dump
row if ever gated. Nothing built, run on engine, or promoted.
