# s536 Sampler top-p probe exact

2026-12-28 [VM python + static]. Disjoint dir; no engine/sampler/
kanban edits, no downloads, no promotion, no VNNI. Question: what
would exact top-p (nucleus) sampling mean for shipped
`engine-v19-kvauto`, which today has greedy/temp/top-k only
(`sample_token`, engine.rt:6841; no `--top-p` flag), vs the f64
reference pipeline in `sampler/reference.py` (`top_p_filter`:184,
order mask -> temp -> top_k -> softmax -> top_p -> draw)?

## Hypotheses

Written before running `probe.py` (CLAUDE rule 12). Predictions
from source reading only; probe uses an independent oracle
(exact `Fraction` cumulative over f64 probs, brute-force shortest
prefix) plus an f32 simulation of the engine's arithmetic shape
(desc-sorted cand prefix, `exp((v-mx)/temp)` f32, sequential f32
denom/cum, 24-bit r) — no engine build/run.

- H1 (gap is feature, not bug): shipped engine has zero top-p:
  grep `top_p|top-p` in `engine-v19-kvauto/engine.rt` = 0, CLI
  parses only `--temp/--top-k/--seed`; reference `sampler/` has
  full top-p + tests. So exactness work is defining the engine
  contract before adding it, not fixing a divergence.
- H2 (reference exactness): `top_p_filter` equals the independent
  oracle on all probe vectors: shortest prefix with cum >= p
  (crossing token included, >= boundary exact, >=1 kept), ties
  lower id first, p=None/1.0 disabled, p outside (0,1]/NaN/inf
  rejected, empty ranked rejected. Includes adversarial cases:
  uniform dyadic (n=2,4; p exactly at cum), uniform non-dyadic
  (n=3, p=1/3-ish), skewed, ties at crossing, -inf tail,
  single candidate, p=1e-9. Predict 0 mismatches over >=2000
  randomized vectors x p grid.
- H3 (order matters, renormalisation): top_k before top_p
  (reference order) renormalises softmax over top-k survivors,
  so nucleus can be strictly smaller than top-p over full vocab
  at same p; constructed example will show different kept sets,
  and randomized scan finds such cases at k=2..8, p=0.9 in
  >1% of skewed vectors. An engine `--top-p` must therefore
  document/choose order; matching reference = filter after
  top-k truncation, denom over survivors only.
- H4 (f32 boundary divergence): an engine-shaped f32 nucleus
  (truncate desc-sorted cand at first f32 cum >= p) agrees with
  f64 reference except when |cum_f64 - p| is within ~1e-6 of the
  boundary; dyadic-uniform boundaries stay exact in f32 (no
  flip), non-dyadic (n=3 uniform, p = f64(1/3)) may flip by one
  token. Predict: randomized p-grid disagreement rate <0.1%,
  every disagreement has |cum-p| < 1e-5, and p=1.0/disabled is
  always identity (gen_sha-safe default by construction).
- H5 (monotone support + RNG): engine-style prefix truncation
  gives nested kept sets as p decreases (support monotone),
  exactly 1 RNG draw/step regardless of nucleus size (unlike
  reference, which draws 0 when 1 survives) — so seeded streams
  stay aligned across p values in engine shape, but would NOT
  match reference seeded ids when nucleus size hits 1. Predict
  both properties hold in simulation; seeded-id identity vs
  reference is therefore not a valid gate for an engine top-p,
  only kept-set exactness + p=1 identity are.
- H6 (cost shape): with top_k <= 256 already selected, top-p is
  an O(m<=256) scan reusing exp/denom the draw already computes
  (predict <1% of decode step; analytic, python microbench
  labelled [VM python] only for relative shape). Without top_k,
  exact top-p needs the collect-all + full sort path over
  ~151936 vocab (the existing non-topk branch) — predict that
  sort dominates sampler cost by >100x vs m=256 scan in python
  shape, so v1 engine top-p should require/encourage top_k<=256
  or a threshold-select nucleus, not silently take full sort.
  Nucleus size on Zipf-like synthetic logits at p=0.9/0.95:
  predict median <= 40, so m=256 cap rarely binds at temp<=1.

## Method (after hypotheses)
`probe.py`: static greps; oracle vs `sampler.reference.top_p_filter`
imported read-only; f32 sim via struct rounding; order/renorm
scan; monotonicity/RNG-consumption sim; python timing shape.
Deterministic seeds; results in `results.txt`.

## Hypotheses checked

`probe.py` -> `results.txt` [VM python, seed 536, deterministic
except H6 timings].

| # | predicted | measured | verdict |
|---|---|---|---|
| H1 | engine zero top-p | grep 0 hits; `--temp/--top-k/--seed` only; reference has `top_p_filter` | held |
| H2 | reference = exact oracle, 0 mismatches | 8/10130 mismatches, ALL at exact boundary: exact cum == p (gap 0.0 in 4, 5.6e-18 in 4), kept size off by exactly 1 (both directions); invalid p 6/6 + empty rejected; dyadic boundaries exact | **failed as stated** — reference is spec-conformant ("sequential cumulative" f64, sampler/README) but not exact-rational: f64 cum rounding flips the crossing token when cum lands exactly on p. Only tie-heavy {0,1,2}-logit vectors hit it; 0 mismatches off-boundary |
| H3 | renorm after top-k shrinks nucleus, >1% | constructed p=0.6: full [0,1] vs after-topk2 [0]; randomized diff 3339/4000 = 83.5% at k=2..8, p=0.9 | held, much stronger |
| H4 | f32 disagrees <0.1%, only near boundary | 1/12000 = 0.008%, boundary gap 6.2e-08; dyadic + n=3 p=1/3 exact in f32; p=1.0 identity | held |
| H5 | monotone support; RNG mismatch vs reference | nested over p grid (500 vectors); reference nucleus-1 consumes 0 RNG, engine draw unconditional 1/step | held |
| H6 | sort >100x scan; Zipf median nucleus <=40 | [VM python shape] 123x (44ms vs 0.36ms); Zipf p=0.95 median 83 @temp0.7, 184 @temp1.0, max 191 <256 | cost held; size **failed** — nucleus is wide at temp~1, m=256 cap is load-bearing, not rarely-binding |

## Contract for an engine `--top-p` (next row, Jon's call)
- Shape: truncate desc-sorted cand prefix in `sample_token`
  after top-k selection (reference order, H3: order changes
  kept set in 83.5% of small-k cases — must be documented,
  denom over top-k survivors), first f32 cum >= p, >=1 kept,
  p=1.0/absent = identity (gen_sha-safe default, H4).
- Exactness gate: kept-set vs f64 reference with boundary
  exemption |cum-p| < 1e-5 (H4 measured max gap 6.2e-08;
  H2 shows even f64 reference flips at exact-boundary cum==p,
  so bit-exact kept-set at boundaries is not a sane gate).
  Seeded-id identity vs reference is NOT a gate (H5 RNG
  consumption differs at nucleus=1; draw order desc vs asc).
- Require top_k in 1..256 when top_p < 1 in v1, or price the
  full-sort branch explicitly (H6: ~123x sampler cost shape;
  existing non-topk branch already pays it for temp w/o top-k).
  Note temp=1 nucleus median ~184/256 on Zipf shape: top-p
  0.95 + top-k 256 truncates little; combined defaults need
  real-logits nucleus sizes before choosing defaults.
- Invalid p (<=0, >1, NaN) must fail like temp-NaN guard;
  greedy temp<=0 ignores top-p (reference parity).
Nothing built/run in engine, promoted, or weakened; disjoint.
