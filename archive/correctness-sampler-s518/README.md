# s518 — Correctness sampler seeded expand (2026-12-28)

Disjoint slice: new dir only; no engine/sampler-oracle edits.
Existing seeded coverage is narrow: bench-sampler/s450 use
seed 42 only, pp64/128, k in {0,5,20,40,256,300}, temp
{0,0.7,1.0}, repeat-identical gen_sha. The Python oracle
(`sampler/`, s161/s162) is a *different* sampler (SplitMix64,
f64, ascending-id CDF, top-p, RNG skipped for 1 candidate) and
does not pin the shipped engine sampler
(`engine-v19-kvauto/engine.rt` `sample_token`/`rng_next`:
xorshift64*, `r = (next>>40)/2^24` f32, descending-logit CDF,
`(v-mx)/temp` f32, threshold-select for `0<k<=256`, full-sort
fallback otherwise, one RNG draw per temp>0 token).

This row expands seeded correctness two ways:
1. `engine_sampler.py` — line-faithful f32 replica of the
   shipped `sample_token`/`select_topk_masked`/
   `sort_cand_desc`/`rng_next`; `test_seeded.py` property-tests
   it over many seeds/temps/k/logit shapes vs brute-force
   references (stdlib only, no model).
2. `run_engine_sweep.py` — real engine (`engine-v19-kvauto`,
   fresh unproved build in this dir), pp64/gen32 [VM t1],
   expanded seed/temp/k grid, each config run twice, plus
   debug on/off and seed-equivalence probes. Exactness only;
   no perf claim (loadavg recorded, absolutes not quoted).

## Hypotheses

- H1 replica top-k exact: `select_topk_masked` equals
  brute-force `sorted(generatable, key=(-logit,id))[:k]` for
  all tested shapes (vocab 1..5000, ties, masked maxima,
  k in {1,2,5,20,256,257,>vocab}) — 0 mismatches. Why: s182
  claims threshold-select = collect+sort+truncate, ties by
  ascending id; never property-tested outside bench gen_sha.
- H2 path equivalence: for `0<k<=256`, temp>0 draws from the
  threshold path equal draws from the full-sort path truncated
  to same k, same seed stream, 0 mismatches over >=10k draws
  across seeds/temps/tie-heavy logits; and `want_top5`
  (debug) never changes the drawn id, incl. k<5 where
  `sel_k=5` widens selection. Why: both feed identical
  descending candidate lists into identical f32 CDF.
- H3 RNG consumption: greedy (temp<=0, incl. negative temp)
  consumes 0 draws (state unchanged); temp>0 consumes exactly
  1 draw/token even when m=1 (k=1 or single generatable) —
  unlike the s162 oracle. Seed 0 stream == seed
  11400714819323198485 (0x9e3779b97f4a7c15) stream exactly,
  because `rng_next` remaps state 0 to that constant before
  transforming. `r` in [0,1), multiples of 2^-24.
- H4 distribution: empirical frequencies over 200k seeded
  draws (fixed logits, temp 0.7/1.0/2.0, k=0 and k=3) match
  f64 softmax probabilities within 5 sigma (binomial) per
  candidate; masked ids drawn 0 times; k=1 always argmax
  (lowest-id tie). Why: inverse-CDF over descending list is
  order-invariant in exact arithmetic; f32 rounding is ~1e-7.
- H5 engine determinism expanded [VM t1]: pp64/gen32, seeds
  {0,1,42,12345,11400714819323198485}, (temp,k) in
  {(0.7,20),(1.0,40),(0.7,0),(0.7,300),(2.0,5),(0.1,20)}:
  repeat runs gen-id-identical for every config; seed 0 ==
  seed golden gen ids (H3 on real model); >=3 distinct gen
  sequences across seeds {0,1,42,12345} at (0.7,20) (seed
  actually matters); greedy gen ids identical across all
  seeds and equal across debug on/off; temp (0.7,20) seed 42
  debug on/off gen ids identical (H2 on real model).
- H6 engine edge acceptance [VM t1]: `--temp -1` behaves as
  greedy (same gen ids as temp 0, seed 42) and `--top-k
  1000000` (k>vocab-ish, full-sort fallback) completes with
  repeat-identical ids; `--temp nan` fails nonzero with the
  guard message (no silent sampling). Why: code paths
  `temp<=0`, `top_k>256` fallback, NaN guard at
  `sample_token` entry — none previously exercised end-to-end.

Gate: all replica tests pass; engine sweep asserts H5/H6.
A failed hypothesis is a finding, recorded below, not edited
above.

## Hypotheses checked

Replica: `python3 -m unittest discover -s
correctness-sampler-s518 -v` — **5 tests OK in 29.5s**
[VM, contended]. Engine: `run_engine_sweep.py`, raw
`engine-sweep.txt` + `sweep-cache.jsonl` (74 runs; first
attempt killed by VM restart at run 11, partial log kept as
`engine-sweep-partial-vmrestart.txt`, sweep made
cache-resumable and rerun; loadavg1 2.4–17.6, exactness
only, no perf numbers quoted). Fresh kvauto build 870496 B,
1 simplify note as gated.

| # | predicted | measured | verdict |
|---|---|---|---|
| H1 | top-k = brute force, 0 mismatches | 84 shape×k combos (vocab 1–5000, ties, masked max, k 1..100000) exact | **held** |
| H2 | threshold = full-sort draws; top5/debug invariant | 30240 draws, seeds {0,1,2,42,12345,2^63,2^64-1,golden} × temp {0.1..10} × k {1..256}, 0 mismatches; engine debug invariant at k=20 (`36049369a689`) and k=3 (`dcd4449f288f`) | **held** |
| H3 | greedy 0 draws; temp>0 exactly 1 even m=1; seed0=golden; r∈[0,1) 2^-24 grid | all exact in replica (1000-draw stream equality, 10000 r checks); engine seed0=golden gen ids all 6 configs | **held** |
| H4 | empirical = softmax within 5σ, masked never | 200k draws × {(0.7,0),(1.0,0),(2.0,0),(0.7,3)} all within 5σ, masked max 0 draws; k=1 always lowest-id argmax | **held** |
| H5 | engine repeat-identical grid; ≥3 distinct seqs; greedy seed/debug invariant | 6 configs × 5 seeds × 2 reps pp64/gen32 [VM t1] all repeat-identical; (0.7,20) 4 distinct seqs across seeds 0/1/42/12345 (`276dbb2ca115`/`c672f7a89a59`/`36049369a689`/`8738aa447f71`, seed42 matches bench-sampler known sha); greedy `3904bc03e89d` all seeds + debug | **held** |
| H6 | temp=-1 = greedy; k=1000000 repeat-identical; nan fails w/ guard msg | k=1000000 held (`36049369a689` ×2, = k20/k0/k300 sha: draws land in top-20). temp=-1 **rejected rc=1** `error: bad --temp "-1"` and nan rc=1 `bad --temp "nan"` — CLI validates `0<=temp<100` at parse, so negative-greedy and the sample_token NaN guard are unreachable via CLI | **failed (mechanism)** — behaviour safer than predicted; no silent sampling |

Characterized edges pinned in tests (not hypotheses):
greedy top5 floor -1e6 returns id 0 if all generatable
logits ≤ -1e6 (unreachable with real logits; temp path has
no floor); no-generatable temp path indexes cand_val[0]
(engine panic); oracle divergences: engine draws RNG even
for m=1, descending CDF, xorshift64* vs SplitMix64 — s162
oracle does not pin shipped sampler, this replica does
(algorithm/order/RNG; expf may differ ~1 ulp from replica).

What it changes: seeded sampler correctness now covers
seed/temp/k space beyond seed42, path equivalence and
debug invariance are proved-by-test, seed0=golden is a
documented alias (not a distinct seed). No engine change
needed; CLI temp validation already fences H6 edges.
