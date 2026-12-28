# perf-dispatch-clock-s577 — dispatch/quant clock removal candidate (s577, 2026-12-28)

Foreign-C micro spike + audit only; shipped
`engine-v19-kvauto`, `engine-v19-kvauto-decode2` and
`engine-v19-kvauto-threaded` untouched, nothing integrated,
no promotion (Jon's call). Disjoint dir on `quill/s577`.
No downloads, no VNNI, no Qwen 3.5/3.8/4. All numbers
[VM t1], CPU-time outer timing
(`CLOCK_THREAD_CPUTIME_ID`), `taskset -c 3`.

## What clock, and what s478 left open

s478 (`perf-dispatch-s478/`) audited a greedy decode step
(Qwen3-0.6B, H=1024 L=28 I=3072, fallback=0): matvec
dispatch itself is 0.24 us/step (priced null, preresolved
descriptors an anti-win), and the only dispatch-adjacent
item with size is quant-stats timing — 284 `Instant`
pairs/step (228 per-256-block pairs in
`rmsnorm_quant_fused`, 57 calls x 4 blocks; 56 per-call
pairs in `quantize_input`, wo+down x28), modelled in
isolation at 17.4 us/step = 0.056% of a ~31 ms decode
step, bundle-only. Its stated caveat: pairs in-engine are
interleaved with ~1 us `quantize_block` work, so 17.4
us/step is a model price, not an in-engine measurement.

This row prices the removal candidate forms with the
pairs interleaved in realistic quantize work (676
`quantize_block` executions/step: 228 rmsnorm + 448
quantize_input blocks), and checks what each form does
to the stats semantics (`QuantStats.ns` feeds the
`quant_ms`/share print at engine end; calls/blocks
counters are separate and kept in every arm):

- `cur`: shipped form, 284 pairs/step.
- `percall`: 113 pairs/step — `rmsnorm_quant_fused`
  timed once per call instead of per block. In-engine
  this needs the y-first restructure (compute all
  y[0..1024], then quantize 4 blocks under one pair) or
  the pair also covers y compute and `quant_ms` inflates;
  y is 4 KiB, L1-resident, values identical either way.
  Micro prices clock placement only.
- `sampled16`: pair on every 16th site, elapsed x16
  accumulated (~18 pairs/step); keeps an approximate
  `quant_ms`.
- `clock1`: 1 pair/step (stats.ns becomes step time,
  not quant time — attribution lost).
- `clock0` / `clock0AA`: no pairs, counters only
  (`quant_ms` prints 0 unless the print changes).
- Pool dispatch clocks (threaded candidate, secondary):
  `pool_run` par path does 5 clock reads (t0, dispatch
  elapsed, t_wait, wait elapsed, wall elapsed) + 5
  relaxed `fetch_add` stats per dispatch, serial path
  2 reads + 3 adds. At 57 dispatches/step (t2 decode,
  threaded README) that is 285 reads/step. Arms:
  `poolcur` (5 reads + 5 adds x57), `pooloff` (stats
  flag branch + calls/bytes adds only), `pooloffAA`.
  Empty-dispatch micro: reads+atomics price only,
  uncontended [VM t1]; in-engine t0/dispatch reads sit
  before/after the generation store, wait/wall reads
  after the wait (step-latency tail, not worker path).

Prefill `quantize_repack` already times once per chunk
call; removal here is decode-path only, prefill stats
unchanged. Exactness: identical quantize work in every
arm, outputs memcmp'd, calls/blocks counters compared;
only `stats.ns` may differ.

## Hypotheses (written before runs, rule 12)

- H1 exactness [VM t1]: all arms bit-identical outputs
  and identical calls/blocks counters; only stats.ns
  differs (clock0 ns=0). Why: clock placement does not
  touch quantize arithmetic.
- H2 interleaved price [VM t1, CPU-time]: cur-clock0 =
  10-25 us/step (s478 isolated model 17.4 us/step;
  interleaving with quantize work may hide some vDSO
  latency in the pipeline or add disturbance, either
  way same order) = 0.03-0.08% of a ~31 ms decode step.
- H3 candidate forms [VM t1, CPU-time]: percall saves
  55-65% of the H2 delta (171 of 284 pairs removed,
  residual 4-10 us/step); sampled16 and clock1 land
  within A/A deviation of clock0 (saves >=90%).
- H4 sampled stats accuracy [VM t1]: sampled16 scaled
  stats.ns/step within 0.7-1.4x cur stats.ns/step.
  Why: block times are fairly uniform and the 10
  sites/layer pattern vs stride 16 rotates sample
  positions across layers (gcd(10,16)=2).
- H5 pool clocks [VM t1, CPU-time]: poolcur-pooloff =
  2-8 us/step-equivalent (57 dispatches; ~285 reads +
  171 extra atomic adds, uncontended). Against the
  threaded candidate's measured ~12.6 us/call dispatch
  [VM t2] the clock share is <2% of dispatch — removal
  is not a threading fix, bundle-only there too.
- H6 noise floor [VM t1, CPU-time]: clock0AA/clock0
  and pooloffAA/pooloff paired medians 0.99-1.01;
  H2/H5 deltas must exceed A/A deviation in us/step
  to count. Sibling load ~6-7 (4 cores) at write time.

Gate: standalone integration needs cur-clock0 >= 1% of
decode (~310 us/step); H2 predicts it fails by >10x,
confirming s478's bundle-only verdict with the
interleaved price. Deliverable is the candidate-form
choice for whenever the area is touched: percall
(keeps quant attribution, needs y-first restructure),
sampled16 (approx attribution, no restructure), or
clock0 (counters only, print change). No engine edit,
no promotion claim from this row.

## Method refinement (after attempt 1, before rerun)

Attempt 1 (`run_attempt1.txt`, 2 of 3 runs before a
timeout under loadavg 7-15) was inconclusive for H2/H3/
H6: scalar `lrintf` quantize made a step ~700 us CPU,
arms ran in 30-step blocks, and A/A paired delta
(14-29 us/step) swamped the expected ~17 us/step clock
delta. Pool arms were already clean (9.3-9.5 us/step,
A/A ~0). Refinement, hypotheses unchanged: vectorizable
round-half-away quantize (same code all arms, exactness
still memcmp'd) and fine-grained interleaving — 120
cycles x 3 steps/arm/cycle, rotated start, paired
per-cycle deltas vs clock0. Attempt 1 also exposed that
stats.ns (wall elapsed per pair) under sibling load is
preemption-dominated (stats 11.7-20.3 ms/step vs 0.70 ms
CPU work/step); sampled16 ratio there was 0.03-0.04.
Rerun reports stats ratios from totals; load at rerun
is recorded in `run.txt`.

## Hypotheses checked (2026-12-28, `run.txt`, 3 runs)

Loadavg 5.9-15.8 (4 cores, wave38 siblings) throughout.
Per-cycle ranges are huge (shared L3/BW + frequency;
CPU-time excludes descheduling only), but paired medians
are stable across runs. Quoted: median of the 3 per-run
paired medians, range across runs. Quantize work/step
(clock0) ~271-276 us CPU in this micro.

| # | predicted | measured [VM t1, CPU-time] | verdict |
|---|---|---|---|
| H1 | bit-identical outputs + counters, only stats.ns differs | 18/18 EXACT PASS (6 arms x3, calls=113 blocks=676, pairs 284/113/18/1/0/0), +12/12 attempt 1 | held |
| H2 | cur-clock0 10-25 us/step, 0.03-0.08% decode | 15.0 us/step (runs 13.0-15.8) = 0.048% of 31 ms step; s478 isolated model was 17.4 | held |
| H3 | percall saves 55-65%, residual 4-10 us; sampled16/clock1 within A/A of clock0 | percall residual 4.3 us (3.3-4.9), saves 62-79% per run; sampled16 residual 1.0 us (0.4-2.0), clock1 2.5 us (-0.6-3.0), A/A 2.2 us (1.0-3.7) | percall failed high (saves more than predicted); sampled/clock1 held approx |
| H4 | sampled16 scaled stats within 0.7-1.4x cur | total ratios 0.37 / 7.58 / 0.21; percall ratios 1.54 / 0.68 / 0.91; stats_us/step 0.56-1.43 ms cur vs 0.27 ms CPU work | failed — wall-elapsed stats under load are preemption-dominated in every form; sampled x16 amplifies a caught preemption (run2 sampled stats 10.8 ms/step) |
| H5 | poolcur-pooloff 2-8 us/step-equiv, <2% of t2 dispatch | 9.3 us/step-equiv (9.2-9.4) = ~163 ns/dispatch (5 reads + 5 atomic adds, uncontended); 1.3% of 12.6 us/call [VM t2] | failed high on us, held on share |
| H6 | A/A paired median ratio 0.99-1.01 | clock0AA/clock0 1.008 median-of-medians (1.004-1.013, 1 run above band); pooloffAA/pooloff ~1.000-1.004, delta ~0.00 us | held on medians; H2/H5 deltas >> A/A deviation |

## Verdict

Interleaved price confirms s478: the 284 quant-stats
`Instant` pairs/step cost **~15.0 us/step = 0.048% of
decode** [VM t1] — removal is bundle-only, ~20x below
the 1% standalone gate, no integration claim. Candidate
form if the area is touched: **percall** (113 pairs,
residual ~4.3 us/step, saves ~71% of the clock cost,
keeps quant attribution form; needs the y-first
restructure in `rmsnorm_quant_fused` so the pair does
not cover y compute). **sampled16 rejected**: saves
only ~3 us/step more than percall and its scaled
stats are variance-amplified garbage under load
(0.21-7.58x cur). clock0 saves the full 15 us/step but
zeroes `quant_ms` (print change) — acceptable only if
nobody reads that line. Note H4's wider finding:
`quant_ms` attribution under sibling load is
preemption-dominated in the shipped form too
(stats 2-5x actual quant CPU time), so that print is a
quiet-machine number only. Pool dispatch clocks+stats
cost 9.3 us/step-equivalent uncontended [VM t1]
(~163 ns/dispatch, 1.3% of measured t2 dispatch):
a stats-off flag is bundle-only with threaded work,
not a threading fix. No engine edit, no promotion.
