# bench-s460-q6k-tile — s460 Prefill Q6_K tile n sweep exact paired

Scope: shipped `engine-v19-kvauto` orig-layout prefill path
(`--prefill orig-drop --chunk 64`, the bench-decode2/fair6 path),
Q6_K row-tile R in {1,2,4,8,16}. R=8 is shipped
`matmat_n8_q6`; R=1 forces existing `matmat_tlane_q6`;
R=2/4/16 are generated clones of the n8 kernel with R named
accumulators (`gen.py`, anchor-asserted, same per-row integer
sums, acc_a/acc_b 8+8 split, j-order, vector f32 epilogue
association). R=8 variant is an unmodified rebuild control.
Repack-path `matmat_rep_q6_n8` untouched (not exercised by
orig-drop first prefill). No kanban/STATUS/shipped edits;
promotion is Jon's call.

Method [VM t1]: Qwen3-0.6B-Q4_K_M, ids_pp128 (128 ids),
gen128, taskset -c 3, 5 rounds, variant order rotated each
round (each variant once per position), paired pp/tg ratio
vs R=8 within the same round, median of paired ratios.
Paris gen32 verify per variant before rounds.

## Hypotheses
Written before any s460 build/run:
- H1 exact [VM t1]: every variant gen_sha `6f9867799d6f`,
  Paris true. Why: only row grouping changes; per-row
  integer arithmetic and f32 epilogue order identical to
  tlane/n8 by construction.
- H2 R=1 [VM t1]: paired pp vs R=8 in 0.86-0.94. Why:
  perf-next measured n8 kernel 1.70-1.87x tlane on
  ffn_down, but Q6_K matmat is only ffn_down
  (1024x3072/layer, ~20% of prefill matmat elems), so
  whole-prefill effect dilutes to roughly -6..-14%.
- H3 R=2 / R=4 [VM t1]: paired pp 0.95-0.99 / 0.98-1.01
  vs R=8. Why: act load+cast sharing is the win and it
  saturates; R=4 already shares across 4 rows with half
  the accumulator pressure, may match R=8 within noise.
- H4 R=16 [VM t1]: paired pp 0.94-1.01, expected <=1.00.
  Why: 16 named i32x32 t_acc + 32 i16 acc_a/acc_b in the
  j loop and 8 KiB wc spill registers/cache; extra act
  sharing past 8 rows is small. >1.02 would be a real
  candidate; a simplify/SSA note on the new fn predicts
  the low end (perf-next cliff class).
- H5 decode [VM t1]: paired tg 0.98-1.02 for all variants
  (prefill-only dispatch change; decode kernels untouched).
  Absolutes R=8 pp 55-72 / tg 26-34 tok/s depending on
  overnight load (fair6 65.75/30.55, decode2 bench
  67.80/31.90); paired ratios are the verdict, absolutes
  steal-affected.
- H6 builds: exactly the one known simplify note
  (`attn_head_prefill_simd_f16`) per variant, except R=16
  may add one for `matmat_n16_q6`.
- Gate: a non-8 R is a candidate only if exact (H1) and
  paired pp median >1.02 vs R=8; otherwise keep shipped
  R=8 and record the curve as a dead-end confirmation.

## Contention note + rerun plan (before rerun)
First sweep (run.py/run.log, 5 rounds gen128): exactness
held (all gen_sha 6f9867799d6f, Paris all true) but perf
inconclusive [VM t1 contended]: load1 6.75->2.31 falling
monotonically across rounds, pp absolutes 15.8-34.0 vs
quiet ~67, paired pp spread 0.81-1.21 — position-in-round
and steal dominate the tile effect. Hypotheses above are
unchanged. Rerun (run2.py): wait for load1<1.8 (max 15 min,
logged), gen16 (exactness already pinned at gen128; tg is
not the metric), 9 rounds rotated, paired vs n8 same round.
If load gate times out, run anyway and label contended.

## Run1 outcome: exact, perf inconclusive (contention trend)
Run1 (above method, taskset -c 3, gen128, 5 rounds rotated)
completed 2026-12-28 ~01:18-01:29 UTC under parallel wave14
benches pinned to the same cpu3. Exactness held: all 25 runs
gen_sha `6f9867799d6f`, Paris true x5, rc=0; builds exactly
one simplify note each (H6 held, incl. R=16 adding none).
Perf is invalid as a verdict: load1 drained monotonically
6.75 -> 2.31 across the sweep, absolutes [VM t1] pp 15.8-34.0 /
tg 7.2-16.2 tok/s (H5 absolute range 55-72/26-34 failed by
contention, not kernel), and the untouched-decode control
failed its own gate: paired tg medians vs R=8 were
1.036-1.063 (H5 predicted 0.98-1.02) because variants later
in each round ran on a draining machine. Paired pp medians
(1.001/1.062/1.011/1.048 for R=1/2/4/16) carry the same
upward trend bias and cannot pass/fail the >1.02 gate.
Evidence: `run.log`, `summary.txt`, `results.json`, `run_r*.txt`.

## Retry hypotheses (run2, written before run2 build/run)
Method changes, same variants/gate: rebuild all five
(`build.sh`), then pp128 gen32 (shorter spacing between
paired variants; exactness = identical 32-token gen_sha
across variants + Paris verify already in run1), 10 rounds,
order rotated by round and reversed on odd rounds (each R
occupies each position twice, linear trend cancels),
taskset -c 2 (disjoint from the cpu3 convention other
overnight benches pin), paired vs R=8 within round.
- R-H1 exact [VM t1]: one gen_sha across all 50 runs, ngen=32.
- R-H2 bias control [VM t1]: paired tg median 0.98-1.02 for
  every R (decode untouched). If any R falls outside, run2
  perf is inconclusive regardless of pp (run1 lesson).
- R-H3 pp paired vs R=8 [VM t1]: R=1 0.86-0.94, R=2
  0.95-0.99, R=4 0.98-1.01, R=16 0.94-1.01 (same as H2-H4;
  run1 gave no usable evidence to revise them).
- R-H4 absolutes [VM t1]: R=8 pp median 35-72 / tg 15-34
  tok/s (wider low end than H5: overnight contention may
  persist on other cpus via quota/steal; paired ratios +
  R-H2 control are the verdict, absolutes are context).
- Gate unchanged: non-8 R candidate only if exact, R-H2
  holds, and paired pp median >1.02 vs R=8.

## Run3 plan (before run3): CPU-time paired metric
Run2 also inconclusive [VM t1 contended]: load1 spiked to
12.56 mid-sweep (parallel waves), pp absolutes 4.8-20.7,
paired spread 0.59-1.79. Wall-clock pairing cannot resolve
a few-% tile effect under this steal. Run3 keeps the same
hypotheses but measures child CPU time (rusage utime+stime,
steal-invariant) per run, pp256 (ids x2) gen2 to raise the
prefill share of total CPU; exactness = identical gen ids
across variants (pp256 sha differs from pp128 pin by
construction). Derived predictions from H2-H4, total-CPU
ratio vs n8 [VM t1]: n1 1.03-1.08, n2 1.01-1.04,
n4 0.995-1.015, n16 0.99-1.04. Memory-bandwidth contention
can still inflate CPU time, so spread is reported; a
candidate still needs the >1.02 wall pp gate on a quiet
rerun — run3 can only rank/falsify, not promote.

## Hypotheses checked
Wall sweeps run1/run2 [VM t1 contended] inconclusive for
perf (load1 to 6.75 / 12.56, paired pp spread 0.81-1.21 /
0.59-1.79); verdict from run3 CPU-time paired (9 rounds,
pp256 gen2, load1 1.3-6.4) + run1 exactness. CPU medians
[VM t1]: n1 6.085s, n2 6.056s, n4 5.711s, n8 5.691s,
n16 5.692s. Paired CPU ratio vs n8 median: n1 1.0785,
n2 1.0731, n4 1.0084, n16 1.0014 (means 1.0729/1.0577/
1.0104/1.0188; occasional 6.2-6.4s CPU outliers under
memory contention, medians robust). Prefill is ~70% of
total CPU (quiet round pp ~63 tok/s), so +7.9% total CPU
for n1 implies pp ratio ~0.90.
| H1 exact | all gen_sha 6f9867799d6f gen128, Paris all true, pp256 gen ids identical | held | tile grouping exact at every R |
| H2 n1 pp 0.86-0.94 | CPU-implied pp ~0.90 [VM t1] | held | tlane costs ~10% prefill; n8 load-bearing |
| H3 n2 0.95-0.99 / n4 0.98-1.01 | n2 CPU 1.0731 (~n1, implied pp ~0.90); n4 CPU 1.0084 (implied pp ~0.99) | n2 failed, n4 held | act sharing does not saturate gradually: R=2 gains ~nothing over R=1, R=4 recovers nearly all |
| H4 n16 0.94-1.01, <=1.00 | CPU 1.0014, implied pp ~1.00, no simplify note | held | R=16 exactly ties R=8; no spill cliff, no gain; bigger wc/code for nothing |
| H5 decode 0.98-1.02, absolutes | wall tg/pp absolutes steal-dominated (pp 4.8-34 contended, ~63 quiet round) | inconclusive wall | decode untouched by construction; quiet wall rerun owed if a candidate ever needs the >1.02 gate |
| H6 one simplify note each | exactly 1 per build incl n16 (attn_head_prefill_simd_f16 only) | held | generated kernels compile clean |
Gate: no R beats n8 (best alternative n16 ties at CPU
1.0014, n4 1.0084) — keep shipped R=8. Curve is a
dead-end confirmation: Q6_K prefill tile is already at
its plateau R=4..16, with a cliff below R=4. Repack-path
matmat_rep_q6_n8 not swept (orig-drop scope); same R=8
plateau expected there but unmeasured.
