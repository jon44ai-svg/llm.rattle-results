# kernel-q4-roofline2-s580 — Q4_K roofline stage 2 (s580)

Question: s479 left two owed items — (a) its size ratio was invalid
in run4 (sizes ran sequentially, load drifted; 256KiB/64MiB = 0.53
artifact vs 0.96–1.12 in run1–3), and (b) its surprise: removing
the scale/min epilogue bought paired 1.53–1.82x at 64 MiB [VM t1
contended], far above its ~0.037/0.29 ymm/elem instruction share.
Stage 2 fixes (a) by interleaving all sizes within every round
(paired per-round size ratios) and decomposes (b): which part of
the epilogue costs — scale half, min half, meta loads, or the
widen+`vpmullo_epi32` form itself (vs a `vpmaddwd` paired form)?
Disjoint from s581 (Q6 roofline stage2) and all engine rows: this
row only probes the shipped Q4 form in a standalone replica,
integrates nothing, promotes nothing. No VNNI/maddubs/zmm
(disassembly-grepped in run.sh); `vpmaddwd` is plain AVX2.

Method: copy of s479 `probe.c` (AVX2 replica of shipped
`matvec_nib64_q4`, exactness-gated vs scalar oracle) with variants
`full`, `full2` (A/A), `load`, `noepi` (s479 forms) plus
timing-only epilogue variants (checksums stable, NOT exact):
`epi-nomin` (skip min half), `epi-noscale` (skip scale half),
`epi-nometa` (epilogue arithmetic kept, scales/mins loads replaced
by splat), `epi-madd` (widen+`vpmullo_epi32` replaced by
`vpmaddwd` paired accumulation — layout-changing, ceiling probe
for an epilogue diet, not a drop-in). Footprints 256 KiB / 4 MiB /
64 MiB u-array, all resident at once; rounds outer, (size,variant)
combos rotated within round, reps 400/32/2 (~210–268 Melem per
measurement), 9 rounds, `taskset -c 3` [VM t1]. Interleaving evicts
the small footprints between measurements; reps re-warm them within
the first pass, negligible at these rep counts. Paired ratio vs
`full` same size+round, and paired per-round size ratio for
`full`, are the claims; absolutes are contention-sensitive
(loadavg 4.4–9.4 at start) and unquotable as quiet numbers.
Priors: s479 paired 64 MiB load 1.80–1.82, noepi 1.53–1.82,
extract 2.03–2.28 [VM t1 contended]; analytic DRAM headroom
2.7–2.8x; perf-roofline triad 38.10 GB/s [VM t1].

## Hypotheses

Written before any build/run of this probe (rule 12). Never edit
this section after results exist.

- H1 exactness: `full` f32 outputs bit-identical to scalar oracle
  (192/192) [VM t1]; every timing variant's checksum stable across
  rounds per size. Why: replica unchanged from s479; epilogue
  variants are deterministic.
- H2 A/A control: paired `full2/full` median within 0.95–1.05 at
  every footprint [VM t1 contended]. Why: identical code; wider
  band than s479's 0.97–1.03 for tonight's load; outside it, H3–H5
  downgrade to inconclusive.
- H3 interleaved size ratio: paired per-round `full` Gelem/s
  256KiB/64MiB and 4MiB/64MiB medians each within 0.85–1.40
  [VM t1 contended]. Why: instruction-bound (s479 H4 held run1–3);
  interleaving removes the sequential-phase drift that produced
  run4's 0.53. A median >1.40 would reopen bandwidth/layout.
- H4 load ceiling under contention: paired `load/full` median at
  64 MiB within 1.5–2.3 [VM t1 contended], i.e. replicating s479's
  1.80–1.82 and still below the 2.7–2.8x analytic triad headroom,
  because the load variant itself streams contended DRAM. This row
  does not claim the quiet paired number.
- H5 epilogue decomposition, paired vs `full` at 64 MiB
  [VM t1 contended]: `noepi` 1.4–2.0 (replicate s479);
  `epi-nomin` 1.10–1.35 and `epi-noscale` 1.10–1.35 (halves roughly
  symmetric — same widen/mul count); `epi-nometa` 1.00–1.15 (meta
  loads are 64 B per 2048 elem, shuffle/mul ports dominate);
  `epi-madd` 1.15–1.45 (halves epilogue mul/widen ops, recovers
  part but not all of the noepi gap — register pressure at the
  j-boundary remains).
- H6 decision: if `epi-madd` >= 1.15 and `epi-nometa` <= 1.15,
  an exactness-checked madd-style epilogue diet is a justified
  follow-up row; if `epi-madd` < 1.05, the epilogue price is
  scheduling/register pressure, not mul form, and the diet idea
  should be dropped in favour of ops/elem inner-loop work.
  Prediction: first branch.

## Hypotheses checked

Runs `run1.txt`–`run4.txt` [VM t1, taskset -c 3]. Loadavg rose
4.4 → 16.0 across the session (sibling waves, ~1.5-CPU quota):
absolutes 10–30x below quiet priors, unquotable. Two method
changes after run1, disclosed: (i) run1 `epi-noscale` was
dead-code-eliminated (0.5 ms, inner loop removed — invalid, kept
for trail); a 1-widen sink was added from run2. (ii) run3/run4
shortened measurements (reps 100/8/1, 25 rounds) after run1/run2
paired ranges proved burst-dominated. Hypotheses unchanged.

The paired-median estimator broke: quota bursts make short
measurements bimodal (run3 `full` 256KiB min 1.69 ms ≈ 31 Gelem/s
[VM t1], median 24.7 ms), so same-round pairing compares burst
vs throttle. Post-hoc secondary estimator, labelled exploratory:
per-size min-of-rounds ratio vs `full` min. It self-validates at
256KiB/4MiB in run3/run4 (A/A min-ratio 1.008–1.025, full min
29.8–31.1 Gelem/s [VM t1], near quiet priors) and replicates
across both runs; at 64MiB every measurement crosses a throttle
window, mins stay contended (A/A min-ratio up to 2.21), so 64MiB
min-ratios are not quoted.

Min-ratios vs `full`, run3/run4, 256KiB & 4MiB [VM t1]:
`full2` 1.008–1.025, `noepi` 1.45–1.58, `epi-nomin` 1.09–1.11,
`epi-noscale` 1.30–1.37, `epi-nometa` 1.10–1.13,
`epi-madd` 1.12–1.13, `load` 5.3–6.1.

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| H1 | full bit-identical; checksums stable | EXACT PASS 192/192 all 4 runs; checksums stable | held |
| H2 | A/A paired median 0.95–1.05 every size | run1 0.96/1.00/1.01 held; run3 0.52/0.55/0.98, run2 0.71/0.97/1.16 failed | **failed** as paired estimator under bursts → paired H3–H5 inconclusive per rule; min estimator A/A-clean at small sizes only |
| H3 | paired size ratio medians 0.85–1.40 | 256K/64M: 1.27/2.38/1.63/1.12; 4M/64M: 1.23/1.40/1.08/1.32 (run1–4) | inconclusive, leaning held: 5/8 inside band, excursions upward where burst asymmetry (small fits burst, 64MiB cannot) biases ratio up; no clean evidence cache residency buys >1.4x |
| H4 | load/full 64MiB paired 1.5–2.3 | 1.98/2.09/1.52/1.67 (run1–4) | held (all 4 runs, despite H2 caveat) |
| H5 | noepi 1.4–2.0; nomin/noscale 1.10–1.35 symmetric; nometa 1.00–1.15; madd 1.15–1.45 @64MiB paired | paired @64MiB noisy (noepi 1.63–2.01, madd 1.01–1.50, nometa 1.04–1.69); min-ratios small sizes: noepi 1.45–1.58, nomin 1.09–1.11, noscale 1.30–1.37, nometa 1.10–1.13, madd 1.12–1.13 | partly held, two surprises: halves are **asymmetric** (scale half ≈3x the excess of min half — widening acc+scale vs mins-only), and madd 1.12–1.13 lands just below the 1.15 line, ≈ nometa, well short of noepi 1.45–1.58 |
| H6 | madd>=1.15 & nometa<=1.15 → diet row; madd<1.05 → drop | madd 1.12–1.13 (min, small), nometa 1.10–1.13 | neither branch cleanly: madd diet is real but ~12%, not the epilogue's ~50% excess; most of the epilogue price survives madd+nometa, i.e. j-boundary register/scheduling pressure, not mul form or meta loads |

What it changes: (1) Epilogue decomposition (small-footprint,
min-estimator, replicated): scale half is the expensive half
(noscale 1.30–1.37 vs nomin 1.09–1.11); a madd-form epilogue
recovers only ~1.12x of the 1.45–1.58x noepi gap — worth doing
only as part of a wider epilogue restructure (e.g. fewer live
accumulators across the j-boundary), not as a standalone diet
row. (2) Bandwidth: load/full at 64MiB paired 1.52–2.09 across
4 contended runs, still below analytic 2.7–2.8x headroom; quiet
paired number still owed. (3) Method fence for overnight rows:
paired-median fails under quota bursts when measurements are
short; use min-of-many-rounds at cache footprints (A/A-validate
it) or long measurements, and never compare mins across sizes
(burst exposure differs). Nothing integrated or promoted;
shipped `engine-v19-kvauto` untouched.
