# MoE expert matvec Q4_K probe (s540)

Row s540 "MoE expert matvec Q4 probe" (group Refill 2026-12-28: moe).
Disjoint dir `moe-q4-probe-s540/` only; no kanban/STATUS/shipped-engine
edits from this worker, no download, no VNNI, no promotion. Jon go-ahead
overnight 2026-12-28.

## Why / what this expands

s113 (`kernels-moe/`) proved routing + four-quant expert dispatch exact
on synthetic data, but its expert matvec is scalar f32 dequant:
Q4_K 0.401-0.410 Gelem/s [VM t1] at 512x1024, and its routed MoE token
was exactly matvec-bound. s437/s438 built AVX2 maddubs paths for
Q5_K/Q8_0 experts; Q4_K — the quant a Q4_K_M MoE file would actually
carry for gate/up/down — has no expert-shape AVX2 probe. perf-intdot
measured int-SIMD Q4_K at 9.54-9.62 Gelem/s cache-resident
(2048x1024 attn_q, Rattle portable SIMD) and 6.94-8.14 streaming,
but dense shapes, not expert shapes, and not the gate/up/down trio
with its activation-sharing structure.

This probe, synthetic only (deterministic LCG Q4_K blocks, full-range
scales/mins/nibbles; no GGUF read or fetched):

- Geometry = s443 scenario A proxy (NOT a Qwen4 claim): h=2048,
  m=768, expert = gate 768x2048 + up 768x2048 + down 2048x768
  = 4.72M elem = 2.65 MB at Q4_K (144 B / 256 elem). Gate/up rows
  are 8 blocks, down rows 3 blocks — the asymmetry is the point.
- Variants, same binary, paired interleaved rounds, `taskset -c 0`,
  [VM t1]: (A) scalar f32 dequant matvec (s113 style,
  no-tree-vectorize), (B) AVX2 integer: Q8_K-style activation quant
  (amax/127, lrintf, per-subblock sums) + vpmaddubsw/vpmaddwd
  (no VNNI; pair sums |2*15*127|=3810, no i16 saturation) direct
  from packed Q4_K layout, f32 epilogue `d_q8*(d*S - dmin*M)` per
  block, (B-scalar) same integer path with scalar block dot, as the
  exactness reference for B.
- Full-expert SwiGLU: down(silu(gate(x))*up(x)); B quantizes x once
  for gate+up and the silu product once for down.
- Warm (1 expert repeated, 2.65 MB, L3-resident; L3=16 MB here) vs
  streaming (rotate 8 distinct experts = 21.2 MB > L3, the k=8
  routed set of one layer-token), equal total work per rep.
- Exactness: B vs B-scalar bit-identical y on all three shapes;
  B vs A rel RMS (activation-quant numerics, the ggml change);
  A row-0 gate dot vs Python f64 oracle from hex-dumped blocks+x
  (`check.py`).
- Activation-quant cost timed separately at h=2048 and m=768.

Load note: parallel overnight waves share this VM (loadavg ~4-6 at
start), so absolutes are steal-affected; gates are on paired
interleaved ratios and medians, absolutes quoted with that caveat.

## Hypotheses

Written and committed before any experiment ran (CLAUDE rule 12).
All speed numbers [VM t1], single thread pinned `taskset -c 0`,
paired interleaved rounds, median of per-round ratios.

- H1 (exactness): AVX2 integer y is bit-identical to scalar-integer
  y on gate/up/down shapes (same S/M integers, same epilogue order).
  Integer-vs-f32-dequant rel RMS is 0.2-0.6% on each shape
  (perf-intdot measured 0.355% attn_q Q4_K; Q8 activation quant is
  the only numerics change). Scalar f32 row-0 gate dot matches the
  Python f64 oracle to <1e-4 relative. Any bit mismatch points at
  nibble unpack (low=subblock 2c, high=2c+1 per 64-elem chunk),
  not rounding.
- H2 (warm expert speed): AVX2 integer full-expert SwiGLU is
  6-14x the scalar f32 expert, paired [VM t1]. Scalar should land
  near s113's 0.40 Gelem/s (~11.8 ms/expert); AVX2 at expert shapes
  2.5-5.5 Gelem/s (1.4-3.1 GB/s packed) — below perf-intdot's
  9.5 Gelem/s dense cache-resident rate because gate/up rows are
  short (768 rows), down rows shorter still in blocks (3/row),
  and the 2.65 MB expert is L3- not L2-resident (L2=1 MB here).
  If AVX2 lands <6x, expert-shape overhead, not unpack, is the
  blocker for MoE decode and repack/layout work outranks kernel
  tuning.
- H3 (down asymmetry): AVX2 down matvec (2048x768, 3 blocks/row)
  runs 10-30% below gate matvec (768x2048, 8 blocks/row) in
  Gelem/s — per-row epilogue + horizontal reduction amortizes over
  3 blocks instead of 8. Scalar f32 asymmetry is <10% either way
  (dequant work per element dominates, shape-independent).
- H4 (streaming k=8 set): rotating 8 experts (21.2 MB > 16 MB L3)
  costs AVX2 20-80% more per expert than warm single-expert —
  at 2.65 MB/expert the warm rate already implies >1.4 GB/s, and
  DRAM streaming on this shared VM will not sustain the L3 rate.
  Scalar streaming-vs-warm differs by <10% (0.40 Gelem/s =
  0.225 GB/s packed, compute-bound, cache state irrelevant).
  This is the number that prices a routed layer-token: k experts
  are never the same expert twice.
- H5 (activation quant amortization): scalar quantize of x (h=2048)
  costs 2-8 us [VM t1]; shared across gate+up of all k=8 experts
  (16 matvecs) it is <1% of the k=8 AVX2 routed expert time, and
  even requantized per expert it stays <1% of one AVX2 expert.
  Quantization is not a reason to avoid the integer path in MoE;
  the down activation (m=768, per expert, cannot share) is the
  only per-expert quant and is smaller.
- H6 (SwiGLU glue): full-expert AVX2/scalar paired ratio is within
  20% of the gate-matvec-only ratio — silu over m=768 (768 expf)
  plus two activation quants add <5% to the AVX2 expert time.
  If H6 fails, glue, not matvec, needs fusion work before any
  engine integration.

## Results

Run: `bash build.sh && taskset -c 0 ./probe > run.txt && python3
check.py run2.txt`. `vpdpbusd` count 0 (no VNNI). Three runs kept
(`run.txt`, `run2.txt`, `run3.txt`) plus `run1-biased-gen.txt`.

Two method disclosures, both after the hypotheses commit:
(1) First run generated independent full-range scales/mins, which
biases E[w] far from 0; full-expert rel RMS was 4.06% from silu
saturation on huge gate values, not kernel numerics. Generator
fixed to realistic centered blocks (d=2^-11, dmin=2^-8,
mn~=0.9375*sc, w std ~0.046); speed instruction mix unchanged,
and run1 speeds agree with later runs. (2) Parallel overnight
waves steal whole rounds on this VM (loadavg 3-5; some rounds
3-5x, run3 medians pure contention). Medians are therefore not
quotable; verdicts use min-of-rounds (quiet window), consistent
across run1/run2 clean rounds. Paired-ratio medians in the raw
files are contention artifacts where they exceed ~17.

Correctness (identical every run): AVX2 integer vs scalar integer
bitdiff 0/768 gate, 0/768 up, 0/2048 down, 0/2048 full expert.
Integer vs f32 dequant rel RMS: gate 0.408%, up 0.412%, down
0.377% — the Q8 activation-quant numerics, in line with
perf-intdot's 0.355%. Full-expert rel RMS 1.53%: silu product
amplifies gate/up errors and the down activation quant sees the
act distribution's outliers; per-matvec 0.4% does not compose to
0.4% through SwiGLU. Scalar f32 gate row-0 vs Python f64 oracle
rel 2.2e-07 (`check.py`).

Speed [VM t1], min-of-rounds, run2 (run1 clean rounds agree
within ~2%):

| bench | A scalar f32 | B AVX2 int | ratio |
|---|---|---|---|
| gate 768x2048 warm | 2.327 ms, 0.676 Gelem/s | 0.134 ms, 11.73 Gelem/s (6.60 GB/s) | 17.4x |
| down 2048x768 warm | 2.311 ms, 0.681 Gelem/s | 0.134 ms, 11.76 Gelem/s | 17.3x |
| expert SwiGLU warm | 6.940 ms, 0.680 Gelem/s | 0.412 ms, 11.46 Gelem/s (6.45 GB/s) | 16.9x |
| expert stream8 (per expert) | 6.902 ms, 0.684 Gelem/s | 0.415 ms, 11.37 Gelem/s (6.40 GB/s) | 16.6x |

Activation quant: h=2048 median 7.7-9.4 us in cleaner runs
(44 us in contended run3), m=768 2.8-3.5 us.

Translation, scenario-A arithmetic only: one routed layer-token
(k=8 experts) = 3.32 ms of expert matvec at this rate; 48 layers
= 159 ms/token expert-only ceiling ~6.3 tok/s single-thread
[VM t1] before attention/router/shared expert — vs scalar f32
48*55.2 ms = 2.65 s/token. Against ggml's Q4_K vec_dot bar
11.4 GB/s, B's 6.4-6.6 GB/s is ~57%: expert shape is not the
gap, kernel efficiency vs ggml still is (same ~2.5x-to-parity
story as perf-intdot, now confirmed at expert shapes).

What this does not prove: anything about a real Qwen4 file
(shapes, tensor types per expert, routing), multi-thread scaling,
or phone/PC rates. Synthetic centered blocks only.

## Hypotheses checked

| # | predicted | measured [VM t1] | verdict |
|---|---|---|---|
| H1 | AVX2 bit-identical to scalar-int; rel RMS vs f32 0.2-0.6%/shape; oracle <1e-4 rel | bitdiff 0 everywhere; 0.377-0.412%; oracle 2.2e-07 | held. Full-expert RMS 1.53% (not gated): SwiGLU amplifies per-matvec quant error ~4x — budget for it in any MoE numerics gate |
| H2 | expert AVX2/scalar 6-14x; B 2.5-5.5 Gelem/s; scalar ~0.40 | 16.9x; B 11.46 Gelem/s; scalar 0.68 | FAILED upward on every term. Expert shape does not penalize AVX2 (beats perf-intdot dense 9.5 Gelem/s); scalar fused dequant-dot is 1.7x s113's dequant-to-tmp 0.40. Belief update: MoE decode blocker is ggml-parity kernel efficiency (~57% of 11.4 GB/s), not expert geometry or layout — repack-for-shape work is not justified by this |
| H3 | down 10-30% below gate Gelem/s (AVX2); scalar <10% asym | down/gate = 1.003 AVX2, 1.007 scalar | FAILED: no asymmetry. 3-block rows amortize epilogue fine; one kernel serves gate/up/down |
| H4 | stream8 AVX2 +20-80%/expert vs warm; scalar <10% | AVX2 +0.7%, scalar -0.6% (min-of-rounds) | FAILED: rotating 21.2 MB through 16 MB L3 costs nothing measurable — single-core DRAM streaming sustains the 6.4 GB/s the kernel demands. Expert residency/cache state is a disk question (s443/s538), not a DRAM-bandwidth one at t1 |
| H5 | quant2048 2-8 us; <1% of k=8 time shared; <1% per expert requantized | 7.7-9.4 us; 0.28% shared; 2.28% per-expert | partially failed: shared clause held with 3.5x margin, per-expert clause failed — quantize x once per layer and share across all k experts (also down quant 3.5 us = 0.8%/expert is the floor) |
| H6 | expert ratio within 20% of gate ratio; glue <5% of B expert | ratio-of-ratios 0.971; B expert 0.412 ms vs 3x gate 0.402 ms = +2.5% glue | held |

Belief updates / next rows: (a) Q4_K expert matvec is solved at
the shape level — AVX2 maddubs direct from packed layout,
11.4-11.8 Gelem/s [VM t1], one kernel for gate/up/down, no
streaming penalty; remaining gap is ggml parity (~57% GB/s),
shared with dense decode, not MoE-specific. (b) Share the x
activation quant across all k experts per layer (2.28% -> 0.28%).
(c) MoE numerics gates must be set at expert output, not matvec:
1.53% vs 0.4%. (d) s541 (Q6 probe) can reuse this harness;
expect the same shape conclusions, different unpack cost.
Nothing here authorises engine integration or download.
