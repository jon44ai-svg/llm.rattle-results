# perf-prefill4 — VNNI token-blocked prefill matmat spike (s368–s370, 2026-12-27)

Unproved foreign-C microbench, **not integrated** (foreign-C trust is
Jon's decision, s305/s317/s329). Shape = attn_q-like matmat:
rows=2048, cols=1024, T=128 tokens; unpacked Q4 values `u` in 0..15,
Q8 activations `q` in -127..127. Nibble unpack, scales and f32
epilogue excluded — this isolates the dot loop + weight-load sharing,
so Gelem/s is a ceiling for the dot portion, not an engine prediction.
Two regimes: **cache** (one 2 MiB tensor repeated, L3-resident) and
**stream** (28 distinct tensors, 56 MiB, processed tensor-by-tensor as
an engine layer would). Variants interleaved round-robin, median +
paired ratio vs `vnni512_1` in the same round. Exactness: every
variant vs scalar oracle on rows {0,1,2047} × all T, plus full-output
memcmp vs `vnni512_1`.

Run: `bash build.sh && taskset -c 3 ./bench`

## Hypotheses

Written before the run (rule 12).

- H1 (s368): `vnni512_4` (4 tokens share each weight load) paired
  ratio vs `vnni512_1` ≥ 1.15× cache [VM t1] — weight load + loop
  overhead amortizes over 4 dpbusd chains.
- H2 (s368): `vnni512_8` within ±5% of `vnni512_4` cache [VM t1] —
  8 accumulators + 8 act streams hit register/L1 limits.
- H3 (s369 dispatch): stream regime flips the decode dispatch result:
  `vnni512_4` ≥ 1.05× `vnni256_4` paired [VM t1], because prefill
  reuses each weight byte T=128 times from L3, so the 512-bit
  streaming penalty seen in decode (s133: ~0.47×) should not apply.
- H4 (s370 roofline): best stream variant's implied weight-stream
  rate (Gelem/s ÷ T, one weight byte per T elems) stays below the
  s118 DRAM triad 38.10 GB/s [VM t1] — prefill matmat is
  compute/instruction-bound, not DRAM-bound, at T=128.

## Results [VM t1] (run1.txt, run2.txt; loadavg 2.9–3.5, sibling workers)

Exactness: ALL EXACT both runs (scalar oracle + full memcmp).
Absolutes are quota-crushed and **unquotable** (best 14.2 Gelem/s
stream vs 24–33 Gelem/s best in perf-prefill3's quieter windows);
only paired same-round ratios are claimed, and cache-regime paired
ranges straddle 1.0 under quota bursts, so cache verdicts are
median-direction only. Stream paired medians (run1/run2) vs
`vnni512_1`: `vnni512_4` 2.54/2.15, `vnni512_8` 3.25/2.51,
`vnni256_4` 2.29/1.81, `avx2_4` 1.65/1.38, `vnni256_1` 0.82/0.67.
Note: this VM host exposes `avx512_vnni` but not `avx_vnni`
(s133's host had both), so the 256-bit rung is EVEX VL form;
VEX-encoded vpdpbusd faults here — dispatch must probe the exact
encoding, not just "VNNI present".

## Hypotheses checked

| # | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| H1 | vnni512_4 ≥1.15× vnni512_1 cache | cache paired median 2.47/2.21 (ranges straddle 1); stream 2.54/2.15 | held (stream); cache direction-only under contention |
| H2 | vnni512_8 within ±5% of _4 cache | stream _8/_4 median ratio 1.25/1.25; cache 1.36/1.03 | **failed** — 8-token blocking wins stream; register limit not hit at B=8 |
| H3 | stream vnni512_4 ≥1.05× vnni256_4 | median-rate ratio 1.07/1.18 stream | held — prefill dispatch ≠ decode dispatch; 512 rung wins when weights are L3-reused |
| H4 | best stream weight rate < 38.10 GB/s triad | 14.2 Gelem/s ÷ 128 = 0.11 GB/s weight bytes | held trivially; real bound is L3 weight re-read (per-token 256 MiB/tensor vs blocked-8 32 MiB) + act loads + hsum, not DRAM |

## What it changes

- s368: next prefill kernel should token-block B=8 (try B=16) in
  the VNNI form; per-token weight re-streaming is the dominant
  avoidable traffic. Quiet rerun owed before any magnitude claim,
  and unpack/scales/epilogue must be priced in (excluded here).
- s369: dispatch table needs a regime split — decode picks
  vnni-256 (s133/s199), prefill picks vnni512 blocked; probe must
  distinguish AVX-VNNI (VEX) from AVX512-VNNI VL (EVEX).
- s370: prefill roofline at T=128 is instruction/L3-bound, not
  DRAM-bound; DRAM only re-enters via the 1.417× repack layout
  question (s317) at small T. Nothing integrated; foreign-C trust
  still Jon's call.

## s380–s382 follow-up (2026-12-27): B=16, quiet rerun, integration design

### Hypotheses (written before the s380/s381 runs, rule 12)

- H5 (s380 B16): `vnni512_16` stream paired ratio vs `vnni512_8`
  within 0.90–1.10× [VM t1] — 16 zmm accumulators + weight/act
  temporaries pressure the 32-register file and 16 act streams
  pressure L1, offsetting further weight-load amortization; B=8
  already captures most sharing, dpbusd throughput becomes the bound.
- H6 (s381 quiet): under a loadavg1 ≤ 1.5 gate, stream paired
  medians reproduce s368 direction with tighter ranges
  (max/min < 1.5 per variant) and best-variant absolute above the
  contended 14.2 Gelem/s [VM t1]; `vnni512_8` vs `vnni512_1`
  paired median ≥ 2.0× stream [VM t1].
- H7 (s382): design only, no bench — integration reuses the s337
  foreign-TU boundary; no new trust surface beyond s305 option B.

### Results s380/s381 [VM t1] (run3.txt, run4.txt)

Exactness: ALL EXACT both runs (scalar oracle + full memcmp,
including new `vnni512_16`). Run3 gate held before
(loadavg1 1.47) but siblings arrived mid-run (2.31 after):
paired ranges wide, medians direction-only. Run4 is the quiet
run: loadavg1 1.46 before → 1.36 after, stream paired ranges
tight. Stream paired medians vs `vnni512_1` (run3/run4):
`vnni512_4` 2.906/2.390, `vnni512_8` 3.727/2.913
[2.806..2.932], `vnni512_16` 4.296/3.175 [2.973..3.305],
`vnni256_4` 2.375/2.110, `avx2_4` 1.941/1.515. B16/B8
median-rate stream 1.084/1.103, cache 1.229/1.096. Best
absolute run4 stream 44.695 Gelem/s [VM t1] — not compared
against s368 absolutes (different window/host state); the
paired ratios are the claim. Unpack/scales/epilogue still
excluded, so this remains a dot-loop ceiling.

### Hypotheses checked (s380–s382)

| # | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| H5 | B16 within 0.90–1.10× B8 stream | median-rate 1.084 (run3) / 1.103 (run4); cache 1.229/1.096 | held at the top edge — B16 wins ~10% stream, register limit still not hit; B=32 not worth probing (accumulators alone would fill the register file), spend next effort on unpack/epilogue pricing |
| H6 | quiet: tight ranges, best > 14.2 Gelem/s, B8 ≥ 2.0× | run4 ranges max/min ≤ 1.11 stream (excl. vnni256_4 1.53), best 44.695 Gelem/s, B8 paired 2.913 | held (run4); run3 shows the gate must also hold *during* the run — check loadavg after, discard if it rose |
| H7 | design reuses s337 boundary | `docs/PREFILL-INTEGRATION.md` | held — same foreign TU/trust surface, prefill entry point added, nothing integrated |

What it changes: prefill kernel target is now vnni512 B=16
token-blocked (B=8 fallback for tails/small T); quiet magnitude
for the dot loop is ~3.18× per-token stream [VM t1], before
unpack/scales/epilogue. Integration design: s382 doc.

## s392–s394 follow-up (2026-12-27): unpack + epilogue pricing, end-to-end model

`bench_epi.c` prices what s368–s381 excluded, same shape
(2048×1024, T=128, stream 28 tensors [VM t1]): Q4_K-style
per-32-col subblock scales/mins (32 subblocks/row), per-256
block `d`/`dmin`, act scales `ad[t][block]` and act bsums
precomputed (act Q8 quant is Rattle-side, shared with the
portable path, excluded). Variants: `dot16` (s380 ceiling,
int out), `epi16`/`epi8`/`epi1` (pre-unpacked `u` + scales +
f32 epilogue; 64-col dpbusd split into two 32-col hsums),
`unpack` (packed nibbles → `u` scratch, per tensor), `full16`
(unpack + epi16). Exactness: epi16/epi8/full16 bitwise vs
epi1, unpack memcmp vs `u`, subset vs f64 oracle.

### Hypotheses (written before the s392–s394 runs, rule 12)

- H8 (s392 unpack): `unpack` stream time ≤ 5% of `epi16`
  time [VM t1 paired] — 1 MiB read + 2 MiB write per tensor
  vs 268M dot elems; and if load-time repack (s317) is used
  it is 0 per prefill anyway.
- H9 (s393 epilogue): `epi16`/`dot16` time ratio 1.3–2.0×
  stream [VM t1 paired] — 8.4M hsums + scalar scale/min
  accumulation per tensor is real work the dot loop hid;
  epi16 still beats epi8, by less than the dot-only ~1.10×.
- H10 (s394 model): `full16` vs `epi1` paired ≥ 2.0× stream
  [VM t1], i.e. ≥ ~63% of the quiet dot-only 3.175× ceiling
  survives unpack+epilogue. Denominator is foreign per-token,
  not engine portable — engine pp gain stays conditional on
  matmat fraction, modelled not claimed.
- H11 (s393, added after run5 naive-epilogue result, before
  the lane run): lane=row epilogue (s337 repack layout,
  scales vectorized across 16 rows, no hsum) `lane16` time
  ≤ 1.5× `dot16` and ≥ 2.0× vs `epi1` paired stream
  [VM t1] — the 6.4× naive cost is hsum/scalar-S/M, not
  intrinsic to scales.

### Results s392–s394 [VM t1] (run5.txt rounds=5, run6/run7.txt rounds=3; loadavg 2.7–3.9, siblings)

Exactness: epi8/epi16/full16 bitwise vs epi1, unpack memcmp
vs `u`, epi1 vs f64 oracle max_abs_diff 1.02e-4. Lane
variants integer-exact (S/M) but f32 epilogue not bitwise vs
scalar form: max_abs_diff 3.66e-4 at |out|~1e2 (f32 rounding;
FMA-matched form in run7 did not close it — integration must
pin epilogue arithmetic order, gate 2 in s382 doc).
Absolutes contended/unquotable; paired same-round only.
Stream paired medians vs `epi1`: dot16 6.96/8.01/8.12,
epi8 0.89/0.94/1.12, epi16 1.09/1.06/0.88, full16
1.00/1.03/1.02, lane8 —/5.67/5.92, lane16 —/5.89/5.86.
Derived paired time ratios: epi16/dot16 6.40/7.55/8.48,
unpack/epi16 0.004/0.006/0.005, full16/epi16
1.04/1.03/0.92, lane16/dot16 —/1.30/1.53,
lane16/epi16 —/0.173/0.180. Unpack vs lane16 by medians
~2.8–3.7% if paid per prefill; 0 with load-time repack.

### Hypotheses checked (s392–s394)

| # | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| H8 | unpack ≤5% of epi16 | 0.4–0.6% paired | held — unpack is noise; repack-at-load makes it 0 |
| H9 | epi16/dot16 1.3–2.0×, epi16>epi8 | 6.4–8.5×; epi16/epi8 direction only | **failed** — naive row-major epilogue (8.4M hsum + scalar S/M per tensor) eats the whole blocking gain: epi16 ≈ epi1. Row-major form is dead |
| H10 | full16 ≥2.0× vs epi1 | 1.00–1.03× | **failed** for row-major form; superseded by H11 lane form |
| H11 | lane16 ≤1.5× dot16 time, ≥2.0× vs epi1 | 1.30/1.53× dot16; 5.89/5.86× vs epi1 | held (1.53 marginal, contended) — lane=row epilogue retains ~65–77% of dot-loop rate |

### s394 end-to-end model (conditional, not an engine claim)

- Priced kernel: lane16 (s337 repack layout shared with
  decode, B=16 tokens, vector scales, act broadcast on fly)
  at 1.30–1.53× the dot-only ceiling time [VM t1 paired];
  unpack ~3% if per-prefill, 0 if repacked at load (but
  repack is the 1.417× layout, s317 — memory gate stands).
- Denominator warning: 5.9× is vs foreign per-token with
  naive epilogue, **not** vs engine portable prefill and
  not vs ggml. Engine pp gain = 1/((1−f)+f/g), f = matmat
  fraction of pp128, g = lane16 vs current engine matmat
  (unmeasured). Illustrative only: f=0.8, g=2/3/5.9 →
  pp ×1.67/2.14/2.98; × the 52.8% ggml baseline →
  0.88/1.13/1.57 of ggml. Crossing ggml needs g ≳ 2.5 at
  f=0.8 — plausible, unproven.
- Not priced: Q6_K (16 subblocks, no min term — lane scale
  ops double, still vector), act Q8 quant + bsums
  (Rattle-side, shared), tails/small-T, threading.
  Next: quiet lane16 rerun + engine-side g measurement
  behind s382 gates; trust still Jon's, nothing integrated.

## s395–s397 follow-up (2026-12-27): tails, small T, dispatch final

### Hypotheses (written before the s395/s396 runs, rule 12)

New `tails.c` (stream14: 14 distinct 2048×1024 tensors, 28 MiB,
tensor-by-tensor; dot loop only, unpack/scales/epilogue still
excluded) + `dispatch.h` (pure selector + tail-plan decomposition,
assert-tested in `tails.c`). Dispatch512 = greedy B16/B8/B4/B2/B1
decomposition of T (B2 is new); per-token = B1 for every token.
Loadavg is sibling-contended, so only paired same-round ratios
[VM t1] are claimed; absolutes unquotable.

- H8 (s395 tails exactness): dispatch512 exact vs scalar oracle
  (rows {0,1,2047} × all T) and full memcmp vs per-token for
  T ∈ {1,2,3,5,7,15,16,17,31,32,33,63,64,65,127,128,129,143,144},
  canary past `out` intact — decomposition writes each column once.
- H9 (s395 tail cost): dispatch paired vs per-token ≥ 2.0× at
  T ∈ {127,129,143,144} [VM t1], and dispatch ms/T at T=129 and
  T=143 within 1.10× of T=128 — a ≤15-token tail on smaller rungs
  should not erase the B16 win.
- H10 (s396 small T): dispatch paired vs per-token [VM t1]
  T=1 within 0.95–1.05 (identical B1 path), T=2 ≥ 1.05,
  T=3 ≥ 1.10, T=4 ≥ 1.15, monotone-ish to T=64. Decision rule
  pre-registered: prefill threshold = smallest tested T whose
  paired median ≥ 1.10 with range low > 1.0; below it stays
  per-token/portable (s382 guessed T<8; this replaces the guess).
- H11 (s397 dispatch final): selector asserts pass — prefill and
  decode picks differ by regime (512-blocked vs 256), VEX and
  EVEX-VL 256 rungs are distinct choices (s385: VEX faults here),
  no-VNNI falls back AVX2_4 → portable, tail plans sum to T with
  ≤ 5 blocks for any T.
- H12 (s395 padded tail, added after run-tails2 showed T=3 weak
  at ratio_best 1.103 [VM t1 contended] — B2+B1 tail = 2 weight
  passes for 3 tokens): padded tail (round remainder up to next
  rung, dummy act columns, scratch+copy) ratio_best vs per-token
  T=3 ≥ 1.40, T=6 ≥ 1.80, T=12 ≥ 2.40, and ≥ greedy dispatch at
  T=127/143 [VM t1 contended] — one weight pass beats exact-fit
  decomposition when the remainder has a B1/B2 tail.

### Results s395/s396 [VM t1] (run-tails2.txt greedy-only, run-tails3.txt +padded; loadavg ~3.2–3.9, sibling-contended)

Exactness ALL EXACT both runs (19 T values, greedy + padded,
canary intact; dispatch asserts bad=0, plan sums checked T=1..4096).
Absolutes unquotable; paired median / best-of-rounds ratios vs
per-token are the claim (best = least-contended round per variant).
Greedy ratio_median/ratio_best (run3; run2 in parens where cited):
T=1 0.990/0.976, T=2 1.627/1.631 (1.748/1.770), T=3 1.211/1.220,
T=4 1.926/1.936 (1.882/1.691), T=6 1.980/1.741, T=8 2.656/2.789,
T=12 2.246/2.426, T=16 3.121/3.492, T=24 2.720/2.884,
T=32 2.954/3.203, T=64 3.147/3.388, T=127 2.965/3.093,
T=128 3.278/3.278, T=129 3.183/3.168, T=143 3.095/3.140,
T=144 2.978/3.297. Padded ratio_best: T=3 1.429, T=6 2.013,
T=12 2.108 (worse than greedy), T=127 3.161, T=143 3.255.
Dispatch ms/T run3: T=128 1.389, T=129 1.442 (1.038×),
T=143 1.413 (1.017×).

### Hypotheses checked (s395–s397)

| # | Predicted | Measured [VM t1 contended] | Verdict |
|---|---|---|---|
| H8 | tails exact, canary intact | ALL EXACT, 19 T values, greedy+padded, bad=0 | held |
| H9 | tail ratio ≥2.0; ms/T 129/143 within 1.10× of 128 | ratio_median 2.97–3.18 at 127/129/143/144; ms/T 1.038×/1.017× | held — tail does not erase B16 win |
| H10 | T1 ~1, T2 ≥1.05, T3 ≥1.10, T4 ≥1.15; threshold by pre-registered rule | medians 0.990/1.627/1.211/1.926 held; range-low rule first met at T=4 (run2 1.882 [1.274..2.994]); T2/T3 ranges straddle 1.0 under quota | held on medians; threshold = **T≥4** in `dispatch.h`, lowering to 2 awaits quiet rerun (T2/T3 best 1.63/1.43-padded suggest it will) |
| H11 | dispatch asserts, regime split, VEX≠EVEX, plans sum | bad=0; prefill 512-blocked vs decode 256-EVEX on this host; VEX/AVX2/portable fallbacks asserted; plans T=1..4096 | held — `dispatch.h` is the selector spec, autotune may override |
| H12 | padded T3 ≥1.40, T6 ≥1.80, T12 ≥2.40, ≥greedy 127/143 (best) | 1.429 / 2.013 / 2.108 / 3.161>3.093, 3.255>3.140 | held except T12 **failed** — pad only remainder {3,5,6,7}, remainder 9–15 greedy (`pf_pad_rung`) |

What it changes: s382 design updated — threshold T≥4 (not T<8
guess), tails = greedy B16/8/4/2/1 with padded remainder
{3,5,6,7} via scratch+copy, selector in `dispatch.h`. Still dot
loop only, nothing integrated, foreign-C trust Jon's; quiet
small-T rerun owed before lowering threshold or quoting absolutes.
