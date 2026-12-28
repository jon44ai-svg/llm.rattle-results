# bench-s466-swiglu — prefill SwiGLU fuse quantize probe (s466)

Shipped engine `engine-v19-kvauto` (default `--kv f32`), Qwen3-0.6B
Q4_K_M, `--prefill orig-drop --chunk 64` (shipped headline mode),
[VM t1] `taskset -c 3`, rotation-interleaved same session.

Prior art / why this shape: s147 (`engine-v18-fusedswiglu`) fused
naively — amax tracked inside the silu loop, bsums in the qs pass,
direct strided ActsT stores — and regressed (micro prefill
0.74–0.76x, engine paired pp 0.926 under contention): it destroyed
the autovectorization of the separate loops. That shape is ruled
out and is NOT retested here. Since s147 the shipped engine also
gained SIMD `quantize_block` (s183), so the quantize half is a
different kernel than s147 fused into.

Untested shape probed here — block-staged fusion, every inner loop
kept separate and contiguous, `quantize_block` and the ActsT
scatter byte-for-byte the shipped code:

- `ship`: shipped source unmodified. Prefill FFN per layer:
  gate matmat -> transpose `gate_c`, up matmat -> transpose
  `act_c`, scalar SwiGLU loop over all `n*ffn` writing `act_c`,
  then `quantize_repack(act_c)` (per token/block `quantize_block`
  + strided scatter to ActsT), down matmat.
- `ftmp`: per (token, 256-block): SwiGLU into a contiguous
  `[f32; 256]` tmp (same f32 expression/order per element),
  immediately `quantize_block(tmp)` (unchanged SIMD kernel),
  scatter the Q8K to ActsT exactly as `quantize_repack` does;
  tail lanes zeroed as shipped. `act_c` is never written by the
  SwiGLU pass (it still holds `up`; next layer overwrites it).
  Saves the `act_c` dirty write + cold re-read pass
  (n=64, ffn=3072: 768 KiB per layer-chunk).
- `fact`: same staging but SwiGLU writes the `act_c` block slice
  and quantizes from it immediately (rmsnorm_quant_fused shape);
  `act_c` stays filled. Saves only the cold re-read, keeps the
  dirty write. Control separating the two traffic terms.

Exactness argument: identical silu f32 values into the identical
`quantize_block`, identical scatter indices/values, identical
tail-lane zeros => ActsT bit-identical => gen ids bit-identical.
QuantStats calls/blocks unchanged; `stats.ns` excludes the fused
down-quantize (no per-block clock in the hot path), so the engine
`quant` line is accounting-only and not comparable across arms.

Workloads: primary pp512 gen8 (ids_pp128 repeated 4x, chunk64 =
8 chunks; longer prefill averages contention), secondary pp128
gen32 (identity pin vs s463 + level check). 7 rounds pp512,
5 rounds pp128, 3 arms rotation-interleaved.

## Hypotheses

Written before any s466 build/run (Jon rule 12):

- H1 identity [VM t1]: pp128 gen32 gen_sha `ff4a1374eb22` for
  every arm/run (s463 pin); pp512 gen8 a single gen_sha across
  all arms/runs (value not pre-pinned, equality is the gate);
  quant calls/blocks identical across arms within a workload.
  Why: exactness argument above; only loop staging changes.
- H2 ftmp speed [VM t1]: pp512 paired pp vs ship median
  0.998–1.008. Why: ceiling is small — s147 profile silu 1.62%
  + quant_down 1.32% of prefill, and fusion saves only the
  act_c write+re-read fraction of that (~11M f32 write+read =
  88 MiB at pp128, L2-resident, ~0.2–0.5% of prefill time);
  block staging keeps silu/quantize/scatter loops in their
  shipped vectorizable shapes, so no s147-style regression.
  Ship-candidate gate: paired median >= 1.005 AND >= 5/7
  rounds > 1.0; below that, not worth a shipped-engine change.
- H3 fact speed [VM t1]: pp512 paired pp vs ship median
  0.998–1.006, and fact <= ftmp + 0.003. Why: fact keeps the
  act_c dirty write ftmp removes; if fact > ftmp materially,
  the tmp-array codegen, not traffic, is the term that matters.
- H4 pp128 consistency [VM t1]: pp128 paired pp medians same
  sign/order as pp512 within ±0.01. Why: same per-token work;
  pp128 is shorter so contention noise is larger.
- H5 decode [VM t1]: paired decode vs ship within 0.97–1.03
  (pp128 gen32). Why: decode code untouched; gen32 under
  contention is the noise risk to this band (s463 H6 failed
  this way for one arm).
- H6 load [VM t1]: if loadavg 1m >= 2.0 during rounds,
  absolutes are steal-affected and only paired ratios are
  quoted; if the paired per-round spread (max-min) exceeds
  0.02, a sub-1% effect is declared inconclusive rather than
  claimed either way (wave15 siblings share this VM).

## Hypotheses checked

Deviation from the pre-registered plan, disclosed: the pp512
7-round run was aborted after round 1 and the pp128 5-round run
after 2 full rounds + 1 run. Wave15 siblings + a bazel build
saturated the 4-vCPU VM (loadavg 1m 2.80–13.13 across runs;
ship pp128 8.71–10.22 tok/s vs 65.75 quiet bench-fair6 [VM t1],
~7x steal). Paired spread already exceeded the H6 0.02
inconclusive line by >10x, so remaining rounds could not change
any speed verdict; they would only steal CPU from siblings.
Completed: 10 runs, all rc=0 (pp512 r1 x3 arms, pp128 r1–r2 x3
+ r3 fact). Evidence: `results_partial.json`, `run_*.txt`,
`run.log`, `run_aborted_load.log`, `build.log` (exactly one
known simplify note per binary; ship 870,336 B, ftmp/fact
878,704 B). Variant diff vs shipped is only the added fused fn
+ call-site replacement (anchor-asserted `transform.py`).

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 | pp128 gen_sha `ff4a1374eb22` all arms; pp512 single sha; quant calls/blocks equal | pp128 `ff4a1374eb22` 7/7 runs; pp512 `63db45683bfb` 3/3; quant 17840/124784 (pp128) and 58136/406928 (pp512) identical all arms | held | block-staged fusion (both stagings) is bit-identical to shipped at pp128 gen32 + pp512 gen8; exactness gate passes |
| H2 | ftmp pp512 paired 0.998–1.008; ship gate >=1.005 + >=5/7 rounds | pp512 r1 paired 0.9024; pp128 paired 0.9697, 1.0677 | inconclusive | spread 0.098 (pp128) >> 0.02 H6 line; no speed claim, ship gate not met on this evidence |
| H3 | fact pp512 paired 0.998–1.006, fact <= ftmp+0.003 | pp512 r1 1.0941; pp128 0.7896, 1.2503 | inconclusive | same contention; fact-vs-ftmp ordering flips by round, traffic-vs-codegen question unresolved |
| H4 | pp128 medians same sign/order as pp512 ±0.01 | order flips between rounds within pp128 alone | inconclusive | pp128 is not a usable proxy under this load either |
| H5 | decode paired 0.97–1.03 | pp128 paired ftmp 0.8589/2.0975, fact 0.6121/2.3898 | failed | gen32 decode is pure contention noise here (decode code untouched, H1 identity); band unmeasurable at loadavg >3 |
| H6 | load >=2.0 => paired only; spread >0.02 => sub-1% inconclusive | loadavg 1m 2.80–13.13; paired pp spread 0.098–0.46 | held | absolutes not quotable; speed declared inconclusive per pre-registered rule, runs aborted |

Verdict: **exact, speed unknown — do not ship, do not drop.**
Both block-staged shapes are bit-identical to shipped
`engine-v19-kvauto` (the s147 naive shape's exactness also held;
its failure was speed). Whether staging preserves the shipped
loops' vectorization (the s147 failure mode) is precisely what
contention hid. Owed quiet rerun, unchanged pre-registered
plan: `bash bench-s466-swiglu/build.sh && python3
bench-s466-swiglu/run.py` (defaults pp512 x7 + pp128 x5) at
loadavg 1m < 1.5 [VM t1]; ship-candidate gate stays paired
median >= 1.005 AND >= 5/7 rounds > 1.0, else drop the fusion
(ceiling ~0.2–0.5% does not justify shipped-engine churn below
that). No promotion, no shipped-source change in this row.
