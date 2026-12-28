# perf-prefill5 — s408 Q6 unpack-once pair, s409 quant_repack fusion, s410 phase profile (2026-12-28)

Foreign-C micro spikes + engine timing, [VM t1] taskset, paired
same-round ratios are the claim (siblings contended, absolutes
unquotable). Nothing integrated; shipped engine-v19-kvauto untouched.

## Hypotheses (written before runs, rule 12)

- H1 (s408): Q6 6-bit unpack-once shared across a pair of token
  blocks (2x64, T=128, 1024x3072) vs unpack-per-block: paired
  >=1.15 [VM t1] gate, bit-identical int32 out. Why: unpack is
  per-element shift/mask work repeated per use in current n8 path.
  Risk: dot dominates, unpack share may be <13% capping gain <1.15.
- H2 (s409): fused quantize+repack (single pass, write ActsT
  layout directly, no tmp Q8 roundtrip) vs engine-form
  quantize-to-tmp+scatter: bit-identical acts (qs/d/bsums),
  micro paired >=1.3 [VM t1]. Prefill translation: quant_repack
  was 3.51% of prefill (profile2, v11), so gate paired prefill
  >=1.02 needs micro >=1.75x or a larger current share; expect
  micro win but prefill gate likely FAIL on arithmetic alone.
- H3 (s410): shipped kvauto vs v17 pp128/gen128 paired [VM t1]:
  prefill ratio 0.98-1.05, decode 1.00-1.06 (quiet s332 dec
  1.040), gen_sha both 6f9867799d6f, quant share of step <5%.
  Bucket shares: measured prefill/decode/quant split; matmat
  share modelled from profile2 (79.89% pp / 85.93% dec, v11),
  labelled modelled, not measured on v19.

## Hypotheses checked

Loadavg ~5 (siblings), absolutes unquotable, paired medians only.

| # | Predicted | Measured [VM t1 contended] | Verdict |
|---|---|---|---|
| H1 s408 | unpack-once pair >=1.15, exact | exact=1 all runs; medians run3 1.140 [0.918..1.412], run4 0.885 [0.744..1.664] | **failed/inconclusive** — gate not met; unpack share too small vs dot in this form, contention swamps. Do not integrate on this evidence; quiet rerun owed if pursued |
| H2 s409 | fused micro >=1.3, exact; prefill gate >=1.02 needs micro >=1.75 | exact=1; micro medians 1.373 / 1.514 | micro held, **prefill gate failed on arithmetic**: 3.51% share x 1.37-1.51 micro = prefill x1.010-1.012 modelled, <1.02. Worth fusing only bundled with resid/transpose movement |
| H3 s410 | pp 0.98-1.05, dec 1.00-1.06, sha pin, quant <5% | sha 6f9867799d6f both, all rounds; quant share v17 ~1.97% / kvauto ~2.72% median; pp_share ~37/36%, dec ~63/64%; paired pp 1.156 dec 1.103 run2 (1.248/1.204 run1) | sha+quant held; ratios **failed as measurement** — contention-flattered, absolutes 11-24 tok/s vs 64/28 quiet-era. Quiet s332 (pp 1.014 dec 1.040) stands; this profile's claim is bucket split only |

Bucket shares (measured split, modelled matmat): prefill ~36-37%
of pp128+gen128 wall, decode ~63-64%, quant ~2-3% of step;
matmat modelled 79.89% of prefill / 85.93% of decode (profile2
v11). Next lever remains matmat, not quant/unpack micro-fusion.

---

# perf-prefill5 — portable n8 Q4 tile + blocked transpose (s404–s406, 2026-12-28)

Context: shipped `engine-v19-kvauto` prefill Q4 is n4 row tile
(`matmat_n4_q4`, rows%4); Q6 already n8. Resid/transpose already
8x8 SIMD tiles since v13 (`transpose8_tile`) — profile2 shares
(resid 5.14%, transpose 2.01% [VM t1], engine-v11 scalar scatter)
are stale upper bounds, not current shares.

## Hypotheses (written before runs, rule 12)

- H1 (s404): generated `matmat_n8_q4` (R=8 named accumulators,
  same integer sums/f32 epilogue order as n4) is bit-identical
  (gen_sha `6f9867799d6f` pp128/gen128) and paired pp128
  >= 1.08x vs shipped kvauto [VM t1]. Why: act load+cast shared
  across 8 rows instead of 4; risk: named-accumulator codegen
  cliff (Q6 R>1 cliff in perf-prefill2) / register pressure
  (16 i32 acc + 16 i16 acc per chunk) may make it slower.
- H2 (s405 resid): row-blocked transpose-add (64-row blocks
  outer, t inner) beats current t-outer 8x8 loop by >= 1.10x
  paired on rows=1024,T=128 add [VM t1], exact memcmp. Why:
  dst 64-wide slices stay cache-resident across t; current
  sweep streams all of dst per t-block. Even if held, current
  share << profile2 5.14%, so pp128 gate 1.03 likely fails.
- H3 (s406 transpose): same blocking, copy variant rows=3072
  (gate/up) and 1024, >= 1.10x paired [VM t1], exact. pp128
  gate 1.01 needs transpose share >= ~9% at 1.10x — unlikely
  post-v13; expect honest null at engine level.

Method: transpose.c exact memcmp vs scalar oracle, paired
interleaved rounds taskset -c 3 [VM t1], median ratio.
n8: transform.py generates candidate from kvauto engine.rt,
build unproved -O3, gen_sha gate, paired pp128/gen128
interleaved vs shipped binary, prefill_tok_s ratio median.

## Hypotheses checked (2026-12-28, loadavg ~2.5-3.9 sibling-contended)

| # | Predicted | Measured [VM t1 contended] | Verdict |
|---|---|---|---|
| H1 s404 | gen_sha identical, pp128 >=1.08 | gen_sha `6f9867799d6f` both (rounds 6-8); paired pp ratios 0.845/1.297/0.960/1.119/1.002/0.987/0.512/1.109, median ~0.995, absolutes 6.3-37.6 tok/s (quiet ~48) | exactness held; speed gate **not met / inconclusive** under contention — do not integrate on this evidence; quiet rerun owed. Build 906,768 B, only known f16 simplify note |
| H2 s405 | rb64 resid >=1.10, exact | exact all variants; rb64 add ratios 0.944 (1024) / 0.982 (3072) / 1.031 (2048); rb128 add 1.041/1.121/1.083, rb256 1.045/1.019/1.083 | H2 **failed** as stated; rb128 is the only consistent add win (~1.04-1.12 component), far below pp128 1.03 gate at post-v13 share — honest null at engine level |
| H3 s406 | rb64 copy >=1.10, exact | exact; rb64 copy 0.955/0.941/1.046; rb128 copy 1.012/0.953/1.054; rb256 copy 1.007/1.206/1.051 | **failed**; no consistent blocking win for copy, pp128 1.01 gate not credible — honest null |

What it changes: n8 transform is ready (`transform_n8.py`,
anchor-asserted, bit-identical) but needs a quiet paired rerun
before any integration claim; transpose loop-order blocking
beyond the v13 8x8 tile is not a lever worth engine churn
(rb128 resid-add component ~1.08 median is the only signal,
worth bundling only if a quiet profile shows resid share
back above ~3%). Logs: `run-n8.txt`, `run-transpose.txt`.
