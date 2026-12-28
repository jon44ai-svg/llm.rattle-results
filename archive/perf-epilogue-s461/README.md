# perf-epilogue-s461 — prefill epilogue fuse bias-free scale, exact? (s461)

Row s461: "Prefill epilogue fuse bias-free scale exact".
Foreign-C micro probe only, disjoint dir `perf-epilogue-s461/`;
no shipped-engine edit, no promotion, no downloads, no VNNI,
no .kanban/STATUS edits (parent syncs board).

## What "bias-free scale" is in the shipped engine

`engine-v19-kvauto` prefill Q6_K tile `matmat_n8_q6`
(8 rows x 32-token chunk, per 256-col block b) ends with

    out_i += dv * splat(ds_i) * t_i.cast::<f32>()   // i = 0..8

i.e. `out += fl(fl(dv*ds) * fl(t))`, dv = per-token act scale
(32 lanes), ds_i = per-row Q6 block d (f16->f32), t_i = exact
i32 sub-block-scaled dot. Q6_K is *bias-free*: unlike Q4_K
(`ov + dv*(splat(ds)*s - splat(dmin)*m)`, two product terms),
there is a single product term, so the scale can in principle
be fused into one FMA accumulate:

    out_i = fma(dv * splat(ds_i), t_i.cast, out_i)

saving 1 of 3 f32 vector ops (mul, mul, add -> mul, fma; the
i32->f32 cvt stays). Question the row asks: is any such fusion
*exact* (bit-identical), and is it worth anything?

Variants probed (AVX2+FMA foreign C, 8 rows x 32 tokens,
B=12 blocks = ffn_down cols 3072/256, realistic magnitudes):

- A base: shipped association, dv reloaded per row as written
  in engine.rt.
- B hoist: dv loaded once per chunk, same association.
- C fma: `fma(dv*bcast(ds), (f32)t, out)` (fused scale).
- D reassoc: `out += dv * (bcast(ds) * (f32)t)`.
- E regacc: exact association, but f32 accumulator kept in
  registers across all B blocks (8-token sub-tile x 8 rows),
  out load/store once instead of per block. Same per-element
  add order as A => should be bit-identical; this is the only
  fusion here that removes work (11/12 of out RMW) without
  touching rounding. In rattle it would need loop restructure
  + register-pressure check (named-accumulator cliff class).

Exactness: memcmp vs A on realistic data plus adversarial
magnitudes (t up to +-1.3e8 near the |t| bound
16*127*16*32*127 ~= 1.32e8, ds/dv spanning 1e-6..1e2,
out up to 1e6); for non-exact variants count differing lanes
and max ulp distance. Speed: interleaved paired rounds,
`taskset -c 0` [VM t1], median paired ratio vs A; absolutes
labelled with loadavg (siblings contended).

Op-share model (why translation is gated separately): per
(8 rows, block, 32 tokens) the Q6 dot is 16 sub-blocks x 16 k
x 8 rows = 2048 vec32 i16 MACs; epilogue is 8 x (cvt + 2 mul
+ add) = 32 vec32 ops, ~1.6% of vec ops. C saves 8 of those
(~0.4% of Q6 matmat vec ops); Q6 is only part of prefill
(ffn_down-class tensors), so modelled prefill gain <0.2%
even if C wins big in isolation. E removes out RMW traffic
(8x32 f32 load+store per block) but no arithmetic.

## Hypotheses

Written before any s461 run. Speed [VM t1] paired medians.

- H1 exactness: B and E bit-identical to A on realistic +
  adversarial data (same ops/order per element). C and D are
  NOT exact: >1% of lanes differ on realistic data, max ulp
  <= 8 (single rounding change). Why: FMA keeps
  fl(dv*ds)*t unrounded before the add; reassociation rounds
  ds*t instead of dv*ds; neither identity holds in f32.
- H2 micro speed: C paired >= 1.10 vs A in isolation
  (3 -> 2 f32 ops on the epilogue ports, cvt + RMW remain);
  B within 0.98-1.02 (compiler already CSEs the dv reload);
  D within 0.98-1.02 (same op count); E >= 1.15 vs A
  (out RMW per block removed, L1-resident but load/store
  ports freed).
- H3 translation: no variant clears a 1.02 prefill gate.
  C/D are inexact anyway (would need a gen_sha-changing
  promotion decision from Jon, not an exact fusion); modelled
  gain <0.2% prefill from op share. E is exact but modelled
  <= ~1% of Q6 matmat and carries rattle codegen-cliff risk;
  verdict expected: do not integrate C/D, park E unless a
  quiet in-engine paired bench says otherwise.

## Hypotheses checked

Runs `run4.txt`/`run5.txt` [VM t1] `taskset -c 0`, loadavg
4.26/2.07/1.33 (siblings; steal spikes inflate round maxes,
medians/mins are the claim). Tile = 8 rows x 32 tokens x
B=12 blocks. Asm body per (block,row,8tok): A/B/D 2x vmulps
+ vaddps + vcvtdq2ps; C 1x vmulps + vfmadd + vcvtdq2ps.

| # | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| H1 | B,E exact; C,D >1% lanes differ, maxulp <=8 | B,E diff 0/25600 realistic + 0/25600 adversarial. C diff 56.0% realistic / 29.6% adversarial, maxabs 7.6e-6 realistic; D 52.3% / 36.4%, maxabs 1.1e-5 | exactness **held**; maxulp bound **failed as stated** (33932/30720 ulp) — ulp vs near-zero accumulated out after cancellation, abs diff is ~1e-5 on O(1) terms. C/D inexact, tiny |
| H2 | C >=1.10, B/D 0.98-1.02, E >=1.15 paired micro | median paired run4/run5: B 1.002/0.998, C 1.023/1.022, D 0.993/0.982, E 1.149/1.125; min ns A 184/180, C 181/176, E 161/160 | B/D **held**; C **failed** (1.02, epilogue is cvt+load/store-port bound, not mul-port bound; FMA latency eats the saved op); E **borderline** 1.13-1.15 |
| H3 | nothing clears 1.02 prefill; C/D inexact, E exact but small + cliff risk | epilogue tile 182 ns vs modelled Q6 matmat tile ~39 us at 20 Gelem/s (8x3072x32 elem) = ~0.5% share; C saves 2% of that, E 13% of that => <0.1% Q6 matmat, less of prefill | **held** |

Extra in-engine caveat found while modelling E: the micro
assumes t_i precomputed per block. Shipped loop order is
row-tile -> block -> token-chunk; E needs token-subtile
outer / block inner, so Q6 weight unpack (`wc`) would be
redone per 8-token sub-tile (4x) or cached for all blocks
(8 rows x 12 blocks x 256 i16 = 49 KiB). Either likely eats
the 13% epilogue-micro gain many times over at 0.5% share.

Verdict: **no integration.** Bias-free scale fusion into
FMA (C) is not exact (56% lanes differ, gen_sha would
change) and buys only 1.02x of a ~0.5%-share epilogue.
Reassociation (D) same class, no gain. dv hoist (B) exact,
no gain (already CSE'd). Register-accumulate (E) is the
only exact win in isolation but does not survive loop
restructure arithmetic. Close s461 as measured NO-GO;
revisit only if a profile shows epilogue/out-RMW share
>>1% of prefill (e.g. much larger T where out leaves L2).
