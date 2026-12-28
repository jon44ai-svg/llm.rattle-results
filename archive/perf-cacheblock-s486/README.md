# perf-cacheblock-s486 — cache-blocking loop order in shipped repacked decode matvec, exact (s486, 2026-12-28)

Foreign-C micro spike only; shipped `engine-v19-kvauto` and
candidate `engine-v19-kvauto-decode2` untouched, nothing
integrated, no promotion (Jon's call). Disjoint dir
`perf-cacheblock-s486/` on `quill/s486`. No downloads, no
VNNI, no Qwen 3.5/3.8/4. All numbers [VM t1], CPU-time
(`CLOCK_THREAD_CPUTIME_ID`, excludes steal/descheduling
under sibling load), `taskset -c 3`.

## Question / why this is not s139 or s483 again

Shipped decode matvec loop order (decode2 `engine.rt`
`matvec_nib64_q4` / `matvec_r32_q6`): row-group outer,
column-block inner — `for rg: for b:` — so every SoA field
array (Q4 u/scales/mins/d/dmin, Q6 c/scales/d) is read
strictly sequentially, the f32 row accumulator lives in
registers across `b`, and the activation blocks `acts[b]`
(nb=4 at cols=1024, nb=12 at cols=3072; ~1.1 / ~3.3 KiB)
are re-read from L1 for every rg.

Classic cache blocking would invert/panel that order to
keep one activation block (or a K panel) hot while sweeping
many row-groups:

- `rgpG` (G=2/4/8/16): `for panel of G rg: for b: for rg in
  panel:` — `acts[b]` is reused G times consecutively;
  per-rg f32 accumulators spill to an L1 scratch panel
  (G*256 B Q4 / G*128 B Q6) and are loaded/stored per
  (rg,b); weight chunks for fixed b are strided by
  `nb*8192` B (32 KiB at nb=4, 96 KiB at nb=12) between
  consecutive rg, and the 5 (Q4) / 3 (Q6) field streams
  each split into G interleaved streams.
- `kout`: `for b: for rg:` — the G=groups extreme;
  accumulator array for all rows (229 KiB at Q4 stream
  shape, 128 KiB at Q6 stream shape) is read-modify-written
  once per b, weight access strided as above.
- `base`: shipped order. `baseAA`: identical code on a
  second allocation (A/A placement/noise control).

Exactness by construction: for every row, blocks b are
still accumulated in ascending b order with the identical
per-b integer sums and f32 epilogue expression; only the
interleaving across rows changes, and accumulator
store/load through f32 scratch is exact. Output must be
bit-identical (memcmp), not merely close.

Not previously isolated on the shipped layout: s139
(`perf-cacheblock/`, DEAD-ENDS #4) swept row tiles on an
unpacked u8 VNNI matmat at T=64/128 plus a T=1 stream —
no repack fields, no meta streams, no accumulator spill,
VNNI op shape. s483 varied field *placement* (SoA vs
interleaved) and meta schedule at fixed rg-outer order.
This row varies loop-order blocking only, on the shipped
SoA repack (Q4 r64-nib 152 B/block, Q6 r32-i8 276 B/block)
with the shipped AVX2 op shape (widen to i16, `vpmullw`,
i16 acc halves, i32 epilogue; `-march=x86-64-v3`, no
VNNI/zmm), mirroring s483's kernel arithmetic.

## Micro design (`cacheblock.c`)

Synthetic deterministic weights in valid ranges (nibbles
0..15, scales/mins 0..63, Q6 c -32..31, scales i8, d/dmin
small f32), acts qs in [-127,127] with bsums — same data
recipe as s483. Variants per type: `base`, `baseAA`,
`rgp2`, `rgp4`, `rgp8`, `rgp16`, `kout`. One shared
per-(rg,b) block kernel; variants differ only in loop
order and accumulator residency.

Shapes: streaming primary — Q4 57344x1024 (34.9 MB
repacked, 28x attn_q class), Q6 32768x1024 (36.2 MB,
logits-slice class), both >> 16 MiB L3; resident
secondary — Q4 1024x3072 and Q6 1024x3072 (ffn_down
class, nb=12, 1.9 / 3.4 MB, L3-resident, L2-exceeding).
Exactness-only tail shapes: Q4 192x512 + 128x256,
Q6 96x512 (panel tails for G=2..16, nb=1/2), full
memcmp vs base plus scalar oracle on the timed shapes.
Exactness gate runs before timing; any mismatch aborts.

Timing: interleaved rounds with rotating/reversing variant
order, 31 paired rounds + 3 warmup, per-round CPU-time,
paired ratio vs `base` same round; median paired ratio is
the claim, absolutes labelled steal-affected. C-vs-Rattle
caveat: prices loop order under an AVX2 kernel of the
same op shape; transfer to the Rattle build needs an
engine-side paired bench before any adoption.

## Hypotheses (written before runs, rule 12)

Machine [VM t1], `taskset -c 3`, CPU-time, paired median
vs `base`, per run; ranges are per-run medians.

- H1 (exactness): every variant bit-identical (memcmp) to
  `base` for both types, timed + tail shapes, and scalar
  oracle matches `base` (bad=0). Why: per-row b order,
  integer sums and f32 epilogue unchanged; scratch
  accumulator round-trip is exact.
- H2 (rgp streaming): no rgp variant beats base; rgp2
  paired 0.85-1.00, rgp4 0.70-0.95, rgp8/rgp16 <= rgp4,
  both types. Why: there is no weight reuse to capture
  (read-once stream) and acts already fit L1 at nb=4, so
  blocking buys nothing and pays strided 8 KiB chunks
  (32 KiB stride), Gx field streams for the prefetcher,
  and accumulator load/store per (rg,b).
- H3 (kout streaming): worst or near-worst variant,
  paired 0.50-0.90 Q4 / 0.60-0.95 Q6. Why: H2's stride
  cost at maximum stream count plus a full accumulator
  array read-modify-write per b.
- H4 (resident nb=12): rgp variants closer to base than
  streaming, paired 0.90-1.02, still none > 1.02; kout
  0.75-1.00. Why: L3 residency softens stride/TLB cost
  and acts are larger (3.3 KiB), but acts still fit L1
  and weights are still read once per pass.
- H5 (A/A noise): baseAA/base paired median 0.94-1.06
  streaming, 0.97-1.03 resident. Why: CPU-time +
  same-round pairing cancels steal; residual is
  allocation placement / DRAM phase under sibling load.
  If H5 fails on a shape, effects <~5% there are
  inconclusive and only large effects are quotable.
- H6 (monotone in G, streaming): median rgp16 <= rgp2
  both types. Why: stream count and stride footprint
  grow with G while the (already-L1) activation reuse
  benefit is flat.
- Gate: cache blocking earns an engine-side candidate
  only if some variant's streaming paired median > 1.02
  in every run and beyond the A/A spread, both types or
  with a type-specific mechanism. Otherwise reject
  loop-order cache blocking for decode matvec, keep
  rg-outer sequential order, and reopen only for a
  different reuse structure (multi-token verify, larger
  acts) or cache hierarchy — the DEAD-ENDS #4 condition,
  now tested on the shipped repack.

## Results [VM t1] (`run.txt`, 3 runs)

Loadavg 1m 1.2-4.5 across runs (wave19 siblings); CPU-time,
31 paired rounds/run, rotating/reversing order. Exactness:
every variant bit-identical (memcmp) to `base`, both types,
timed + tail shapes, before and after timing; scalar oracle
bad=0; TOTAL_BAD=0 all runs. No `vpdpbusd`/zmm in
disassembly (`-march=x86-64-v3 -ffp-contract=off`). Base
absolutes match s483's soa (Q4 stream 25.2-26.2 vs 25.4
Gelem/s there; Q6 stream 15.9-17.5 vs 15.7), so the
baseline kernel is in family; absolutes still
steal-affected, paired ratios are the claim.

Paired median ratios vs `base` (range over 3 runs):

| variant | Q4 stream 57344x1024 | Q6 stream 32768x1024 | Q4 down 1024x3072 | Q6 down 1024x3072 |
|---|---:|---:|---:|---:|
| baseAA (A/A) | 0.96-1.06 | 0.99-1.08 | 0.98-1.00 | 0.96-0.99 |
| rgp2 | 0.74-0.76 | 0.73-0.76 | 0.95-0.97 | 0.91-0.98 |
| rgp4 | 0.52-0.56 | 0.57-0.59 | 0.91-0.94 | 0.89-0.94 |
| rgp8 | 0.48-0.50 | 0.44-0.47 | 0.92-0.95 | 0.84-0.94 |
| rgp16 | 0.47-0.50 | 0.41-0.45 | 0.92-0.95 | 0.80-0.87 |
| kout | 0.40-0.44 | 0.38-0.40 | 0.91-0.95 | 0.84-0.87 |

## Hypotheses checked

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 exact | memcmp identical + oracle 0 | exact_all=1, oracle_bad=0, exact_after_timing=1, all runs/shapes | held | loop-order changes are exactness-safe; rejection below is purely perf |
| H2 rgp streaming 0.85-1.00 / 0.70-0.95 / <=rgp4 | rgp2 0.73-0.76, rgp4 0.52-0.59, rgp8/16 0.41-0.50 | direction held, magnitude **failed downward** (~2x worse than predicted) | even G=2 costs ~25% streaming; no panel width is viable |
| H3 kout 0.50-0.90 Q4 / 0.60-0.95 Q6, worst | Q4 0.40-0.44, Q6 0.38-0.40, worst every run | direction held, magnitude **failed downward** | b-outer is catastrophic streaming, not merely bad |
| H4 resident rgp 0.90-1.02, kout 0.75-1.00 | rgp 0.80-0.98 (Q6 rgp16 0.80-0.87 below range), kout 0.84-0.95 | mostly held; Q6 large-G below range | residency softens but never flips the sign; no resident-only adoption case |
| H5 A/A 0.94-1.06 stream / 0.97-1.03 resident | stream 0.96-1.08, resident 0.96-1.00 | ~held (2 of 12 cells marginally outside) | streaming effects (-25%..-60%) are far beyond A/A; quotable despite sibling load |
| H6 rgp16 <= rgp2 streaming | 0.41-0.50 vs 0.73-0.76, both types, all runs | held | degradation grows with G as stream count grows |

Net: **cache-blocking loop order is rejected for decode
matvec on the shipped repack** — exact, but every blocked
form loses everywhere, streaming by 25% (rgp2) to ~60%
(kout), resident by 2-20%. The gate (>1.02 streaming
beyond A/A) is failed by a wide margin; keep shipped
rg-outer/b-inner sequential order. Mechanism, consistent
with s483's interleaved-layout collapse: the shipped order
gives the hardware prefetcher 3-5 clean sequential field
streams; any rg-panel/K-outer order strides 8 KiB chunks
by `nb*8192` B and multiplies concurrent streams by G,
and there is no reuse to compensate (weights read once,
acts already L1-resident at nb=4/12). This closes the
DEAD-ENDS #4 reopen condition for the current hierarchy/
layout in its loop-order form (s139's VNNI-unpacked null
now has a shipped-layout counterpart, with a large
negative instead of a null). Reopen only if the reuse
structure changes — multi-token verify sharing weights
across tokens, or activation blocks too large for L1 —
not by re-sweeping G. No engine change, no promotion
question arises.
