# perf-q5k-prefill-s439 — Q5_K prefill matmat kernel (s439)

Row s439: "Q5_K prefill matmat kernel", synthetic only, no
downloads. Gate: exact output + Gelem/s paired [VM t1],
hypotheses first (CLAUDE rule 12). Disjoint dir
`perf-q5k-prefill-s439/` only; no .kanban/STATUS edits, no
shipped-engine promotion, no VNNI. Base: `kernels-q5k/` (s437)
dequant / q8 quantize / AVX2 matvec, linked read-only from
`../kernels-q5k/q5k.c`; nothing in that dir is modified.

## Why / design

s437 restored Q5_K decode matvec: AVX2 q8 path 9.73–10.13
Gelem/s cache-resident [VM t1], ~55–60% of the ggml packed bar,
bounded (per its write-up) by unpack + 8 horizontal reduces per
256-block. Prefill is matmat: W[rows x cols] Q5_K against
T tokens. Repeating the decode matvec per token re-unpacks every
weight block T times and re-does 8 h-reduces per block per token.

Candidate `q5k_matmat_q8` (this dir): token-tile matmat over
q8-quantized activations (same per-256-block quantize as s437,
`q5k_quantize_act`, once per token, not timed):

- Loop: row -> block b -> sub-block j -> token tile. The 32-byte
  unpacked `u` vector (nibbles | qh<<4) is built once per
  (row, block, sub-block) and reused for every token in the tile.
- Per token, exact integer `S = sum_j sc_j * sum(u*q)` is
  accumulated as an epi32 vector (`vpmaddubsw` + `vpmaddwd` +
  `vpmulld` by broadcast `sc_j`, added into a per-token vector
  accumulator), so there is ONE horizontal reduce per block per
  token instead of 8. Integer S is exact under any grouping
  (|S| <= 63*8*32*31*127 ~= 63.5M, lane partials far inside i32),
  so this cannot change results.
- Epilogue per (token, row, block), in ascending b order, is the
  identical f32 expression as s437 matvec:
  `acc += d_q8[b] * (d*S - dmin*M)`, `M = sum_j mn_j*sub_sums_j`.
  Therefore output must be **bit-identical** to T repetitions of
  `q5k_matvec_q8` — that memcmp is the exactness gate, stronger
  than an error tolerance.
- Token tiles 1 / 4 / 8 / 16 (compile-time tile, unrolled).
  Tile 1 isolates the h-reduce elimination (no unpack reuse);
  tiles 4/8/16 add unpack + weight-load reuse. Tile 16 needs 16
  epi32 vector accumulators + temps > 16 ymm registers, so it
  should spill and lose to tile 8.
- AVX2 only (no VNNI, per fence; also matches the s437 baseline
  path for a clean paired ratio even though this VM has AVX-512).

Variants benched, interleaved per round, `taskset -c 0` [VM t1],
median Gelem/s (elem = rows*cols*T) and median paired ratio vs
baseline per round:

- `base`: T x `q5k_matvec_q8` (s437 AVX2 dispatch), decode-style.
- `tile1`, `tile4`, `tile8`, `tile16`: candidate at each tile.

Shapes (synthetic LCG blocks/activations, deterministic):
main rows=1024 cols=1024 T=128 (W ~0.69 MiB, acts 128 KiB);
wide rows=3072 cols=1024 T=128 (W ~2.1 MiB);
small-T rows=1024 cols=1024 T=32.
Exactness checked on all shapes plus an odd shape
(rows=37, cols=512, T=13, tile not dividing T) before timing;
any memcmp failure aborts the bench (no timing of wrong code).
Also a small-shape RMS check vs the s437 f32 dequant matvec to
confirm the q8 error class is unchanged (~0.2%).

## Hypotheses

Written and committed before any experiment ran. All speed
numbers [VM t1], single thread pinned `taskset -c 0`, paired
same-round ratios are the claim (shared VM, siblings may contend;
absolutes labelled with loadavg).

1. Exactness: every tile (1/4/8/16) is bit-identical (memcmp)
   to T repetitions of s437 `q5k_matvec_q8` on all shapes incl.
   T=13 odd shape, because S/M are exact integers and the f32
   epilogue order/expression per (token,row) is unchanged.
   Any mismatch = bug in tile indexing or epilogue, not rounding.
2. Main shape speed: `tile8` paired ratio vs `base` >= 1.5
   [VM t1], expected 1.8–3.5x, absolute ~18–35 Gelem/s if
   uncontended (base ~9.7 Gelem/s in s437). Why: unpack built
   once per 8 tokens instead of 8x, weight bytes loaded once
   per tile, and 1 h-reduce per block-token instead of 8; the
   remaining per-token work is load q + maddubs + maddwd +
   mulld + add per 32 elements. Risk: act loads / mulld
   throughput / store scatter bound it nearer 1.5x.
3. Tile curve: `tile8` >= `tile4` by >= 1.05x paired (more
   unpack reuse, accumulators still register-resident);
   `tile16` <= `tile8` (ratio 0.7–1.0) because 16 vector
   accumulators + u/q temps exceed 16 ymm registers and spill.
4. Attribution: `tile1` (h-reduce elimination only, unpack still
   per token) beats `base` by >= 1.2x paired but stays below
   `tile8` — i.e. both effects are real, neither alone explains
   the tile8 result. If tile1 ~= tile8, unpack reuse is worth
   nothing and the simpler kernel wins; if tile1 ~= base, the
   s437 "h-reduce bound" belief was wrong.
5. Shape robustness: wide shape (3072x1024, T=128) tile8 paired
   ratio within +/-25% of main shape (acts still L2-resident,
   W streamed once per tile either way); small-T (T=32) tile8
   ratio no worse than 0.8x the main-shape ratio (16 tiles of 8
   still amortize unpack; only tail/loop overheads grow).
6. q8 error class unchanged: RMS relative error vs f32 dequant
   matvec < 1% on the small shape (same quantizer as s437,
   measured 0.0019–0.0044 there); exactness vs base (H1) already
   implies this, so H6 is a sanity cross-check of the harness.

## Results

Run: `bash build.sh && taskset -c 0 ./bench_q5k_matmat`
(gcc 13.3, AMD EPYC 9D64 VM, loadavg 0.5–0.9; three runs,
`run1.txt`–`run3.txt`). Disassembly: `vpmaddubsw` present,
`vpdpbusd` count 0 (no VNNI). Activation q8 quantisation once
per token, not timed (same convention as s437). Absolutes move
under shared-VM steal (run2 wide absolutes halved for every
variant); paired same-round ratios are stable and are the claim.

Exactness: tiles 1/4/8/16 memcmp-identical to T x s437
`q5k_matvec_q8` on all four shapes (odd 37x512 T=13, main,
wide, small-T), all three runs. RMS rel err vs f32 dequant
matvec 0.004263 (64x1024 T=8).

Speed [VM t1], median Gelem/s (elem = rows*cols*T) and median
paired ratio vs base, three runs:

| shape | base | tile1 | tile4 | tile8 | tile16 |
|---|---|---|---|---|---|
| main 1024x1024 T=128 | 9.98/9.74/9.79 | 1.32/1.51/1.52x | 2.32/2.28/2.37x | **2.35/2.39/2.36x** (23.96/23.52/23.65) | 2.33/2.35/2.34x |
| wide 3072x1024 T=128 | 9.94/4.98/9.57 | 1.51/1.50/1.47x | 2.31/2.29/2.20x | **2.34/2.34/2.35x** (23.28/11.76/22.87) | 2.35/2.27/2.37x |
| smallT 1024x1024 T=32 | 10.15/9.94/10.01 | 1.48/1.50/1.50x | 2.28/2.28/2.27x | **2.29/2.38/2.31x** (23.49/23.45/23.05) | 2.34/2.33/2.32x |

(Run1 main tile1 absolute median 8.77 Gelem/s is a contention
artifact — its paired ratio 1.32 and runs 2–3 absolutes ~14.9
show the epoch hit tile1's rounds; likewise run2 wide.)

Attribution: h-reduce elimination alone (tile1) = ~1.50x;
unpack/weight reuse on top (tile8/tile1) = a further ~1.56x;
combined ~2.36x vs repeating the decode matvec. Tile curve is
flat from 4: tile8/tile4 paired-ratio-of-ratios 1.01/1.05/1.00
(main), tile16 ~= tile8 within +/-2% everywhere — no spill
cliff, suggesting the kernel is bound by the per-token
load+maddubs+maddwd+mulld chain, not accumulator residency.
Recommended tile if integrated (Jon's call, not done here):
8 (matches prefill token blocking elsewhere, no downside vs 4;
16 buys nothing). No ggml Q5_K matmat number was measured, so
no ggml-ratio claim; 23.6 Gelem/s is per token-element with
weights reused across the tile, not a packed-GB/s figure.

## Hypotheses checked

| # | predicted | measured [VM t1] | verdict |
|---|---|---|---|
| 1 | all tiles bit-identical to T x matvec, all shapes | memcmp identical, 4 shapes x 4 tiles x 3 runs | held |
| 2 | tile8 main paired >= 1.5, exp. 1.8–3.5x, ~18–35 Gelem/s | 2.35/2.39/2.36x, 23.5–24.0 Gelem/s | held, mid-range |
| 3 | tile8 >= tile4 by >= 1.05x; tile16/tile8 0.7–1.0 | tile8/tile4 ~1.00–1.05 (main); tile16/tile8 0.97–1.02 all shapes | **failed** on tile8>tile4 margin (reuse saturates at tile4); tile16 no-cliff — spill cost hidden, bound is the dot chain not registers |
| 4 | tile1 >= 1.2x and < tile8 | tile1 1.47–1.52x paired (run1 main 1.32 contended), tile8 2.35x | held; both effects real, roughly equal shares (~1.50x x ~1.56x) |
| 5 | wide tile8 ratio within +/-25% of main; smallT >= 0.8x main ratio | wide 2.34–2.35x vs main 2.35–2.39x; smallT 2.29–2.38x | held, ratios shape-stable |
| 6 | RMS rel err vs f32 < 1% | 0.004263 | held |

Belief updates: (a) Q5_K prefill matmat is not a risk area —
exact token-tile kernel at ~2.36x the decode-repeat baseline,
~23.6 Gelem/s [VM t1], ready to wire behind type-13 dispatch
when Jon promotes Q5_K into the shipped engine and a real
Q5_K_M file is authorised for the end-to-end gate;
(b) token-tile width beyond 4 is free but worthless here —
future Q5_K work should attack the per-token dot chain
(act layout / row tiling), not tile width or unpack.
