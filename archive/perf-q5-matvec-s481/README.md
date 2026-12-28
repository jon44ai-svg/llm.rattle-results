# perf-q5-matvec-s481 — Q5_K matvec engine candidate (s481)

Row s481: "Kernel Q5_K matvec engine candidate". Synthetic exact
only, no downloads, no shipped-engine promotion (Jon's call), no
VNNI. Disjoint dir `perf-q5-matvec-s481/` only; base
`../kernels-q5k/q5k.c` (s437) linked read-only, nothing outside
this dir modified.

## Why / design

s437 restored Q5_K decode matvec: AVX2 q8 path 9.73–10.13
Gelem/s cache-resident [VM t1] (~6.7–7.0 GB/s packed-equiv,
55–60% of the ggml ~11.4 GB/s bar in CLAUDE.md), bounded by
unpack + **8 horizontal reduces per 256-block** (one per
sub-block in `block_s_avx2`). s439 then showed, in the prefill
matmat, that eliminating those reduces alone (tile1: vector S
accumulator, one h-reduce per block) is worth **1.50x paired**,
with unpack/weight reuse across tokens worth a further ~1.56x.
Decode matvec cannot reuse weights across tokens, but it can
take the first effect, and it can interleave rows to share
activation loads and add instruction-level parallelism /
outstanding weight loads.

Candidate `q5k_matvec_cand` (this dir), AVX2 only, variants
`r1` / `r2` / `r4` = 1/2/4 rows interleaved per pass:

- Per (row, block): exact integer S accumulated as an epi32
  vector over the 8 sub-blocks (`vpmaddubsw` + `vpmaddwd` +
  `vpmulld` by broadcast `sc_j`), **one** h-reduce per block.
  |S| <= 63*8*32*31*127 ~= 63.5M, lane partials far inside i32,
  so grouping cannot change S.
- Row interleave: the q activation vector for sub-block j is
  loaded once and dotted against each interleaved row's unpacked
  u; each row keeps its own svec accumulator. Tail rows
  (rows % R != 0) fall through to the r1 path.
- Epilogue per (row, block), ascending b, identical f32
  expression to s437: `acc += d_q8[b] * (d*S - dmin*M)`,
  `M = sum_j mn_j*sub_sums_j`. Build `-ffp-contract=off`.
  Therefore output must be **bit-identical** (memcmp) to
  `q5k_matvec_q8` — that is the exactness gate, not a tolerance.
- No-AVX2 fallback: s437 scalar path (exact, slow), no silent
  wrong path. Activation q8 quantisation once per token, not
  timed (s437/s439 convention).

Variants benched interleaved per round, `taskset -c 0` [VM t1],
median Gelem/s + median paired same-round ratio vs base
(shared VM, siblings contend; absolutes labelled with loadavg,
paired ratios are the claim):

- `base`: s437 `q5k_matvec_q8` AVX2 dispatch.
- `r1`, `r2`, `r4`: candidate row-interleave widths.

Shapes (synthetic LCG blocks/activations, deterministic):
cache 2048x1024 (~1.4 MiB packed, s437 shape);
stream 65536x1024 (~44 MiB packed, s437 shape);
engine gate/up-like 3072x1024 and down-like 1024x3072
(Qwen3-0.6B hidden 1024 / intermediate 3072 decode shapes).
Exactness on all bench shapes plus odd shapes (37x512, 1x256,
3x768, 5x1024, 7x256 — tails for r2/r4) before timing; any
memcmp failure aborts. Small-shape RMS vs s437 f32 dequant
matvec as harness sanity (~0.2% class expected).

## Hypotheses

Written and committed before any experiment ran (CLAUDE rule 12).
All speed numbers [VM t1], single thread pinned `taskset -c 0`.

1. Exactness: r1/r2/r4 are bit-identical (memcmp) to s437
   `q5k_matvec_q8` on every shape incl. odd/tail shapes, because
   S/M are exact integers under any grouping and the f32
   epilogue order/expression per row is unchanged. Any mismatch
   = indexing/tail bug, not rounding.
2. r1 speed, cache 2048x1024 [VM t1]: paired ratio vs base
   >= 1.25, expected 1.3–1.6x (absolute ~12.5–15.5 Gelem/s if
   base repeats its s437 ~9.7). Why: s439 tile1 (same
   h-reduce elimination, matmat loop) measured 1.47–1.52x
   paired; decode r1 additionally pays the per-block epilogue
   at the same rate as base, so slightly less headroom.
3. Row-interleave curve, cache [VM t1]: r2/r1 paired >= 1.03
   (shared q loads + ILP across two svec chains); r4/r2 within
   0.95–1.10 (4 svec + 4 u temps still register-resident, but
   the per-row unpack chain is unchanged, so gains saturate —
   same saturation s439 saw past tile4).
4. Streaming 65536x1024 [VM t1]: best variant's paired ratio
   vs base >= 0.85x its cache ratio, and best absolute
   8–11 GB/s packed-equiv (0.6875 B/elem) — approaching but
   not clearly beating the ggml ~11.4 GB/s bar without repack;
   row interleave's extra outstanding loads should help here
   at least as much as in cache if DRAM latency, not bandwidth,
   is the stream limiter at ~7 GB/s base.
5. Engine shapes [VM t1]: best-variant paired ratio on
   3072x1024 and 1024x3072 within +/-20% of the cache-shape
   ratio (same kernel, only nb/rows change; 1024x3072 has
   nb=12 so epilogue amortises identically per block).
6. q8 error class unchanged: RMS relative error vs f32 dequant
   matvec < 1% on the small shape (H1 already implies it;
   sanity cross-check of the harness, s437 measured
   0.0019–0.0044).

## Results

Run: `bash build.sh && taskset -c 0 ./bench_q5_matvec`
(gcc 13.3, AMD EPYC 9D64 VM, loadavg ~3.6–6.3 — sibling workers
contending; variants interleaved + order-rotated per round,
11 rounds, median + median paired same-round ratio).
Raw: `run1.txt`–`run4.txt`. Disassembly: `vpmaddubsw` present,
`vpdpbusd` count 0 (no VNNI). Activation quantisation not timed.

Exactness: r1/r2/r4 memcmp-identical to s437 `q5k_matvec_q8`
on all 10 shapes (6 odd/tail + 4 bench) in all 4 runs.
RMS rel err vs f32 dequant matvec 0.002907 (64x1024).

Implementation iteration (disclosed): run1 used a rolled
sub-block loop (variable shift-count vector per j); r2/r4
spilled ymm state (12/30 stack vmovs in disassembly) and ran
slower than base. Runs 2–4 use literal-j unrolled `JSTEP`
(immediate shifts/offsets); r1 has 0 stack vmovs, r2/r4 still
spill (10/52). Numbers below are runs 2–4 unless noted;
run1 r1 ratios agree (cache 1.4144x, stream 1.4324x).

Speed [VM t1], median Gelem/s and median paired ratio vs base,
runs 2/3/4:

| shape | base | r1 | r2 | r4 |
|---|---|---|---|---|
| cache 2048x1024 | 9.97/9.94/7.54 | **1.44/1.42/1.46x** (14.24/13.83/10.48) | 0.76/0.75/0.61x | 1.17/1.14/1.13x |
| gateup 3072x1024 | 9.74/10.11/9.98 | **1.46/1.41/1.41x** (14.03/14.37/13.89) | 0.79/0.75/0.55x | 1.16/1.14/0.89x |
| down 1024x3072 | 10.17/10.10/9.95 | **1.47/1.48/1.48x** (14.92/14.97/14.30) | 0.74/0.74/0.64x | 1.22/1.20/1.22x |
| stream 65536x1024 | 10.02/2.10/1.83 | **1.43x** run2 (14.30); run3/4 paired 6.66/6.60x NOT claimed (see below) | 0.59x run2 | 0.65x run2 |

Stream contamination, runs 3–4: base/r2/r4 absolutes collapsed
to 1.2–1.4 GB/s packed while r1 stayed 9.3–9.6 GB/s, producing
a spurious ~6.6x paired ratio. Runs 1–2 (sane absolutes for
every variant) both give r1 stream 1.43x at 9.67/9.83 GB/s
packed — that is the stream claim; the run3/4 stream ratios
are discarded as contention artifacts, not kernel effects.
Cache/engine absolutes also dip in run4 (base cache 7.54) but
paired ratios stay in family, which is why paired is the claim.

Verdict: **r1 is the engine candidate** — single-row,
one-h-reduce-per-block, bit-identical, 1.41–1.48x paired vs
s437 across cache/engine shapes [VM t1], ~14–15 Gelem/s
(~9.6–10.3 GB/s packed-equiv, ~85–90% of the ggml ~11.4 GB/s
bar, up from s437's 55–60%). Row interleave (r2/r4) is
rejected: register spills at R>=2 (2+ svec + 2+ qh + unpack
temps > 16 ymm) and, in sane-absolute runs, stream collapse
(r2 0.59x, r4 0.65x vs base in run2) — interleaved weight
streams 704 B apart hurt more than shared q loads help.
Next step if promoted (Jon's call, not done here): wire r1
behind type-13 dispatch in the shipped engine, gate on a real
Q5_K_M file when a download is authorised; remaining gap to
ggml is unpack/dot chain, same class as Q4_K/Q6_K (repack).

## Hypotheses checked

| # | predicted | measured [VM t1] | verdict |
|---|---|---|---|
| 1 | r1/r2/r4 bit-identical, all shapes | memcmp identical, 10 shapes x 3 widths x 4 runs | held |
| 2 | r1 cache paired >= 1.25, exp. 1.3–1.6x, ~12.5–15.5 Gelem/s | 1.42–1.46x runs2–4 (1.41 run1), 13.8–14.2 Gelem/s sane runs | held, mid-range; matches s439 tile1 attribution |
| 3 | r2/r1 >= 1.03; r4/r2 0.95–1.10 | r2/r1 ~0.52 cache; r4/r2 ~1.5 | **failed** — row interleave loses: ymm spills at R>=2 + interleaved weight streams; shared-q/ILP belief wrong for this kernel shape |
| 4 | best stream ratio >= 0.85x cache ratio; best 8–11 GB/s packed | r1 stream 1.43x (runs1–2) vs cache 1.42–1.44x; 9.67–9.83 GB/s | held on sane-absolute runs; run3/4 stream discarded as contention (base collapsed to ~1.3 GB/s, spurious 6.6x not claimed) |
| 5 | engine-shape ratios within +/-20% of cache | gateup 1.41–1.46x, down 1.47–1.48x vs cache 1.42–1.46x | held |
| 6 | RMS rel err vs f32 < 1% | 0.002907 | held |

Belief updates: (a) Q5_K decode matvec candidate is r1
(h-reduce elimination only) at ~1.44x s437, bit-identical,
~85–90% of ggml packed bar without repack/VNNI — ready to wire
behind type-13 dispatch on Jon's promotion + authorised
Q5_K_M end-to-end gate; (b) row interleave is a dead end for
Q5_K matvec in AVX2 (register file too small for 2 unpack
chains; stream pattern worse) — do not retry R>=2 without
repack; (c) stream-shape paired ratios on this shared VM can
be contaminated asymmetrically (one variant immune) — sane-
absolute cross-check per variant is mandatory before claiming
a stream ratio.
