# perf-kvread-s506 — KV read bandwidth profile (s506, 2026-12-28)

Disjoint dir on `quill/s506`; shipped `engine-v19-kvauto` and
candidates untouched, no promotion (Jon's call), no downloads,
no foreign-C VNNI, no Qwen 3.5/3.8/4, no .kanban/STATUS edits
from this worker. Foreign-C micro spike only (s474/s498
precedent), mirroring shipped engine form. All numbers
[VM t1], `taskset -c 1`, CPU-time
(`CLOCK_THREAD_CPUTIME_ID`); sibling wave load is high
(loadavg1 8.7 at write time), so paired same-round ratios
are the claim and absolute GB/s is steal/contention-affected.

## Question / audit

s474 priced pair-share and absolutes (attn pairfused
1.51 ms/token ctx128 f32, 33.6-34.8 ctx4096 f16,
64.3-64.9 ctx8192 f16 [VM t1]); s498 priced online/block
fusion (parked, spill-bound); s451 priced f16 widening
loads in isolation (streaming shift-trick 1.51x f32 elems/s,
F16C 2.26x, resident shift 0.42x). None decomposed the
shipped KV read itself: what effective GB/s does decode
attention actually pull from KV, how far is that from a
pure sequential stream over the same bytes/footprint, and
which phase (K dot / scalar softmax exp / V accumulate)
or conversion (shipped `kv16_load` shift trick vs F16C
`cvtph`, which s474/s498 micros used instead of the
shipped trick) caps it, per ctx/dtype. That decides where
long-ctx headroom lives: fewer KV bytes (q8/sparse),
cheaper widening (F16C intrinsic row), cheaper softmax,
or nothing (already at stream ceiling).

Shipped form audited (`engine-v19-kvauto/engine.rt`):
KV `[L][NKV=8][cap][D=128]`, K and V separate allocations;
decode pair (`attn_decode_pair` :2920 f32,
`attn_decode_pair_f16` :3559): per KV head, GQA pair
shares each K/V load; 3 phases — K dots (4-acc, 16-lane)
-> scores, scalar exp -> probs/denom, weighted V
(8-acc, fused divide splat). f16 widening is `kv16_load`
(:235): branchless shift trick + inf/NaN select guard,
~10 vector ops per 16 elems, NOT F16C. `--kv auto` picks
f16 at cap>=4096 (:7293). KV bytes read per decode token
(pair-shared, K+V, 28 layers): ctx128 f32 29.4 MB,
ctx512 f32 117 MB, ctx2048 f32 470 MB / f16 235 MB,
ctx4096 f32 940 MB / f16 470 MB, ctx8192 f16 940 MB.
Implied effective GB/s from s474 absolutes: ~19.5
(ctx128 f32), ~13.5-14.0 (ctx4096 f16), ~14.5-14.6
(ctx8192 f16) — vs s118 DRAM triad 38.10 GB/s [VM t1]
quiet sequential. Gap is the profile target; contention
in s474 absolutes is part of it, hence same-round stream
ceiling here.

## Micro design (kvread.c)

One layer-equivalent per iteration (nq16 nkv8 d128,
scale 1/sqrt(128)), KV `[nkv][ctx][d]` as engine, K/V
separate. Arms, all no-FMA (`-ffp-contract=off`, explicit
mul+add, `__m512` 16-lane = engine `Simd<f32,16>` width,
same 4-acc dot / 8-acc V association as engine):

- `stream` S: pure sequential read-sum (8 acc) over a
  buffer of exactly one layer's KV bytes (K+V), same
  dtype widening as the config (f32 plain / f16 shipped
  shift trick). The read ceiling for that footprint.
- `streamcvt` (f16 only): S with F16C `cvtph` widening.
- `kdot` K: shipped K phase only (pair dots -> scores).
- `softmax` X: scalar exp/denom over 16 heads x ctx
  precomputed scores (no KV bytes; phase cost only).
- `vpair` V: shipped V phase only (precomputed probs).
- `full` F: shipped 3-phase pairfused (f16 = shift trick,
  the true shipped form s474/s498 did not mirror).
- `fullcvt` (f16 only): F with `cvtph` (diagnostic: what
  an F16C intrinsic in Rattle would buy, exactness same).
- `fullAA` A: F again (A/A noise control).

Configs cold (rotating buffers, ~64 MiB footprint, engine
streams ~372 MiB weights/token between layers so per-layer
KV is not L2-hot): f32 ctx128/512/2048/4096, f16 ctx
2048/4096/8192. Plus hot (single buffer reused) full+stream
at f32 ctx512 and f16 ctx4096 to price residency.
15 rounds, arm order rotated, paired per-round ratios,
2 runs. Derived per config: effective GB/s per arm
(KV bytes / layer time; softmax excluded), phase shares
K/X/V as fraction of F, additivity (K+X+V)/F, F/S and
fullcvt/F paired speedups, ms/token (28x layer).

Exactness gates: (a) shift-trick vs `cvtph` over all
65536 f16 patterns: bit-identical for finite+inf; NaN
payload differences counted/reported, not gated (engine
guards finite KV); (b) kdot scores == full scores and
vpair output == full attn bit-identical per config
(same op order by construction); (c) full vs fullcvt
bit-identical attn (finite inputs); (d) full vs fullAA
bit-identical. Any failure is a bug candidate, reported.

Gate/verdict sought (profile, no integration claim): name
the binding constraint per regime with paired evidence —
stream-bound (F/S >= 0.85), convert-bound (fullcvt/F
>= 1.05 in both runs at f16 ctx>=4096 => F16C intrinsic
row is worth filing), softmax-bound (X/F >= 0.25 at some
config => exp row reopens despite perf-attention-next
polyexp null), or dot/V-flop-bound (K+V dominate and
F/S < 0.85 with fullcvt/F ~1). No promotion from this row.

## Hypotheses

Written and committed before any s506 build/run (Jon
rule 12). [VM t1] CPU-time, paired medians, loadavg1 ~8.7
at write time (siblings); absolutes predicted wide.

- H1 exactness: shift vs cvtph bit-identical on all
  63,490 finite+inf patterns; NaN patterns (2046) may
  differ in payload (counted). kdot==full scores,
  vpair==full attn, full==fullcvt, full==fullAA
  bit-identical at every config. Why: same op order;
  widening is exact for finite f16 (s451 H1).
- H2 stream ceiling [VM t1]: cold S effective GB/s
  f32 12-30 (s118 triad 38.1 quiet, s451 stream f32
  ~12.4 contended AVX2; 16-lane + contention here);
  f16 shift S GB/s = 0.65-0.90x f32 S at same ctx
  (halved bytes, ~10 ops/16 elems; s451 elems ratio
  1.51x => GB/s ratio ~0.75); streamcvt/S paired
  speedup 1.25-1.60 (s451 cvtph/shift elems 2.26/1.51
  = 1.50 streaming). Why: widening op count, not bytes,
  caps f16 stream below f32 GB/s.
- H3 full vs stream [VM t1]: F/S paired ratio (time)
  i.e. F effective GB/s as fraction of S: ctx128 f32
  0.55-0.85, ctx512 f32 0.65-0.90, ctx2048/4096 f32
  0.70-0.95, f16 ctx4096/8192 0.75-1.00. Why: F adds
  dot/V flops (2 mul+add per KV elem pair-shared),
  horizontal reduces per (s,head), and scalar exp on
  top of the same bytes; small ctx adds fixed overhead
  and exp share. F is NOT stream-bound at small ctx;
  long-ctx f16 approaches the (convert-capped) stream.
- H4 phase shares [VM t1]: X/F (softmax) ctx128 f32
  0.15-0.40, falling to 0.05-0.20 at ctx8192 f16
  (exp count 16*ctx/layer grows with ctx but KV bytes
  per exp grow too: 512 B f32 / 256 B f16 per exp);
  K/F and V/F each 0.25-0.45 at ctx>=2048, V >= K - 0.05
  (V has 16 acc updates + 2 divides/s vs K 16 mul-add +
  2 reduces/s; roughly symmetric). Additivity
  (K+X+V)/F 0.90-1.10 (phases measured on same cold
  footprint; F reuses scores/probs in cache, K/V arms
  pay cold q/probs reload — small interaction).
- H5 convert cost in situ [VM t1]: fullcvt/F paired
  speedup f16 ctx2048 1.03-1.12, ctx4096 1.04-1.15,
  ctx8192 1.04-1.15 — smaller than streamcvt/S (H2)
  because dot/V flops + exp dilute widening, but above
  the 1.05 candidate line at long ctx. Why: s474/s498
  f16 absolutes (cvtph micros) vs shipped shift form
  have never been compared; s451 resident shift 0.42x
  warns the trick is expensive when bytes are cached,
  streaming 1.51x elems says it still beats f32.
- H6 hot vs cold [VM t1]: hot F speedup vs cold F
  ctx512 f32 1.10-1.60 (layer KV 4 MiB, L3-resident
  hot; cold rotating 64 MiB), ctx4096 f16 1.05-1.40
  (layer KV 16 MiB vs 16 MiB L3, borderline). Hot S
  speedup >= hot F speedup - 0.05. Why: engine reality
  is cold (weights stream between layers), so hot is a
  bound on what KV residency/pinning could ever buy,
  not an available gain.
- H7 absolutes [VM t1]: F ms/token (28x) ctx128 f32
  1.4-2.4 (s474 1.51-1.53, s498 1.649), ctx4096 f16
  30-48 (s474 33.6-34.8), ctx8192 f16 58-92 (s474
  64.3-64.9; shift trick slower than their cvtph, plus
  sibling contention). Effective F GB/s ctx8192 f16
  10-16. Paired ratios are the claim if absolutes miss.
- H8 noise [VM t1]: fullAA/full paired median
  0.98-1.02 per config in at least one run; per-round
  range may exceed +-5% under sibling load. Effects
  inside AA deviation are inconclusive, not wins.

## Addendum hypotheses (guardless widening)

Written after run1/run2 above (`run.txt` first version) and
before any guardless build/run. Run1/2 showed fullcvt/F
~1.83-1.94 paired [VM t1] — far above H5 — so the shipped
guard is the dominant f16 cost. s451's shift trick had no
inf/NaN guard (5 ops/8 elems AVX2); shipped `kv16_load`
adds the s277 select guard (~13 vec ops/16 elems here).
This addendum prices dropping the guard (finite-only
trick, 7 ops/16) as `streamguardless`/`fullguardless`
f16 arms, same protocol/configs. Guardless is NOT
semantics-preserving for inf/NaN KV (maps them to
~65536-98304 finite); it is only a candidate under a
finite-KV invariant (write-side saturate/check), which
this row does not implement or claim.

- H9 exactness: guardless == cvtph bit-identical on all
  63,488 finite patterns; inf (2) and NaN (2046) patterns
  differ (counted). fullguardless == full bit-identical
  attn on finite inputs at every f16 config.
- H10 speed [VM t1]: fullguardless/F paired speedup
  1.25-1.60 at f16 ctx2048/4096/8192 (between F and
  fullcvt 1.83-1.94); streamguardless/stream speedup
  1.35-1.75. Why: removes ~6 of ~13 widening ops;
  remaining 7 ops still cap below cvtph (1 op).
- H11 ordering [VM t1]: fullcvt > fullguardless > F at
  every f16 config both runs; fullguardless ms/token28
  ctx4096 40-52 (vs F ~63-64, fullcvt ~33.6, f32 full
  ~47-48) — i.e. guardless f16 attn roughly ties f32
  attn at same ctx, cvtph beats it ~1.4x.

## Hypotheses checked

[VM t1] 2026-12-28, `run.txt` (2 runs, pre-addendum arms)
+ `run2.txt` (2 runs, incl. guardless), 15 rounds each,
CPU-time, loadavg1 6.2-8.7 (wave23 siblings). Paired
medians across the 4 runs; absolutes contention-affected.

Cold profile summary (medians, ranges over runs):

| config | stream GB/s | full ms/tok28 | full GB/s | F/stream | K/X/V shares |
|---|---:|---:|---:|---:|---|
| f32 ctx128 | 19.0-21.7 | 1.48-1.65 | 17.8-19.9 | 0.91-0.93 | .43-.45/.18-.19/.43-.44 |
| f32 ctx512 | 19.3-21.6 | 5.64-6.35 | 18.5-20.8 | 0.95-0.98 | .41-.42/.19-.21/.44-.45 |
| f32 ctx2048 | 19.8-20.7 | 21.9-24.5 | 19.2-21.4 | 0.97-1.01 | .42-.44/.20-.21/.45-.47 |
| f32 ctx4096 | 19.9-22.3 | 41.6-49.5 | 19.0-22.6 | 0.93-1.00 | .39-.43/.19-.22/.42-.44 |
| f16 ctx2048 | 11.5 | 31.7 | 7.4 | 0.64-0.65 | .46-.47/.14-.15/.40-.41 |
| f16 ctx4096 | 11.4-11.7 | 62.3-64.2 | 7.3-7.5 | 0.64-0.65 | .45-.47/.15/.40-.41 |
| f16 ctx8192 | 11.2-11.5 | 124-133 | 7.1-7.5 | 0.64-0.66 | .46-.47/.15/.40-.41 |

f16 diagnostics (paired speedup vs shipped-form full):
fullcvt 1.81-1.94 (ctx2048 1.87-1.92, ctx4096
1.81-1.92, ctx8192 1.83-1.94); fullguardless
1.34-1.39; streamcvt/stream 2.07-2.46;
streamguardless/stream 1.61-1.66. fullcvt ms/tok28:
ctx4096 32.8-34.4, ctx8192 64.9-71.1 — matching
s474's cvtph micros (33.6-34.8 / 64.3-64.9), confirming
those absolutes describe cvtph, not shipped kv16_load.
fullguardless ctx4096 45.5-46.0 ms/tok28, ctx8192
92.3-93.1. Shipped-form f16 attn is SLOWER than f32
attn at same ctx (ctx4096: 62-64 vs 42-50 ms/tok28;
ctx2048: 31.7 vs 21.9-24.5) in this micro.

| # | predicted [VM t1] | measured | verdict |
|---|---|---|---|
| H1 | shift==cvt finite+inf; kdot/vpair/fullcvt/AA bit-identical | finite+inf mismatch 0/63490; NaN payload mismatch 1022/2046; all EXACT lines pass, every config/run | held |
| H2 | stream f32 12-30 GB/s; f16 shift GB/s 0.65-0.90x f32; streamcvt/stream 1.25-1.60 | f32 19.0-22.3; f16 shift 11.2-11.7 (~0.53x f32 GB/s); streamcvt 2.07-2.46 | f32 held; f16 level + cvt ratio **failed** (guard far costlier than s451 guardless anchor) |
| H3 | F/stream ctx128 .55-.85 rising to f16 .75-1.00 | f32 0.91-1.01 all ctx; f16 0.64-0.66 all ctx | **failed both ways**: f32 full already at stream rate; f16 full far below its (convert-capped) stream |
| H4 | softmax share .15-.40 ctx128 -> .05-.20 ctx8192f16; K,V each .25-.45, V>=K-.05; additivity .90-1.10 | X .18-.22 f32, .145 f16 (flat in ctx); K .39-.47, V .40-.47, K>V in f16; additivity 1.01-1.16 | mostly held; X does not fall with ctx (bytes/exp constant); additivity slightly >1.10 in 2/28 config-runs |
| H5 | fullcvt/F 1.03-1.15 f16 | 1.81-1.94 every f16 config/run | **failed upward, large**: convert-bound, gate 1.05 passed by ~0.8 |
| H6 | hot F ctx512f32 1.10-1.60, ctx4096f16 1.05-1.40 | ctx512f32 hot full 1.71-1.97 (stream 3.45-3.81); ctx4096f16 hot ~0.98-1.03 all arms | f32 **failed upward**; f16 **failed downward** (convert-bound: residency buys nothing) |
| H7 | F ms/tok28 ctx128f32 1.4-2.4; ctx4096f16 30-48; ctx8192f16 58-92; GB/s 10-16 | 1.48-1.65; 62.3-64.2; 124-133; 7.1-7.5 GB/s | f32 held; f16 **failed** (shipped form ~1.9x s474 cvtph absolutes) |
| H8 | AA median 0.98-1.02 at least one run/config | AA t/full medians 0.966-1.049, inside band in most config-runs; ranges wide | partly held; effects (1.34-1.94) >> AA deviation |
| H9 | guardless finite exact; special differ; fullguardless==full finite | finite mismatch 0/63488; special mismatch 2048/2048; EXACT pass all f16 configs | held |
| H10 | fullguardless/F 1.25-1.60; streamguardless/stream 1.35-1.75 | 1.34-1.39; 1.61-1.66 | held |
| H11 | fullcvt>guardless>F; guardless ctx4096 40-52 ms/tok28 ~ties f32 | ordering every config/run; 45.5-46.0 vs f32 full 41.6-49.5, fullcvt 32.8-34.4 | held |

Mechanism: shipped `kv16_load` is ~13 zmm ops/16 elems
(cvtepu16, 2x and, 2x slli, or, mul, + guard and/slli/
ternlog/cmpeq/masked-mov; asm checked, constants hoisted)
vs 1 vcvtph2ps. Per KV element pair-shared, widening ops
exceed dot+V flops (2 mul+add/elem) by ~3x in f16 mode.
That is why f16 effective bandwidth (7.1-7.5 GB/s) is
~0.35x f32 (19-22.6 GB/s) despite halved bytes, why
hot/cold does not matter in f16, and why K share > V
share in f16 (K phase also pays 2 horizontal reduces).
Softmax is ~5.0 ns/exp (330 us/layer ctx4096 / 65536
exp), a flat ~15% of shipped f16 attn, ~19-22% of f32;
in cvtph terms it would be ~28% of attn — second-order
until widening is fixed. f32 attn already pulls
0.91-1.01x the pure-stream GB/s over the same footprint:
no read-path headroom in f32 form; only fewer bytes or
fewer flops move it.

Caveats: foreign-C micro mirroring shipped op counts;
Rattle codegen for `kv16_load` select/constants may
differ in detail, so engine-level magnitude needs an
engine A/B (guardless/cvt candidate vs shipped, paired
decode ctx4096 f16) before any promotion claim. Absolutes
under sibling load; paired ratios (1.34-1.94, AA ~1.00)
are the claim. Prefill pair uses the same kv16_load, so
the convert tax applies there too, diluted by matmat —
not separately measured here.

## Verdict: CONVERT-BOUND — f16 KV read is widening-capped, not bandwidth-capped

Binding constraint per regime [VM t1]: f32 decode attn
is stream/flop-bound at ~19-22.6 GB/s effective
(F/stream 0.91-1.01) — keep pair form, gains need fewer
bytes/flops. f16 (the `--kv auto` cap>=4096 regime) is
convert-bound: shipped guard widening makes attn
~1.9x slower than cvtph form and slower than f32 attn
at the same ctx, negating the byte halving for speed
(memory halving stands, s231). s474/s498 f16 absolutes
must be re-read as cvtph numbers, not shipped-engine
numbers; long-ctx decode estimates using them
understate shipped attn by ~1.9x.

Next rows this evidence supports (Jon's call, none done
here): (1) guardless `kv16_load` under a finite-KV
invariant — write-side saturate-to-max-finite or
checked-finite in `f32_to_f16`/kv append (overflow
currently writes inf pattern, engine.rt:207), exactness
gate = gen_sha pins unchanged + exhaustive finite
identity (H9) + adversarial overflow test; priced here
at 1.34-1.39x attn. (2) F16C intrinsic in Rattle
(`vcvtph2ps` exposure) — priced 1.81-1.94x attn, exact
for finite+inf, NaN payload canonicalization to check
against s277 intent. Either needs engine paired bench
ctx4096/8192 f16 before promotion; do not re-price
online/block/sparse attn on cvtph absolutes meanwhile.
No engine change, no promotion from this row.
