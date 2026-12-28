# perf-q8matvec-s482 — Q8_0 matvec engine candidate, synthetic exact (s482)

Row: "Kernel Q8_0 matvec engine candidate". Synthetic only, disjoint
dir `perf-q8matvec-s482/`; shipped engine untouched, no downloads,
no VNNI (AVX2 only, form also runs on Jon's 3450U), no promotion —
integration is Jon's call. No .kanban/STATUS edits from this worker.

## Why this candidate shape (gap left by s438/s440)

- s438 (`kernels-q8/`) restored Q8_0 dequant + single-row matvec with
  its **own per-32 activation quantizer**: AVX2 sign-trick
  6.78-6.98 Gelem/s cache [VM t1], reduce+epilogue per 32 elements
  identified as the bound; next step named there: wire type-8 into
  the shipped engine, gate on a real tensor when authorised.
- s440 (`perf-q8_0-matmat/`) priced prefill matmat (SoA assumed):
  AVX2 widen (`pmovsx`+`pmaddwd`) ~13.2-13.5 Gelem/s [VM t1 cache
  T=128], ~5% behind maddubs but exact over full int8 range incl.
  qs=-128; decode matvec form and raw-AoS walking explicitly
  unpriced.
- Shipped engine (`engine-v19-kvauto/engine.rt`) already parses
  type 8 as (32 elems, 34 B) in `type_block` but rejects it at
  validate (only F32 norms / Q4_K / Q6_K matvec). Its decode path
  quantizes each matvec input **once** to Q8K (per-256: f32 `d`,
  i8 `qs[256]`, i16 `bsums[16]`), shared across Q/K/V and gate/up,
  then `matvec_q` dispatches per-tensor on type_id; cols%256!=0
  falls back to scalar dequant.

Candidate under test therefore consumes the engine's **existing Q8K
activations** (no new quantizer, shared-input reuse preserved,
bsums simply unread — same as Q6_K today): one Q8K block = 8 Q8_0
weight blocks sharing `d_act`. Per 32-elem weight block: exact i32
dot `S = sum(qs_w * qs_act)`, epilogue in block order
`acc += (d_w * d_act) * (float)S`. Weights raw AoS 34 B blocks
(f16 `d` + i8 `qs[32]`) as stored in GGUF — no load-time repack —
vs a SoA scale-split variant to price the AoS walk.

Variants (all AVX2 widen, no VNNI; scalar = reference):
- `ref` scalar AoS, exact i32 dot, same epilogue order (oracle).
- `r1` single-row widen, raw AoS.
- `r2`/`r4`/`r8` multi-row widen, raw AoS: R weight rows share each
  activation load+widen; per-row accumulators, epilogue order per
  row unchanged, so bitwise identity vs `ref` is required, tails
  (rows%R) via r1 path.
- `soa_r4` multi-row R=4 over SoA codes (i8 contiguous 32 B/block)
  + pre-decoded f32 scales; repack cost excluded from kernel time,
  measured once separately and reported.

Shapes = Qwen3-0.6B decode matvecs: gate/up 3072x1024 (primary),
q 2048x1024, down 1024x3072, o 1024x2048; plus stream proxy
65536x1024 (~68 MiB packed, s438-comparable). Weights reused across
reps = cache regime for the 0.6B shapes, labelled as such; stream
shape is the >L3 check. Interleaved rotated rounds, `taskset -c 3`
[VM t1], median + paired same-round ratios; absolutes quotable only
if loadavg stays low (parallel wave running — paired ratios are
the claim either way). Gelem/s = rows*cols/time.

Exactness gates: full-output memcmp vs `ref` on every shape/variant
incl. edge set (qs=-128/+127/0, zero scales, act qs=-128) and
row-tail shapes (rows=3071, 1023); f64 dequant oracle on sampled
outputs; RMS rel err of Q8K-act candidate vs f32 dequant matvec
(the numerics change an engine integration would actually ship,
vs s438's per-32 act quantizer).

## Hypotheses

Written and committed before any code was built or run (CLAUDE
rule 12); never edited after results exist. All [VM t1].

- H1 (exactness): every variant bit-identical (memcmp) vs scalar
  AoS `ref` on all shapes incl. -128 edge set and row tails, and
  f64-oracle max rel err < 1e-5 sampled. Why: i32 block dot exact
  (|S| <= 32*128*128 = 524288), widen form has no -128 hole
  (s440), epilogue order per row identical by construction
  (`-ffp-contract=off`, no fast-math).
- H2 (multi-row): `r4` paired >= 1.10x `r1` on 3072x1024 [VM t1].
  Why: per 32 elems r1 pays 2 act loads + 2 act widens + 2 weight
  widens + 2 pmaddwd + hsum + f16 decode + epilogue; r4 amortises
  the act side (load+widen) over 4 rows. s440 token-blocking
  bought only ~7% for maddubs (act side = load+sign); widen's act
  side is heavier, so row-blocking should buy more — but hsum +
  epilogue per row-block (s438's bound) is not amortised, capping
  the gain well under 1.3x.
- H3 (row-block optimum): `r8` paired within 0.92-1.08x of `r4`
  on 3072x1024 [VM t1], and `r2` between `r1` and `r4`. Why:
  act-side share shrinks as 1/R while 8 concurrent weight streams
  + 8 accumulators pressure registers/L1; s459 found the same
  plateau shape for prefill row tiles (n4 optimum).
- H4 (AoS price): `soa_r4` paired 1.00-1.15x `r4` on 3072x1024
  [VM t1]. Why: AoS pays 34 B-stride unaligned weight loads and
  an f16 decode per block; SoA codes are contiguous and scales
  pre-decoded, but the dot/hsum/epilogue core is identical and
  dominant. Decision rule fixed now: if SoA < 1.05x AoS,
  recommend raw AoS (mmap-friendly, no repack/RSS cost, matches
  s452's repack-RSS caution); if >= 1.05x, repack is worth
  pricing as its own row.
- H5 (absolute, conditional): best AoS variant >= 8 Gelem/s on
  3072x1024 [VM t1 cache] **iff** loadavg1 <= 2 during the run
  (else inconclusive, paired ratios only). Why: s438 single-row
  sign-trick with per-32 act scales measured 6.78-6.98; this
  candidate removes 7/8 of act-scale epilogue multiplies (per-256
  d_act) and amortises act widen over R rows, but widen is ~5%
  behind maddubs per s440 — net should clear 8 if uncontended.
- H6 (stream): best AoS variant on 65536x1024 within 25% of its
  3072x1024 cache rate (paired rounds, same run) [VM t1]. Why:
  s438 stream-vs-cache drop was ~1% at ~7.4 GB/s packed —
  compute/reduce-bound, not DRAM-bound; even at 9-10 Gelem/s
  (~10 GB/s packed) single-core streaming should not bind on
  this host. A >25% drop would mean the candidate is
  bandwidth-bound at decode scale and multi-thread scaling
  expectations change.
- H7 (numerics of integration): RMS rel err vs f32 dequant
  matvec in 0.1-0.6% at 3072x1024 with uniform synthetic
  activations. Why: engine already ships ~0.35% rel RMS per
  matvec from Q8K act quantization (perf-intdot, quoted in
  engine.rt); Q8_0 weights are exact here so only the act side
  contributes, same class as Q6_K today. Outside 0.6% would
  argue for s438's per-32 act quantizer despite the extra
  quantize pass + lost QKV/gate-up sharing.

Decision rule: recommend engine integration form = best exact AoS
variant (expected r4) iff H1 holds and H2 >= 1.05x paired;
otherwise recommend r1 widen AoS. Either way integration itself
(validate type 8, `matvec_q` dispatch arm, embed_row Q8_0 dequant
for tied embeddings, real-file gate) is a follow-up row for Jon
to authorise — nothing integrated here.

## Results

5 runs (`run1.txt`-`run5.txt`), loadavg1 3.8-6.7 throughout
(parallel wave on 4 vCPUs; cpu3 is every worker's pin, run1 there
was ~5x contended). Medians and same-round paired ratios are
therefore noisy (paired medians swing 0.5-2.6x between runs);
the stable estimator is **best round** per variant (s438's
per-round-max lesson), consistent run4/run5 within ~5% on cache
shapes. Absolutes below are best-round [VM t1], cache regime
unless labelled stream; treat as uncontended-rate estimates, not
quiet-window medians. Exactness identical in all 5 runs.

Best-round Gelem/s, run4 / run5:

| shape | r1 | r2 | r4 | r8 | soa_r4 |
|---|---|---|---|---|---|
| gate/up 3072x1024 | 9.01/9.94 | 10.61/10.48 | 11.21/10.87 | 10.05/10.17 | 14.08/14.22 |
| q 2048x1024 | 9.86/9.80 | 10.62/10.57 | 11.32/11.38 | 10.20/10.24 | 14.18/14.44 |
| down 1024x3072 | 3.37*/9.93 | 3.91*/10.82 | 3.82*/11.77 | 3.24*/10.00 | 14.66/14.64 |
| o 1024x2048 | 9.58/9.77 | 10.51/10.81 | 11.48/11.69 | 10.27/10.46 | 14.48/14.54 |
| stream 65536x1024 | 4.12/9.96 | 2.18/3.79 | 2.42/4.27 | 3.45/6.61 | 3.60/7.25 |

(* run4 down AoS window fully contended; run5 is the estimate.
Stream rounds are ~10x longer, so best-round still catches
contention — stream absolutes are lower bounds; the stream
*ordering* r1 > soa_r4 > r8 > r4 ~= r2 repeats in paired
medians every run: r4/r1 paired 0.50-0.61, soa_r4/r1 0.73-0.83.)

- Exactness: all variants bit-identical vs scalar AoS `ref`,
  0 differ on every shape incl. stream 65536 rows, full-range
  qs incl. -128 in main shapes, edge 37x256 (qs -128/127/0,
  act -128, zero scales, row tails for every R). EXACT PASS x5.
- f64 oracle: max-abs-diff/max-abs-ref 1.6e-7..3.6e-7 sampled;
  per-row max rel err 1.3e-5..1.28e-4 (near-zero rows,
  cancellation — see H1).
- RMS rel vs f32 dequant matvec: 0.375-0.416% all shapes.
- Repack AoS->SoA once: 0.27-0.49 ms per 2.1-3.2 MiB shape
  (~7 GB/s contended); SoA footprint 36 B/block (32 codes +
  4 scale) vs 34 AoS = +5.9% if AoS dropped after repack,
  +106% if both kept.

## Hypotheses checked

| # | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| H1 | bit-identical all variants/edge/tails; f64 max rel <1e-5 | bitwise 0 differ everywhere x5 runs; f64 per-row max rel 1.3e-5..1.28e-4, max-abs-diff/max-abs-ref 1.6-3.6e-7 | bitwise **held**; f64 leg **failed as stated** — per-row rel is cancellation-dominated on near-zero outputs, the s440 abs-ratio metric is the right gate and passes by ~30x |
| H2 | r4 >=1.10x r1 paired, gate shape | paired medians noisy (0.98-1.35); best-round r4/r1 gate 1.24/1.09, other cache shapes 1.15-1.20 | **held** within contention noise, at the line on gate run5 |
| H3 | r8 within 0.92-1.08x r4; r2 between | best-round r8/r4 0.85-0.94 (~0.90 typical); r2 between r1 and r4 every cache shape | r8 leg **failed narrowly** (optimum is r4, r8 pays ~10%); r2 leg held |
| H4 | soa_r4 1.00-1.15x r4; <1.05 recommend AoS | best-round soa/r4 1.24-1.31 cache shapes | prediction **failed** (AoS price is bigger: scalar f16 decode + 34 B-stride unaligned loads per block); decision rule fires the other way — repack worth pricing, **but** see H6 stream caveat before recommending SoA |
| H5 | best AoS >=8 Gelem/s gate iff loadavg1<=2 | loadavg1 3.8-6.7, never <=2; best-round r4 gate 11.21/10.87 | **inconclusive** as pre-registered; best-round evidence suggests it would clear 8 quiet (also r1 alone ~9.9 > s438's 6.9 sign-trick — widen + per-256 act scale) |
| H6 | best AoS stream within 25% of cache | r1 stream best 9.96 ~= cache 9.94; r4 stream best 4.27 vs cache 10.87 (-61%), paired r4/r1 stream 0.50-0.61 every run | **failed for multi-row, held for r1**: R concurrent weight streams thrash prefetcher/DRAM locality; single-stream r1 is compute-bound even at 68 MiB (~10.6 GB/s packed) |
| H7 | RMS rel vs f32 dequant 0.1-0.6% | 0.375-0.416% | **held** — same numerics class engine already ships for Q6_K (~0.35%) |

What it changes / recommendation:

- Engine candidate form is **r1 widen, raw AoS, consuming
  existing Q8K acts** for real decode: a 0.6B Q8_0 model
  (~0.64 GB weights) streams from DRAM every token, and r1 is
  the only variant that holds ~9.9 Gelem/s best-round in both
  regimes. r4 (+~15% cache) and soa_r4 (+~45% vs r1 cache,
  14.2-14.6 Gelem/s) only win cache-resident — relevant if a
  tensor fits L3 or for prefill-adjacent reuse, not decode
  streaming. A footprint-based r1/r4 dispatch is possible but
  the cache win is small; keep r1 unless measured otherwise.
- Untested follow-up that could beat r1: **soa_r1** (SoA codes
  + f32 scales, single stream) — soa_r4 stream already beats
  r4 AoS stream paired, and removing f16 decode is worth
  ~25% cache; if soa_r1 holds stream ~r1 AoS, repack-at-load
  (+5.9% RSS, ~7 GB/s one-time) is the integration form.
  Price it before integrating; do not claim it now.
- Integration sketch for Jon's authorisation (not done here):
  validate accepts type 8 for matvec tensors, `matvec_q`
  dispatch arm type 8 -> r1 widen (cols%256==0; cols%32-only
  shapes need scalar-dequant fallback as today), `embed_row`
  Q8_0 dequant arm for tied embeddings, bsums unread (same as
  Q6_K), then real-file gate when a Q8_0 GGUF is authorised —
  synthetic-only here, real scale/act distributions untested.
- Method belief update: under wave contention (loadavg > cores)
  paired medians are not the claim — they swung wider than the
  effects; best-round was stable to ~5% run-to-run on cache
  shapes. Future wave benches should report best-round by
  default and treat paired medians as sanity only.
