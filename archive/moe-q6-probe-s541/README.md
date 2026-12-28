# MoE expert matvec Q6 probe (s541)

Row s541 "MoE expert matvec Q6 probe" (group Refill 2026-12-28: moe).
Disjoint dir `moe-q6-probe-s541/` only; no kanban/STATUS/shipped-engine
edits from this worker, no download, no VNNI, no promotion. Jon go-ahead
overnight 2026-12-28; hypotheses before / checked after (CLAUDE rule 12).

## Why / what this expands

s113 (`kernels-moe/`) proved MoE routing + four-quant expert dispatch
exact on synthetic data, but its matvec is scalar f32 dequant-on-the-fly
and Q6_K was its slowest quant: 0.259 Gelem/s [VM t1] at 512x1024
cache-resident. s443 scenario A (proxy, NOT a Qwen4 claim: L=48, E=128,
k=8, h=2048, m=768) makes Q6_K the expensive shelf quant: one expert =
gate/up 768x2048 + down 2048x768, each tensor 1,572,864 elem =
1,290,240 packed bytes (210 B / 256 elem), expert 3.87 MB, routed
traffic k*L = 384 experts = 1.486 GB/token at Q6_K (vs 1.02 at Q4_K).
At the ggml Q6_K vec_dot denominator 13.8 GB/s [VM t1] (s117) that is a
9.3 tok/s expert-only ceiling before attention/dense/KV; at s113 scalar
rate it is ~0.14 tok/s. The open question s113 explicitly deferred:
what does a Q6_K expert matvec actually cost at expert shapes, streaming
k=8 distinct experts (31 MB/layer-token, past L2), in gate/up vs down
orientation, fused gate+up sharing one activation, and grouped-batch
(prefill-style, B tokens share one expert's unpack)?

## Plan (fixed before running)

- `probe.c` — standalone C, synthetic Q6_K blocks only (deterministic
  xorshift; ql/qh random bytes, scales i8 in [-8,8], d = 2^-10 f16, so
  weights O(0.07) and dots O(1); x uniform[-1,1]). No real GGUF read.
  Variants, all `-mavx2 -mfma` (no AVX-512/VNNI; disassembly checked
  for `vpdpbusd` count 0):
  - `scalar`: f32 dequant-on-the-fly, no-tree-vectorize (s113 shape).
  - `f32avx2`: AVX2 unpack ql/qh -> u-32 -> f32, per-16 scale
    broadcast, FMA against f32 x.
  - `i8avx2`: activation quantized once per 256-block (Q8_K-style:
    d_x = max|x|/127, i8 qs, per-16 bsums); weight u in [0,63] as
    unsigned bytes into `_mm256_maddubs_epi16` against signed qs
    (pair max 2*63*127 = 16002, no i16 saturation), `-32*bsum`
    correction per 16-group, scale `d_w*d_x*sc_j` applied per group.
    Approximate (activation quantisation), error-gated below.
  - `i8fused`: gate+up row-interleaved in one pass sharing quantized
    activation, vs two separate `i8avx2` calls.
  - `i8batch8`: B=8 tokens routed to the same expert, unpack once per
    quadrant, maddubs per token; per-token-elem rate vs 8x decode.
- Shapes: gate/up 768x2048, down 2048x768. Regimes: resident (same
  expert repeated) and streaming (cycle k=8 distinct experts,
  31 MB working set for gate+up+down). Interleaved paired rounds,
  median reported, `taskset -c 0`, [VM t1]; loadavg recorded (parallel
  waves running, so absolutes may be steal-affected; paired ratios
  within a round are the quotable numbers).
- Exactness gate in-probe vs f64 dequant dot reference: scalar and
  f32avx2 max abs err; i8avx2 RMS relative err + cosine. Checksums
  printed so a dead-code-eliminated bench is visible.

## Hypotheses

Written and committed before any experiment ran (CLAUDE rule 12).
All speed numbers [VM t1], single thread pinned `taskset -c 0`.
Packed bytes/elem Q6_K = 210/256 = 0.8203, so GB/s = 0.8203 x Gelem/s.
ggml denominator: 13.8 GB/s = 16.8 Gelem/s (s117); shipped repacked
r32-i8 measured 14.9-16.3 GB/s resident (s128).

- H1 (scalar at expert shape): `scalar` gate 768x2048 resident runs
  0.20-0.30 Gelem/s [VM t1], i.e. s113's 0.259 at 512x1024 transfers
  to expert shape (unpack index math bound, not cache bound).
  Streaming k=8 within 15% of resident for scalar — at 0.2 GB/s the
  memory system is idle either way.
- H2 (f32 AVX2 unpack): `f32avx2` resident 1.5-4.0 Gelem/s
  (6-15x scalar, 1.2-3.3 GB/s) — byte->f32 conversion + per-16 scale
  broadcasts bound it far below ggml; it is a correctness-friendly
  fallback, not a contender. Max abs err vs f64 < 1e-3 (f32 FMA
  accumulation over 2048 terms, dots O(1)).
- H3 (i8 maddubs is the path): `i8avx2` resident 6-14 Gelem/s
  (4.9-11.5 GB/s, 36-83% of ggml 13.8) — ql/qh unpack shuffles and
  per-16 scale extraction keep a first-cut kernel below ggml's tuned
  vec_dot and below the repacked r32 layout, but >= 20x scalar.
  RMS relative err vs f64 < 0.01 and cosine > 0.9999 (per-256 act
  quantisation, x uniform[-1,1]: rounding ~0.4% RMS per element).
- H4 (streaming tax): `i8avx2` streaming k=8 distinct experts runs
  70-95% of its resident rate [VM t1] — 31 MB/layer-token streams
  from L3/DRAM (VM triad 38.1 GB/s, s443) so bandwidth alone should
  not bind below ~11 GB/s, but TLB/prefetch across 24 tensors and
  shared-L3 contention with parallel waves may. Falsified if
  streaming collapses toward scalar-like rates (would mean the
  expert working set, not the kernel, is the problem).
- H5 (down orientation): `i8avx2` down 2048x768 within +/-15% of
  gate 768x2048 per elem, resident and streaming — same elem/byte
  count, only row length (3 vs 8 blocks/row) and activation length
  differ; per-row overhead is amortised over >= 768 elem either way.
- H6 (fused gate+up): `i8fused` streaming is -5% to +12% vs two
  separate `i8avx2` calls (paired). Activation quantisation is
  already shared in the separate case (quantize once), qs is 2 KB
  (L1-resident), so fusion can only win via latency hiding across
  two streams — and can lose via prefetch/TLB pressure. A result
  outside this band either way is the finding.
- H7 (grouped batch): `i8batch8` per-token-elem rate is 1.5-3.0x
  the 8x-decode `i8avx2` resident rate — unpack amortises over
  B=8, maddubs does not; if unpack is ~half the decode cost the
  ceiling is ~2x, more only if decode is unpack-dominated.
  Decision relevance: prefill grouped-GEMM over routed experts.
- H8 (token translation): at the measured `i8avx2` streaming GB/s,
  scenario-A Q6_K expert-only decode ceiling [VM t1] is
  GB/s / 1.486 GB/token = 2.3-7.7 tok/s (from H3+H4 ranges), vs
  9.3 tok/s at ggml rate and ~0.14 scalar. Q6_K MoE decode on this
  VM class is kernel-bound, not DRAM-bound, until a kernel reaches
  ~13.8 GB/s streaming; threading (not measured here, t1 only) is
  the multiplier that matters after that.

## Hypotheses v2 (post-v1, written before v2 ran)

v1 best-of-25 (run2/run3, loadavg ~6, medians steal-affected):
i8_gate_res best 14.19-14.26 Gelem/s = 11.64-11.69 GB/s [VM t1],
~85% of ggml 13.8. Inspection: `quad_i8` rebuilds the per-16 scale
vector with `_mm256_setr_ps` (8 scalar inserts) and recomputes
f16->f32 `d` every quadrant (8x per block). v2 hoists `d` per block
and builds the scale vector as two broadcasts + insertf128.

- H9: `i8v2_gate_res` best-of-25 is 1.05-1.20x v1 `i8_gate_res`
  best in the same run (paired median ratio also > 1.03), i.e.
  12.2-14.0 GB/s, closing most of the remaining ggml gap without a
  repacked layout. Falsified if <= 1.02x: then unpack shuffles /
  maddubs throughput, not scale construction, bound v1, and the
  repack layout (s128, 14.9-16.3 GB/s resident) is the only route
  past ggml. v2 output must be bitwise identical to v1 (same op
  order, only scale-vector construction changes).

## Results

Run: `bash build.sh && taskset -c 0 ./probe` (gcc -O3 -mavx2 -mfma
-ffp-contract=off; `vpdpbusd` count 0). Raw: `run2.txt` (v1),
`run3.txt` (v1 repeat), `run4.txt` (v1+v2). `run1.txt` is the first
harness (9 rounds, fixed rotation, long reps) under loadavg ~5-6 from
parallel waves: absolutes collapsed 2-4x and median ratios disagreed
with paired ratios, so it is kept only as a methodology artefact and
no number below comes from it. Fixed harness: 25 rounds, shuffled
workload order, short reps; quote best-of-25 (least-contended round)
and median paired per-round ratios. Best values repeat within ~2%
across run2/run3/run4; medians are steal-affected (loadavg 5.7-6.4 on
4 vCPU) and are not quoted as rates. All [VM t1].

Correctness (gate 768x2048 vs f64 dequant reference): scalar max abs
7.9e-06, f32avx2 max abs 2.6e-06, i8 RMS rel 3.73e-03, cosine
0.99999305; down 2048x768 i8 RMS rel 3.89e-03. Fused vs separate and
batch8-token0 vs single i8 bitwise identical; v2 vs v1 bitwise
identical.

Best-of-25 rates [VM t1] (run4; run2/run3 within ~2%):

| workload | Gelem/s | GB/s |
|---|---|---|
| scalar gate res / stream | 0.257 / 0.257 | 0.210 |
| f32avx2 gate res / stream | 5.87 / 5.85 | 4.82 / 4.80 |
| i8 gate res / stream | 14.27 / 14.08 | 11.70 / 11.55 |
| i8v2 gate res / stream | 14.40 / 14.21 | 11.81 / 11.66 |
| i8 down res / stream | 13.47 / 13.31 | 11.05 / 10.92 |
| i8 pair (gate+up separate) stream | 13.88 | 11.39 |
| i8 fused gate+up stream | 14.12 | 11.58 |
| i8 expert (gate+up+down) stream | 13.53 | 11.10 |
| i8 batch8 gate res (per token-elem) | 28.52 | 23.39 |

Paired median ratios (run4): f32/scalar 23.2x, i8/scalar 55.8x,
i8 stream/res 0.980, down/gate res 0.947 stream 0.909,
fused/separate 1.030, batch8/decode 1.990, v2/v1 1.018.

Scenario-A translation: expert-stream 11.10 GB/s / 1.486 GB/token =
7.47 tok/s expert-only ceiling [VM t1] (run2 7.56, run3 7.40), vs
9.3 at ggml vec_dot rate and 0.14 scalar. Excludes router, silu,
attention, dense, KV, and activation quantisation (once per layer,
2 KB qs at h=2048, amortised over k experts); t1 only — threading
is a separate multiplier not measured here.

## Hypotheses checked

| # | predicted | measured [VM t1] | verdict |
|---|---|---|---|
| H1 | scalar 0.20-0.30 Gelem/s res; stream within 15% | best 0.257-0.262 res and stream; paired stream/res 0.98-1.00 | held; s113's 0.259 transfers exactly to expert shape |
| H2 | f32avx2 1.5-4.0 Gelem/s, 6-15x scalar; maxabs < 1e-3 | best 5.83-5.87 Gelem/s (4.8 GB/s), paired 22-23x scalar; maxabs 2.6e-06 | FAILED range (faster than predicted); still 2.4x below i8 and 35% of ggml, so "fallback not contender" stands |
| H3 | i8 res 6-14 Gelem/s, 36-83% ggml, >=20x scalar; RMSrel < 0.01, cos > 0.9999 | best 14.19-14.27 Gelem/s = 11.64-11.70 GB/s, ~85% ggml, paired 52-56x scalar; RMSrel 0.0037, cos 0.999993 | held, at/just above top of range |
| H4 | i8 streaming 70-95% of resident | paired 0.97-1.00, best stream/res ~0.99 | FAILED (better): k=8 streaming tax is ~0-3% at 11.5 GB/s; expert working set is not the problem at this rate |
| H5 | down within +/-15% of gate per elem | paired 0.95-0.97 res, 0.91-0.95 stream | held; down consistently 3-9% slower (3 blocks/row, more row overhead) |
| H6 | fused gate+up -5% to +12% vs separate | paired 1.01-1.03 | held; small real gain, latency hiding across two streams |
| H7 | batch8 1.5-3.0x decode per token-elem | paired 1.92-1.99x, best 28.5-28.7 Gelem/s | held; unpack is ~half the decode cost, grouped prefill over routed experts is worth ~2x before any GEMM tiling |
| H8 | Q6 expert-only ceiling 2.3-7.7 tok/s [VM t1] | 7.40-7.56 tok/s | held near top; kernel-bound (11.1 vs ggml 13.8 GB/s, DRAM triad 38.1), not DRAM-bound |
| H9 | v2 scale-hoist 1.05-1.20x v1, paired > 1.03 | best 1.009x, paired 1.018x, bitwise identical | FAILED: scale-vector construction was not the bound; ql/qh unpack + maddubs throughput is. Route past ggml is the repacked layout (s128) or wider unpack, not epilogue micro-tuning |

Belief updates: (a) a first-cut AVX2 maddubs Q6_K expert matvec
already reaches ~85% of ggml vec_dot streaming at expert shapes with
no repack and no VNNI — MoE Q6 decode is viable at 7.4-7.6 tok/s
expert-only [VM t1] scenario A, and the remaining gap is unpack
throughput; (b) streaming k=8 experts costs ~nothing vs resident at
these rates, so shelf/cache design (s443/s538) should optimise for
disk misses, not L3 residency of the routed set; (c) fused gate+up
(+1-3%) and grouped batch-8 (~2x) are both real and cheap;
(d) activation-quantisation error at per-256 granularity is
0.37% RMS — acceptable-looking, but this is synthetic uniform x;
real hidden-state outliers need a quality gate before adoption.
