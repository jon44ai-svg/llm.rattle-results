# perf-q8reuse-s467 — prefill Q8 activation reuse audit + probe (s467)

Shipped engine `engine-v19-kvauto/engine.rt`, Qwen3-0.6B shapes
h=1024, q=2048, kv=1024, ffn=3072, 28 layers, d=128
(`docs/THREADPOOL-DESIGN.md`). Audit only + standalone C probe;
shipped engine untouched, nothing integrated/promoted.

## Audit (static, engine.rt line refs)

Prefill chunk loop, per layer: exactly **4 `quantize_repack`
calls feeding 7 `matmat_any` calls**, one shared `ActsT`
(qs[col*T+t], bsums[(block*16+j)*T+t], d[block*T+t]) reused
across consumers:

| # | input (cols) | consumers | blocks/tok |
|---|---|---|---:|
| 1 | attn-norm hn_c (1024) | wq, wk, wv | 4 |
| 2 | attn_c (2048) | wo | 8 |
| 3 | ffn-norm hn_c (1024) | wgate, wup | 4 |
| 4 | act_c SiLU*up (3072) | wdown | 12 |
| | total | 7 matmats | **28** |

- Input-granularity reuse is already optimal: naive
  per-matmat quantize would be 40 blocks/tok/layer
  (4+4+4+8+4+4+12); sharing QKV + gate/up saves 12/40 =
  30% of quantize work. No input is quantized twice in
  prefill; the only other prefill quantize is the last
  token's output-norm logits input (distinct norm, 1 tok).
  Decode mirrors this (`rmsnorm_quant_fused` shared by
  QKV and gate/up; wo/down/logits single-consumer).
- 20/28 blocks (71%) are single-consumer (wo 8 + down 12):
  no further sharing exists at this granularity — values
  differ per site, and cross-layer/chunk reuse is
  impossible (residual stream changes). Remaining levers
  are per-block cost, not reuse count.
- **Wasted bsums for Q6-only consumers.** bsums are read
  only by Q4_K kernels (`q4k_block_sm_*`, tlane/n4/rep-q4
  M term); Q6_K kernels use the centered (u-32) form and
  never read bsums. In Q4_K_M, attn_v + ffn_down are Q6_K
  (`engine-synth/README.md`, `engine-v13/README.md`), rest
  Q4_K. So site 4 (act_c -> wdown Q6, sole consumer):
  12/28 = **43% of prefill blocks** compute 16 bsums
  (i8x16 widen+reduce each in `quantize_block`) and
  scatter 16 strided i16 into ActsT for nobody. Same in
  decode: wdown (12 blocks/step/layer) and Q6 logits
  (4 blocks/step) quantize bsums unused. Sites 1-3 have
  a Q4 consumer, bsums needed there.
- **Scatter is scalar + strided.** `quantize_repack`
  quantizes into a tmp Q8K, then scalar-loops 256 qs +
  16 bsums + d per block with stride T (default chunk
  128, orig-drop 64; `t_count=ceil(n/32)*32`). This is
  the non-quant part of prefill quant_repack's measured
  3.51% of tok (profile2, engine-v11 [VM t1];
  `perf-q8quant/README.md`); s183 SIMD-ized
  `quantize_block` but not the scatter (perf-q8quant
  follow-up #4, still open). Prefill also does not fuse
  rmsnorm+quantize (decode does): hn_c is written by
  `rmsnorm_into` then re-read by `quantize_repack`.
- **Pad lanes pay full scatter.** Lanes t in [n, t_count)
  get a zeroed tmp scattered element-by-element — same
  write count as real lanes. pp128/chunk128 has no pad;
  arbitrary prompts pad up to 31 lanes (e.g. n=97 ->
  T=128, 24% of scatter is zeros). ActsT buffers are
  allocated once at max_cols*chunk_t and reused every
  matmat (no per-call alloc); stale cols beyond the
  current input are never read (kernels bound by cols).
- Kernel-level activation reuse (ActsT re-read per row
  tile; qs = 128 KiB at h/T128, 384 KiB at ffn/T128 vs
  1 MiB L2/core here) is the row-tile axis — closed by
  s459 (n4 optimum, n8 0.90x, n16 0.65x paired [VM t1]),
  not re-opened here.

## Hypotheses

Written before any probe build/run (rule 12). Probe: C
replication of `quantize_repack` shapes (cols 1024/3072,
T=32/128), interleaved rounds, paired ratios, taskset
[VM t1]; absolutes are C-form, not engine absolutes —
ratios/shares are the claim. Variants: A shipped-form
(quantize to tmp + scalar strided scatter), B scatter-only
(pre-quantized), C quant-only (no scatter), D tiled
(quantize 32 toks' block to tmp[32], then transpose with
contiguous 32-lane writes), E direct (quantize writing qs
strided, no tmp pass), F A minus bsums compute+scatter.

- H1 (audit): reuse count is already optimal — 28 vs
  naive 40 blocks/tok/layer, zero duplicate quantize of
  the same values in prefill. Falsifier: a fifth
  quantize site or a shared input re-quantized per
  consumer in the chunk loop.
- H2 scatter share: B/A >= 0.25 at cols=3072, T=128
  [VM t1]. Why: 272 scalar strided writes/block at
  stride 128 B touch a fresh cache line per qs byte
  column; quantize core is ~210-650 ns/block class
  (perf-q8quant / bench-fair6 520-670 ns/block incl.
  scatter), scatter cannot be noise.
- H3 tiled transpose: D/A <= 0.90 at cols=3072, T=128
  [VM t1], bit-identical ActsT (memcmp). Why: writes
  become contiguous 32 B runs (vectorizable), reads from
  tmp[32] are strided but L1-resident (32*292 B).
- H4 direct: E/A in 0.90-1.05 [VM t1], bit-identical.
  Why: saves the tmp write+read but keeps stride-T
  scalar writes, the expensive part per H2.
- H5 no-bsums: F/A <= 0.96 at cols=3072, T=128 [VM t1],
  qs/d bit-identical. Why: 16 widen+reduce + 16 strided
  i16 scatters removed per block. Applies to 43% of
  prefill blocks (down input) + decode down/logits, so
  prefill ceiling ~0.43 * (1-F/A) of quant_repack's
  ~3.5% share — sub-0.1% prefill unless F/A << 0.9;
  worth it only as a trivial flag, not a project.
- H6 pad cost: A at n=96, T=128 costs >= 0.95x of
  n=128 [VM t1] (ideal 0.75x). Why: pad lanes scatter
  zeros at full price; only quantize_block is skipped.
  Fix if held: memset the pad lane region / skip pad
  scatter when ActsT pad is pre-zeroed once per chunk
  shape (kernels read pad lanes, values must stay 0).
- H7 decision gate: integrate nothing from this row
  unless a variant is exact AND its prefill ceiling
  (share math above) is >= ~0.5% — prediction: D is the
  only candidate near the gate, F/H6 are cheap hygiene
  to bundle with the next quantize touch, and the
  headline prefill gap remains matmat, not activation
  reuse. A/A control: paired A/A median within
  0.97-1.03 or ratios downgrade to inconclusive.

## Hypotheses checked

Probe `probe.c` (`bash build.sh && taskset -c 0 ./probe`,
gcc -O3 -march=x86-64-v3, 41 rotated rounds, min-of-rounds
+ paired median; run5 primary [VM t1], run4 mins agree
within ~1% despite a contended first shape; loadavg rose
to 5.78 by end). C quant core is scalar-semantics with
autovectorization (264 ns/block quant-only vs perf-q8quant
AVX2 ~210 / scalar-min ~470) and omits the engine's
guard_finite pass, so absolutes are not engine absolutes;
shares/ratios are the claim. Exactness: B/D/E ActsT
memcmp-identical to A and F qs/d identical, all 4 shapes.

cols=3072 T=128 n=128 (down-input shape), min ns/block:
A 461.9, B scatter-only 218.5, C quant-only 264.0,
D tiled 337.7, E direct 891.5, F no-bsums 412.8, A2 463.9.
cols=1024 T=128: D/A 0.724, F/A 0.903, E/A 1.94.
cols=3072 T=32: B/A 0.302, D/A 0.754, F/A 0.804, E/A 1.97.

| # | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| H1 | 28 vs naive 40 blk/tok/layer, no dup | audit above: 4 sites, 7 consumers, no re-quantize | held — reuse count optimal; lever is per-block cost |
| H2 | B/A >= 0.25 (3072/T128) | **0.473** min (paired 0.471); B+C=1.045x A | held, strongly — scatter is ~half of quantize_repack, not a tail |
| H3 | D/A <= 0.90, exact | **0.731** min / 0.740 paired (3072/T128); 0.724 at 1024/T128; 0.754 at T32; memcmp exact | held — tiled transpose cuts quantize_repack ~27% |
| H4 | E/A 0.90-1.05, exact | **1.93** (all shapes 1.83-1.97), exact | **failed** — direct strided quantize is ~2x slower; interleaving compute with stride-T byte stores destroys the scatter loop. perf-q8quant follow-up #4's "write qs directly" form is dead; D is the right form |
| H5 | F/A <= 0.96, qs/d exact | **0.894** (3072/T128), 0.804 at T32; exact | held, better than predicted — bsums are ~11% of the down site; prefill ceiling 0.43*0.106 of quant_repack ~0.14% prefill, plus decode down/logits |
| H6 | pad n=96/T128 >= 0.95x of n=128 | A min 611077 vs 709498 ns = **0.861x** (ideal 0.75) | **failed** as stated — pad lanes cost ~44% of a real lane (scatter-only, as B/A predicts: 0.75*C+1.0*B = 0.90x ceiling, measured 0.86); real but smaller than feared, only on non-multiple-of-32 prompts |
| H7 | integrate only if exact + ceiling >= ~0.5% prefill; A/A 0.97-1.03 | A2/A min 1.004 / paired 1.005 (3072/T128) — window valid. D ceiling: 27% of quant_repack; quant_repack ~2.7-3.5% of prefill tok (784 blk/tok at engine 520-670 ns/blk vs 15.4 ms/tok at 65 tok/s; profile2 3.51%) => **~0.7-0.9% prefill**; D+F on down site ~0.65x that site, ~30% of quant_repack overall | D clears the gate as a candidate row (exact in C form; Rattle form needs gen_sha `6f9867799d6f` gate + paired pp128); F + pad-skip bundle as hygiene in the same touch; E closed |

What it changes: (1) activation *reuse* is done — no
sharing left to win; (2) the open perf-q8quant #4 scatter
item is worth ~0.7-0.9% prefill via 32-token tiled
transpose (quantize block-column for 32 toks into tmp[32],
transpose-write contiguous), NOT direct strided writes;
(3) add a `need_bsums` flag for Q6-only consumers
(prefill down site; decode down + logits) in the same
change; (4) pad-lane scatter skip is optional hygiene.
Caveat: engine `quantize_block` is SIMD + guard pass, so
its quant/scatter split differs from this C form — if the
engine core is faster, scatter share and D's gain are
larger; the paired engine A/B is the deciding measurement,
not this probe. Nothing integrated here (disjoint row).

## Retry verification (run6)

Fresh rebuild + rerun on retry [VM t1, taskset -c 0, loadavg
~7.8-8.2]: exact_BDE_Fqs_d=1 all 4 shapes. cols=3072 T=128
min ratios: B/A 0.470, D/A 0.723, E/A 1.910, F/A 0.902,
A2/A 1.000 — all within ~1% of run5, every H2-H7 verdict
unchanged. Pad shape A n=96/T128 = 610204/711229 = 0.858x,
confirming H6 failed-as-stated. Raw: run6.txt.
