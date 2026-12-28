# engine-prefill — chunked batched prefill in the engine (2026-12-26)

Machine/threads: **VM (AMD EPYC 9D64, 4 vCPU), single thread
`taskset -c 0` [VM t1]**, unproved Rattle build, real
`Qwen3-0.6B-Q4_K_M.gguf`. Load ~2–3 during benches (steal caveat,
same convention as siblings: interleaved runs, best = quiet window).
No Colab, nothing published, nothing edited outside this dir
(engine-intdot binary only re-run for same-window comparison).

Run: `bash build.sh && taskset -c 0 ./engine_prefill
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf "$(tr ' ' ',' <
../tokenizer-real/ids_q1.txt)" 32`
pp128: prompt = Q3 42 ids repeated to 128 (`ids_pp128.txt`), gen 16.

## Design

`engine-intdot/engine.rt` copied; `transform.py` (anchor-asserted,
run by `build.sh`) extracts the tlane kernels verbatim from
`../perf-prefill/prefill_body.rt` (only `q4k_scale_min`→`scale_min`)
and inserts chunked prefill before the unchanged per-token loop,
which then runs decode only. Chunk **T=32**, tail zero-padded
(pad lanes never write KV, never attended):

- Per layer batched matmat: Q/K/V (shared quantize+repack of the
  normed hidden), attn_output, gate/up (shared), down. Dispatch:
  Q4_K rows%4==0 → **tlane4**, Q4_K else tlane, Q6_K → **tlane**
  (tlane4-Q6 codegen cliff, perf-prefill). Buffers (ActsT, chunk
  hidden/QKV/attn/gate/act/out) allocated once, reused.
- Hidden token-major `xc[t][h]`; matmat emits `out[row][t]`,
  transposed back per matmat for the per-token consumers.
  RMSNorm/QK-norm/RoPE/SiLU/attention run per token in the same
  arithmetic order as engine-intdot; attention causal over KV
  (`s <= pos`, incl. earlier tokens of the same chunk).
- Logits last prompt token only (same top5/checksum code).
- `cols % 256 != 0` shapes (synthetic) skip batching entirely and
  keep prefill-as-decode.

## Correctness: PASS — bit-identical to engine-intdot

- Q1: gen ids `[785, 6722, 315, 9625, 374, 3070, 59604, 334, 13,
  151645]` = "The capital of France is **Paris**." + `<|im_end|>`;
  checksum and top5 (pos 39: `785:29.2833 …`) **identical** to
  `engine-intdot/run_q1_intdot_b.txt`.
- Q3 (42-id prompt, gen 64): gen ids + checksum identical to
  `engine-intdot/run_q3_5.txt`.
- pp128 (gen 16): gen ids + checksum identical to same-window
  engine-intdot run.
- Synthetic fallback: gen + checksum identical to engine-intdot.

## Timings [VM t1]

pp128, 3 interleaved pairs (prefill / decode tok/s):

| run | engine-prefill | engine-intdot (same window) |
|---|---|---|
| 1 | **36.45** / 10.52 | 15.85 / 10.43 |
| 2 | 34.62 / 10.81 | 16.34 / 10.26 |
| 3 | 34.92 / 10.47 | 15.09 / 10.43 |

**Prefill 2.3× engine-intdot same-window; decode unchanged**
(10.5 vs 10.4, within noise — both faster than the recorded
7.4–8.0 intdot numbers, which were a contended window).

vs ggml [VM t1] pp128: **prebuilt 27.5 → we are 1.33× faster;
source-built 61.2 → we are 0.60×** (ggml source 1.68× faster).
Portable SIMD, no AVX-512/VNNI/repack — that gap is the asm-fn /
repacked-kernel lever, not prefill structure.

Short prompts pay tail padding (a padded chunk costs ~a full
chunk): Q1 40 tok (32+8) best **25.79** vs intdot same-window
16.61; Q3 42 tok (32+10) 25.55. Chunk-local rate, pp128 run 1:
779 ms (pos 0) → 868 → 901 → 964 ms (pos 96, incl. logits) —
growth is scalar per-token attention (`exp` per tok/head/pos).

vs perf-prefill extrapolation (~52 tok/s matmat-side, 19.4
ms/token): measured 27.4 ms/token best. Gap ≈ scalar attention
(grows with pos, ~+185 ms/chunk by pos 96), norms/RoPE/SiLU,
five transposes/layer, embedding gather, full-model weight
streaming vs single-tensor bench, steal. Quantize+repack measured
in-engine: 691 ns/block (vs 458 quant-only intdot), ~0.56 ms/token
at pp128, 1.57% of step time — matches the 0.54 extrapolation.

## Files

- `engine.rt` (2,149 lines, generated), `transform.py`, `build.sh`,
  `engine_prefill`, `decode.py` (copied), `ids_q3.txt`,
  `ids_pp128.txt`
- `run_q1_{1,2,3}.txt`, `run_q1_intdot_{2,3}.txt`, `run_q3_1.txt`,
  `run_pp128_{1,2,3}.txt`, `run_pp128_intdot_{1,2,3}.txt`,
  `run_synth.txt`

Next levers: batched attention (score matmat in `[dim][T]` layout —
the pos-growing term), hidden `[dim][T]` end-to-end to kill
transposes, smaller tail handling (rep the <32 tail or a T=16
tlane), threads over row tiles.
