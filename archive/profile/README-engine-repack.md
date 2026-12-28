# engine-repack — repacked decode matvec in the engine (2026-12-26)

Machine/threads: **VM (AMD EPYC 9D64, 4 vCPU), single thread
`taskset -c 0` [VM t1]**, unproved Rattle build, real
`Qwen3-0.6B-Q4_K_M.gguf`. Interleaved pairs vs the engine-prefill
binary same-window (starting engine alternates), best = quiet
window (steal caveat, sibling convention). No Colab, nothing
published, nothing edited outside this dir (engine-prefill binary
only re-run; its logs saved here).

Run: `bash build.sh && taskset -c 0 ./engine_repack
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf "$(tr ' ' ',' <
ids_q1.txt)" 32`; benches: `python3 bench.py` (pp128 gen16 +
Q3 gen128, 3 pairs each, per-run peak RSS; summary `bench.txt`).

## Design

`archive/engine-prefill/engine.rt` copied via `transform.py`
(anchor-asserted, run by `build.sh`), which extracts the
perf-repack layouts/converters/kernels verbatim from
`../perf-repack/body.rt` (only `q4k_scale_min`→`scale_min`):
Q4_K **r64-nib** (152 B/block) + Q6_K **r32-i8** (276 B/block).

- At load, every decode matvec weight is repacked into a
  `RepStore`: per layer wq/wk/wv/wo/wgate/wup/wdown + wout
  (tied token_embd). `Weight` gains `rep_kind/rep_idx`
  (1 = r64-nib, 2 = r32-i8, 0 = fallback). Shapes that don't
  qualify (Q4 rows%64, Q6 rows%32, cols%256) keep rep_kind=0
  and use the original int-simd matvec. This model: **168 Q4 +
  29 Q6 tensors, fallback=0** (all ffn_down + token_embd are
  Q6_K, everything else Q4_K).
- **Decode loop only** dispatches to `matvec_q_rep`/`matvec_rep`
  (shared Q/K/V and gate/up quantize unchanged). **Prefill
  unchanged**: chunked tlane matmat on the original arena,
  prefill logits matvec original. Original arena is kept
  (prefill tlane + `embed_row` + F32 norms read it), so the
  repack is extra memory, see below.

## Correctness: PASS — bit-identical to engine-prefill

- Q1: gen ids `[785, 6722, 315, 9625, 374, 3070, 59604, 334,
  13, 151645]` = "The capital of France is **Paris**." +
  `<|im_end|>`; checksum and every top5 line identical to
  `archive/engine-prefill/run_q1_1.txt` (diff-verified).
- Q3 gen128 and pp128 gen16: gen ids + checksum identical to
  same-window engine-prefill runs; checksum identical across
  all 12 bench runs.

## Memory + load cost

| | bytes |
|---|---:|
| orig quant tensors (repacked set) | 390,491,136 (390.5 MB) |
| repacked r64-nib + r32-i8 | 457,668,608 (457.7 MB, +17%) |
| arena kept for prefill/embed/norms | 390,753,280 (390.8 MB) |
| **weights total resident** | **848,421,888 (848.4 MB)** |
| peak RSS, Q3 gen128 | **883.5 MB** (engine-prefill 438.6 MB) |

Repack time [VM t1] single-thread scalar converter:
**0.91–1.12 s** over the 6 bench runs (Q1 cold-ish 1.21 s),
matching perf-repack's 0.84–1.08 s extrapolation.
Load+repack (header + arena read + resolve + repack) best
**1.23 s**, up to 4.10 s in contended/page-cache-cold windows —
the variance is arena read, not repack. Dropping the arena
needs a repack-native prefill (or splitting emb/norms out);
until then decode speed costs +445 MB RSS.

## Timings [VM t1], 3 interleaved pairs

pp128 gen16 (prefill / decode tok/s, decode = 15 steps):

| run | engine-repack | engine-prefill (same window) |
|---|---|---|
| 1 | 34.84 / 24.07 | 36.36 / 10.71 |
| 2 | 35.78 / 23.82 | 35.91 / 10.33 |
| 3 | 35.72 / 24.88 | 37.90 / 10.55 |

Q3 prompt (42 tok) gen128 decode (127 decode steps, no EOS):

| run | engine-repack | engine-prefill (same window) |
|---|---|---|
| 1 | **25.50** | 10.96 |
| 2 | **25.54** | 11.02 |
| 3 | **25.41** | 10.51 |

**Decode 25.5 tok/s [VM t1], 2.32× engine-prefill same-window**
(39.2 ms/step vs 91–95). Prefill unchanged within noise
(35.7–35.8 best vs 35.9–37.9; code path identical, extra
458 MB footprint may cost a little cache).

vs ggml [VM t1]: prefill 35.8 vs **prebuilt 27.5 (1.30×)** /
source 61 (0.59×); decode 25.5 vs **prebuilt tg128 7.3
(3.5×) / source tg128 16 (1.6× faster)**. Portable SIMD only,
no AVX-512/VNNI/asm — both engines' decode now beaten on this
VM; ggml source prefill still leads.

Vs perf-repack's matvec-only ceiling (29.3–30.0 ms/token ⇒
33–34 tok/s): measured step 39.2 ms, so ~9–10 ms/token is
non-matvec (scalar attention growing with pos, norms/RoPE/
SiLU, quantize ~0.68 ms, top5+checksum over 151936 logits
per step — the last is bench-only overhead). Next levers:
vectorized/batched attention, drop top5/checksum from the
timed loop, repack-native prefill to free the arena, threads
over 64/32-row groups.

## Files

- `engine.rt` (2,545 lines, generated), `transform.py`,
  `build.sh`, `engine_repack`, `bench.py`, `bench.txt`,
  `decode.py` (copied), `ids_q1.txt`, `ids_q3.txt`,
  `ids_pp128.txt`
- `run_q1_1.txt`, `run_{pp128,q3gen128}_{repack,prefill}_{1,2,3}.txt`
