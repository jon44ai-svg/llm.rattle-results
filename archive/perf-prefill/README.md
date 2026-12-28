# perf-prefill — batched prefill matmat prototype (2026-12-26)

Unproved Rattle slice, real `Qwen3-0.6B-Q4_K_M.gguf`, single thread,
`taskset -c 0`. No Colab, nothing published, nothing edited outside
this dir. Files: `prefill_body.rt` (the new code), `transform.py`
(perf-intdot head verbatim + body → `perf_prefill.rt`), `build.sh`,
binary `perf_prefill`, `run3.txt`/`run4.txt` (final interleaved
pair; run4 = final code).

Run: `bash build.sh && taskset -c 0 ./perf_prefill
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`

## Design

T activation rows, Q8_K-quantized per row (perf-intdot quantizer,
exact vs ggml), one weight stream, `out[row*T + t]`. Four variants:

- **rep** — prefill-as-decode baseline: T × int-SIMD matvec, weight
  re-streamed per token, natural `out[t*rows + r]` layout.
  (Benching rep into transposed out handicaps it with strided
  writes — 2.8 vs 9 Gelem/s streaming; caught and fixed.)
- **naive** — row outer, column-block, unpack weight subblocks
  **once**, T inner with the existing `reduce_sum` dot per token.
  Shares weight stream + unpack; keeps horizontal reduction and
  strided activation access.
- **tlane** — SIMD lanes are **tokens** (32 at a time), activations
  repacked column-major `qs[col*T + t]` (+ `bsums`/`d` transposed).
  Weight element is a scalar broadcast, **no horizontal reduction**.
  Q4_K: i16 accumulator over 16 cols (16·15·127 = 30480 fits i16),
  widen to i32 per 32-subblock, S/M as i32 vectors. Q6_K: centered
  u−32, i16 accumulator over 8 cols (8·32·127 = 32512 fits), widen
  per 16-group, T vector. Requires T % 32 == 0.
- **tlane4** — tlane with R=4 row tile: activation load+cast shared
  across 4 rows, epilogue per token-chunk straight from S/M/T
  vectors. Rows must be % 4 (all Qwen3-0.6B matvec shapes are).

Activations: distinct pattern row per token, row 7 all-zero
(quantizer bsums case). Quantize + repack timed separately, outside
matmat timing (as ggml vec_dot treats quantization).

## Correctness (all PASS, both runs)

- Exact integer sums: tlane S/M vs scalar block fn, attn_q rows
  0–3 × 4 blocks × T=128 (2048 checks, bad=0); tlane T vs scalar,
  token_embd rows 0/9707/151645 × 4 × 128 (1536, bad=0).
- **Bit-identical f32** vs per-row matvec (same per-block epilogue
  order, so this also pins the integer sums) for naive/tlane/tlane4:
  attn_q 2048×1024 T=128 and T=32, token_embd 8192 rows T=128,
  ffn_down 1024×3072 T=128 — max_diff 0.0, bad=0 everywhere
  (2.6M outputs per run).

## Timing (best-of-rounds, variants interleaved; steal caveat)

VM steal is severe right now (load 7.7 on 4 vCPU; wall ≈ 1.5× user).
Variants are interleaved round-robin and stream bench reports
per-layer-min-sum, so best = quiet-window rate, same convention as
perf-intdot. Ranges span run3/run4.

attn_q Q4_K 2048×1024, T=128 (268 Melem):

| variant | best ms | Gelem/s | weight GB/s once | per-token-equiv GB/s |
|---|---:|---:|---:|---:|
| rep (T=1 ×128) | 29.6 | 9.05 | 0.040 | 5.1 |
| naive | 25.9–26.1 | 10.3–10.4 | 0.045 | 5.8 |
| tlane | 13.5–13.9 | 19.3–19.8 | 0.085–0.087 | 10.9–11.1 |
| **tlane4** | **11.2–12.5** | **21.5–24.0** | **0.095–0.105** | **12.1–13.5** |

Streaming 28×attn_q (33 MB, T=128, per-layer-min-sum): rep 9.0,
naive 10.0, tlane 19.6, **tlane4 23.6–24.1 Gelem/s** — tlane rates
hold when weights stream; weight bandwidth is irrelevant at T=128
(0.08 GB/s once), it is purely compute-bound.

Q6_K, T=128: ffn_down 1024×3072 — rep 4.27, naive 8.7,
**tlane 20.0–20.5**, tlane4 **4.0–4.2 Gelem/s**. token_embd
16384 rows — rep 4.1, naive 6.6, **tlane 15.9–16.2** (8 MB out
writes), tlane4 4.1. **tlane4-Q6 has a real codegen cliff**
(interleaved best-of-15, both runs; precomputing scales didn't fix
it — likely accumulator-array spilling in the 16-group loop).
Use tlane4 for Q4_K, tlane (R=1) for Q6_K; manual named-accumulator
unroll is the follow-up if Q6 R-tile is wanted.

T sweep, attn_q tlane4: T=32 → 21.8–23.9, T=64 → 22.2–24.3,
T=128 → 21.5–24.0 Gelem/s. **Chunk 32 already saturates** — no
need for large T; smaller chunks are friendlier to attention,
memory, and tail padding.

Quantize+repack (T=128, cols=1024, best): quantize 211 µs
(1.65 µs/token, 413 ns/block — matches perf-intdot; includes Vec
alloc per call, engine buffer reuse will do better), repack
142 µs (1.11 µs/token, 0.93 GB/s scalar transpose).

Why naive only gains +15% on Q4 but 2× on Q6: Q4's matvec dot is
already cheap and `reduce_sum` dominates; sharing the unpack
doesn't remove it. Q6's unpack is the expensive part, so sharing
it pays. tlane removes both the unpack-per-token and the
horizontal reduction — that's the whole win. Note the honest
comparison: 24 Gelem/s portable-SIMD matmat vs ggml's AVX-512/VNNI
repacked mul_mat on this VM would still lose badly; this is about
closing the prefill-as-decode gap inside the portable path, and
the same T-lane layout is what a proved `asm fn` version would
want (broadcast weight, token-vector activations).

## Whole-model prefill extrapolation (pp128)

Per-token matmat elems excl. logits: Q4_K 381.7M + Q6_K layers
58.7M (token_embd 155.6M runs **once per chunk** for last-token
logits, ~27 ms/128 tok, negligible) = 440.4M.

| path | Q4 Gelem/s | Q6 Gelem/s | ms/token | tok/s |
|---|---:|---:|---:|---:|
| **tlane4 Q4 + tlane Q6** | 24.0 | 20.0 | 18.8 | **53** |
| tlane both | 19.8 | 20.0 | 22.2 | 45 |
| naive | 10.35 | 8.75 | 43.6 | 23 |
| rep (cache-flattered tensor rate) | 9.05 | 4.27 | 55.9 | 18 |

Plus quantize+repack: 200,704 distinct input cols/token
(7168/layer: QKV share 1024, attn_out 2048, gate/up share 1024,
down 3072) × (1.65+1.11) µs per 1024 cols ≈ **0.54 ms/token**
(~3%). Total ≈ **19.4 ms/token ⇒ ~52 tok/s pp128 matmat-side**,
2.48 s per 128-token chunk, vs engine-intdot measured
prefill-as-decode **12.45 tok/s** — **~4.1×**, before batched
attention/norms/RoPE (separate slice; at T=128 attention FLOPs
are small next to 440M MAC/token but the engine's scalar exp/powf
path must not be run per-token-per-head naively).

## Engine integration design

- **Chunk T=32** (pad tail to 32 with zero activations, or rep the
  <32 tail): same Gelem/s as 128, actsT ≤ 96 KB at cols=3072,
  out ≤ 384 KB at rows=3072, attention tiles stay small.
- **Hidden layout `[dim][T]` end-to-end in prefill.** Matmat
  naturally emits `out[row][t]`; don't transpose back per matmat
  (scalar transpose ≈ repack cost, ~9% of matmat). Instead:
  RMSNorm accumulates per-token sums as f32 vectors over dim
  (lanes = tokens, contiguous), RoPE operates on row pairs × T
  vector, Q/K/V land as `[head_dim][T]` per head — exactly the
  layout causal score matmat wants, gate/up SiLU·mul is
  elementwise in-layout. The one strided consumer is the Q8_K
  quantizer reading a token's column; quantize-then-repack
  (measured, ~1% ) avoids touching it: quantizer reads
  `[dim][T]` columns (strided, once per input) or a 32×dim tile
  transpose feeds it — measure in the engine slice.
- **Kernels**: Q4_K tlane4, Q6_K tlane; remainder rows (none in
  Qwen3-0.6B) fall back to tlane/rep. Logits: single matvec on
  last position only. Embedding: row gather into `[dim][T]`.
- **Buffers reused** across layers/chunks (acts, actsT, out, wu/wc
  scratch): quantize bench above includes allocation.
- **Threads later**: row-tile (4 rows × chunk) is the natural work
  unit to split across threads; actsT is read-shared.
- Numerics: bit-identical to current engine-intdot per-token path
  (same Q8_K activations, same integer sums, same epilogue order),
  so prefill chunking cannot change generated ids vs
  prefill-as-decode — a strong regression gate for the engine slice.
