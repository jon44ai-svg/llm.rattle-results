# llm.rattle transformer wiring — design (2026-12-26 overnight)

Scope: Qwen3 dense decoder (RMSNorm, RoPE, GQA, SwiGLU), Q4_K/Q6_K
weights, batch-1 decode, x86-64-v3 (Jon's Ryzen 5 3450U / WSL2 class).
Design only — no code, no Colab, q4k-asm crate untouched.
Companion pieces (other dirs): GGUF loader, tokenizer, Q6_K kernel,
QA/bench harness. This doc defines the contracts between them.

**Unverified flag:** every shape/config number below is from memory of the
Qwen3 family, *not* read from a GGUF header or `config.json` in this
session. Parameter totals computed from them land on 0.596B / 1.720B,
which matches the model names — good sign, not proof. First implementation
step is asserting each number against the actual GGUF metadata
(`qwen3.*` keys + tensor shapes) and failing loudly on mismatch.
Design rule that follows: **nothing hard-codes a shape**; all dims come
from a `Config` struct populated by the loader, kernels take runtime
dims with divisibility requires. The two models then differ only in
`Config` values.

---

## 1. Config and tensor shapes

| field | Qwen3-0.6B | Qwen3-1.7B | notes |
|---|---:|---:|---|
| hidden `H` | 1024 | 2048 | |
| layers `L` | 28 | 28 | |
| query heads `nq` | 16 | 16 | |
| KV heads `nkv` | 8 | 8 | GQA group = nq/nkv = 2 |
| head_dim `D` | 128 | 128 | decoupled: `nq*D ≠ H` for 0.6B |
| intermediate `I` | 3072 | 6144 | SwiGLU |
| vocab `V` | 151936 | 151936 | |
| RoPE theta | 1,000,000 | 1,000,000 | full `D`, NeoX rotate-half |
| RMSNorm eps | 1e-6 | 1e-6 | |
| tied embeddings | yes | yes | output proj = embedding matrix |
| biases | none | none | no attn/MLP bias anywhere |
| QK-norm | yes | yes | per-head RMSNorm on q,k before RoPE |
| max context (train) | 40960 | 40960 | we cap far lower, §7 |
| EOS ids | 151643 / 151645 | same | `<\|endoftext\|>` / `<\|im_end\|>`, unverified |

Per-layer tensors (row-major `[out, in]`, matvec `y = W·x`):

| tensor | shape 0.6B | shape 1.7B | type in Q4_K_M* |
|---|---|---|---|
| `attn_norm` | [1024] | [2048] | F32 |
| `attn_q` | [2048, 1024] | [2048, 2048] | Q4_K |
| `attn_k` | [1024, 1024] | [1024, 2048] | Q4_K |
| `attn_v` | [1024, 1024] | [1024, 2048] | Q4_K or Q6_K* |
| `attn_q_norm` | [128] | [128] | F32 |
| `attn_k_norm` | [128] | [128] | F32 |
| `attn_output` | [1024, 2048] | [2048, 2048] | Q4_K |
| `ffn_norm` | [1024] | [2048] | F32 |
| `ffn_gate` | [3072, 1024] | [6144, 2048] | Q4_K |
| `ffn_up` | [3072, 1024] | [6144, 2048] | Q4_K |
| `ffn_down` | [1024, 3072] | [2048, 6144] | Q4_K or Q6_K* |
| `token_embd` | [151936, 1024] | [151936, 2048] | Q6_K (typical)* |
| `output_norm` | [1024] | [2048] | F32 |
| `output` | = `token_embd` (tied) | = `token_embd` | — |

\* Q4_K_M is a *recipe*, not a uniform type: llama.cpp's quantizer puts
some tensors (historically `attn_v`, `ffn_down` in a subset of layers,
and the embedding) in Q6_K and the rest in Q4_K; exact assignment varies
by llama.cpp version and model. **Therefore the matvec API dispatches on
per-tensor type tag from the GGUF directory; the transformer never
assumes which.** Same for a possible separate `output.weight` if a given
GGUF unties it — loader exposes `output` as its own tensor handle,
aliasing `token_embd` when absent.

Parameter accounting (computed, §header): 0.6B = 28×15.73M layers
(attn 6.29M + MLP 9.44M) + 155.6M embedding = 596.0M. 1.7B =
28×50.33M (12.58M + 37.75M) + 311.2M = 1720.5M. Note the embedding /
logits matvec is 26% (0.6B) / 18% (1.7B) of all per-token weight
traffic — it is not a rounding error, and its Q6_K-ness matters.

All `in` dims (1024/2048/3072/6144) are multiples of 256, so every
matvec row is a whole number of Q4_K/Q6_K/Q8_K blocks (4/8/12/24
blocks). No tail handling anywhere in the hot path; assert at load.

## 2. Exact per-layer math

State: residual stream `x ∈ f32[H]`, position `pos` (0-based), KV cache
per layer (§5). One decode step, token id `t`:

```
x = embed_row(t)                      # dequant one row of token_embd -> f32[H]
for layer in 0..L:
    # --- attention block (pre-norm) ---
    h  = rmsnorm(x, attn_norm)                    # f32[H]
    q  = Wq·h          # [nq*D]  = [2048]
    k  = Wk·h          # [nkv*D] = [1024]
    v  = Wv·h          # [nkv*D] = [1024]
    for each head j in 0..nq:  q_j = rmsnorm(q_j, attn_q_norm)   # over D, weight [D]
    for each head j in 0..nkv: k_j = rmsnorm(k_j, attn_k_norm)
    q = rope(q, pos);  k = rope(k, pos)           # v NOT roped
    cache[layer].append(k, v, pos)
    for each query head j:                        # GQA: kv head j/2
        scores[s] = (q_j · K[j/2, s]) / sqrt(D)   # s = 0..pos, causal by construction
        p = softmax(scores)                       # f32, max-subtracted
        out_j = Σ_s p[s] * V[j/2, s]              # [D]
    x = x + Wo·concat(out_j)                      # [H]
    # --- MLP block (pre-norm) ---
    h = rmsnorm(x, ffn_norm)
    g = Wgate·h;  u = Wup·h                      # [I] each
    a[i] = silu(g[i]) * u[i]                     # silu(z)=z/(1+exp(-z))
    x = x + Wdown·a                               # [H]
logits = Wout · rmsnorm(x, output_norm)           # [V], Wout = token_embd rows
next = argmax(logits)                             # greedy first; sampling later
```

Details that are easy to get wrong (each is a known Qwen3/llama.cpp
trap; each gets a unit test against a Python reference):

1. **RMSNorm**: `y[i] = x[i] * w[i] / sqrt(mean(x²) + eps)`, mean over
   the normed dim, no mean subtraction, no bias. Accumulate `Σx²` in
   f32 (f64 accumulator optional; llama.cpp uses f32 — match f32 for
   bit-closeness, tolerance-test either way).
2. **QK-norm before RoPE**, per head over `D=128`, same `attn_q_norm`
   weight for every head. Skipping it (Qwen2 habit) still "runs" and
   produces degraded text — classic silent bug. Test: single-layer
   logits vs reference.
3. **RoPE NeoX style**: pairs are `(i, i+D/2)` for `i in 0..D/2`, not
   interleaved `(2i, 2i+1)`. `freq_i = theta^(-2i/D)`,
   angle `= pos * freq_i`, rotate:
   `y[i] = x[i]·cos − x[i+D/2]·sin`,
   `y[i+D/2] = x[i+D/2]·cos + x[i]·sin`.
   Precompute cos/sin table `[max_ctx][D/2]` f32 at startup
   (512×64×4B×2 = 256 KiB at ctx 512; compute in f64, store f32).
4. **Scale** `1/sqrt(D) = 1/sqrt(128) ≈ 0.0883883` applied to scores
   (or pre-folded into q — fold into q once, saves per-score multiply;
   but then q in cache-debug dumps differs from reference; do scores
   first, fold later if profiling says so).
5. **GQA mapping**: query head `j` reads KV head `j / (nq/nkv) = j/2`
   (contiguous grouping, llama.cpp convention). Verify against
   reference — interleaved mapping is the other plausible convention.
6. **SwiGLU order**: `silu(gate) * up`, gate and up are separate
   tensors (not a fused `[2I, H]` split — GGUF Qwen3 stores separate;
   loader asserts).
7. **Embedding row dequant**: tied output means embedding rows are
   Q6_K (typical); embedding lookup = dequantize one row to f32
   (1024/2048 values), no scaling factor (Qwen3 has none; some
   architectures scale by sqrt(H) — not this one, verify).
8. **No final-logit softcap, no attention logit softcap** (that's
   Gemma). Plain softmax.

## 3. Matvec core: Q4_K / Q6_K × Q8_K

Decode is memory-bound matvec: stream each weight once per token,
~0.40 GB (0.6B Q4_K_M, est.) / ~1.1 GB (1.7B) per token. At the
3450U's realistic ~15–25 GB/s effective (dual-channel DDR4, unverified
for Jon's exact DIMMs) the ceiling is roughly 40–60 tok/s (0.6B) /
14–22 tok/s (1.7B) single-stream; llama.cpp baselines from memory
(phone CPU Qwen3-0.6B Q4_K_M tg128 24.54 tok/s; PC figures in topic
files) say a correct implementation lands well under ceiling.
Kernel GB/s is therefore *the* metric: Tier-0 measured portable Simd
Q4_K 2.578 GB/s vs ggml AVX2 11.4 GB/s — at 2.6 GB/s the 0.6B model
decodes at ~6 tok/s regardless of wiring quality. Wiring must not add
a second bottleneck on top of the kernel.

Block formats (256 weights/block, ggml layouts — verify against
loader/tier0 reference vectors, which already encode these):

- **Q4_K, 144 B**: `d` f16, `dmin` f16, 12 B packed 6-bit sub-scales/
  mins (8 subblocks × 32), 128 B nibbles. Weight:
  `w = d·sc_j·q − dmin·m_j`, `q ∈ 0..15`.
- **Q6_K, 210 B**: `ql` 128 B, `qh` 64 B, `scales` 16×i8, `d` f16.
  Weight: `w = d·sc_j·(q − 32)`, `q ∈ 0..63`, 16 subblocks × 16.
- **Q8_K activation, 292 B** (ggml `block_q8_K`): `d` f32, `qs` 256×i8,
  `bsums` 16×i16 (sum of each 16-group). Quantize per 256-block:
  `d = max|a| / 127`, `qs[i] = round(a[i]/d)` clamped to −127..127
  (ggml uses round-to-nearest via `nearbyint`; match or tolerance-test).

Dot-product algebra (why integer S/M/T from Tier-0 is the right seam):

- Q4_K×Q8_K per block: `Σ w_i a_i ≈ d_w·d_a·S − dmin·d_a·M` where
  `S = Σ_j sc_j·(Σ_{i∈j} q_i·qs_i)`, `M = Σ_j m_j·bsum_j'` (bsums
  regrouped to 32-groups). Integer-exact `S, M`; two f32 multiplies
  per block finish it.
- Q6_K×Q8_K per block: `≈ d_w·d_a·T`,
  `T = Σ_j sc_j·(Σ_{i∈j} (q_i−32)·qs_i)`, integer-exact.
- So a matvec row = loop over blocks accumulating **f32** partials
  `acc += d_w·d_a·S − …`. Accumulation order differs from ggml →
  results differ in last ulps; correctness criterion is tolerance
  vs reference (rel. err ~1e-5), never bit-equality, except the
  integer `(S, M, T)` layer which *is* bit-exact and proved/tested
  as such.

**Activation reuse**: quantize each matvec *input* once, share across
consumers of the same `h`: Q/K/V share one Q8_K buffer of `h_attn`;
gate/up share `h_ffn`. Per layer: 4 quantizations (attn-in, attn-out
input, ffn-in, ffn-down input) + 1 for logits. Quantization cost is
`O(H)` per buffer vs `O(H·out)` matvec — negligible if not stupid
(scalar loop fine, §4).

**Tiling / scheduling** (single-thread first):
- Row-at-a-time, blocks inner, is the baseline; weight stream is
  purely sequential per tensor → hardware prefetcher happy.
- Improvement axis 1: process 2–4 rows interleaved per pass over the
  activation blocks (activation stays in L1/L2, more independent
  maddubs chains hide latency). This is ggml's main trick beyond the
  inner kernel. Design the matvec signature so row-tile width is a
  parameter, not a rewrite: `matvec(W, act_q8, out, rows)`.
- Improvement axis 2: threads split by output rows (each thread owns
  disjoint `out` slice, reads shared activation). Blocked on unknown
  Rattle std threading (§8). Decode at 0.6B is bandwidth-bound;
  4C/8T helps only until DRAM saturates — expect ≤2–3×, measure.
- Prefill: batch-1 design treats prefill as repeated decode steps
  (correct, slow: prompt of 128 tokens = 128 full weight streams).
  Real prefill wants matmat (weight block × many activation columns,
  dequant-once). Explicitly **out of scope for slice 1** (§7); the
  seam is `forward(token, pos)` vs a later `forward_batch(tokens)`.

## 4. Kernel inventory beyond `maddubs_dot`

Hot = share of decode time at ctx ≤512. Everything except matvec is
`O(H)` or `O(ctx·nq·D)` per layer vs matvec `O(params)` — at ctx 512
attention score/AV work is 28 layers × 16 heads × 512 × 128 ≈ 29M MAC
vs 596M matvec MAC (0.6B): ~5%, growing linearly with ctx; crossover
where attention ≈ matvec is ctx ≈ 10k (0.6B). So: matvec quality
decides tok/s; the rest must merely not be pathological (scalar f32
loops at ~1–3 GFLOP/s effective are fine; anything with a division or
`exp` per element needs care).

| # | kernel | shape (0.6B / 1.7B) | freq/token | impl | proof |
|---|---|---|---|---|---|
| 1 | `q4k_block_dot` (S,M) | 144B×292B→2×i32 | ~1.5M / 4.3M blocks* | **asm fn** (stage B) | exact ℤ spec |
| 2 | `q6k_block_dot` (T) | 210B×292B→i32 | embed+some layers | **asm fn** or portable Simd first | exact ℤ spec |
| 3 | `matvec_q4k/q6k` row loop + f32 scale-accumulate | rows×blocks | 7/layer + logits | plain Rattle loop over #1/#2 | bounds/totality; tolerance test |
| 4 | `quantize_q8k` | f32[256]→292B | ~5×(H..I)/256 per layer | plain Rattle (scalar; Simd if free) | range spec: qs∈[−127,127], bsums exact |
| 5 | `rmsnorm` | f32[H] (+[D] QK-norm) | 2/layer + 24 head-norms + final | plain Rattle scalar/Simd f32 | totality + no-NaN given finite in; tolerance test |
| 6 | `rope_apply` | f32[nq·D], f32[nkv·D] | 2/layer | plain Rattle scalar | rotation is norm-preserving (spec-able); tolerance test |
| 7 | `attn_scores` q·K rows | [nq][ctx] dots of D=128 | 1/layer | plain Rattle; Simd f32 dot if codegen good | tolerance test |
| 8 | `softmax` | f32[ctx] × nq | 1/layer | plain Rattle, max-subtract, `exp` | output ∈[0,1], Σ≈1 (tolerance); test |
| 9 | `attn_av` p·V | [nq][D] weighted sum | 1/layer | plain Rattle | tolerance test |
| 10 | `silu_mul` | f32[I] | 1/layer | plain Rattle, `exp` per elem (3072/6144) | tolerance test; approx only if profiled |
| 11 | `residual_add` | f32[H] | 2/layer | plain Rattle (fuse into matvec epilogue later) | trivial exact-ish |
| 12 | `embed_row_dequant` | Q6_K/Q4_K row→f32[H] | 1 | plain Rattle scalar dequant | exact vs block formula |
| 13 | `argmax` (+later top-k/temp sampling) | f32[V] | 1 | plain Rattle scalar | exact spec easy |
| 14 | cos/sin table build | [ctx][D/2] | startup | plain Rattle, f64→f32 | tolerance vs libm |
| 15 | f16→f32 (block `d`, `dmin`) | scalar | per block in #3 | bit-twiddle or F16C; **check std support** | exact spec (all 65536 inputs testable) |

\* blocks/token ≈ params/256 ≈ 2.33M (0.6B) total across Q4_K+Q6_K.

Notes per kernel:

- **#1/#2 dequant+scale**: nibble unpack + sub-scale extraction is
  where ggml spends its non-maddubs instructions. Stage-B asm
  (`q4k_block` over fixed arrays, per crate-design-asm.md) folds
  unpack into vector ops (`vpshufb`/`vpand`/`vpsrl`) and broadcasts
  scales; the f32 finish (`d_w·d_a·S − dmin·d_a·M`) stays in Rattle
  (#3) — asm returns integers only. That boundary is deliberate:
  integer asm is exactly specifiable; float asm is a proof swamp.
- **#4 quantize**: needs `max`, divide, round-to-nearest-even-or-away
  (match ggml `nearbyint` semantics or accept ±1 qs differences —
  downstream tolerance absorbs it, but then integer S/M no longer
  matches ggml's for the same input; our own reference must use our
  rounding). Scalar 256-loop × ~25 blocks/layer is noise.
- **#5/#6/#10 float elementwise**: first check what portable Simd
  f32 codegen actually emits (Tier-0 only measured integer Simd).
  If scalar, still fine at these sizes (~50k exp/token for silu at
  1.7B worst case — measure; a polynomial exp approx is a later,
  separately-toleranced change, not slice 1).
- **#7/#9 attention**: layout of KV cache (§5) decides whether these
  are contiguous dots or strided gathers. Design cache for #7/#9,
  not for append convenience.
- **#15 f16**: 3450U has F16C; whether Rattle exposes f16 type /
  conversion intrinsic is unknown (§8). Pure-integer bit-twiddle
  fallback is ~15 lines and exactly provable — no blocker either way.

## 5. KV cache

Layout choice: `[layer][kv_head][pos][D]`, K and V separate arrays,
f16 storage (convert on append / on read) vs f32.

- Size: identical for both models (same L, nkv, D): f16 =
  2(K,V)×8×128×2B×28 = **112 KiB/token** → ctx 512: 56 MiB,
  ctx 4096: 448 MiB. f32 doubles it. 3450U machine has 16 GB —
  f32 at ctx ≤1024 (224 MiB) is affordable and removes f16
  conversion from #7/#9 inner loops; f16 halves attention memory
  traffic, which only matters at long ctx where attention rivals
  matvec. **Slice 1: f32, ctx cap 1024. Revisit f16 when ctx >1024
  or attention profiles hot.**
- Access pattern: append writes `K[layer][*][pos][:]` (8 heads ×
  128 contiguous f32 = 4 KiB per layer-token, strided by head);
  scores read `K[layer][h][0..pos][:]` row-contiguous per position —
  dot(q, K[h][s]) is contiguous in D. AV reads V rows likewise.
  This layout makes both inner loops unit-stride; append stride is
  irrelevant (4 KiB/token total).
- Alternative `[layer][pos][kv_head][D]` (llama.cpp-ish) makes append
  contiguous but scores stride by `nkv·D` between positions — worse
  for us since we read the whole cache every token and append once.
- Invariants to state in types/contracts: `pos < ctx_cap`;
  positions `> pos` never read (causality is structural in decode —
  no mask needed); cache reset = `pos := 0`, no clearing.
- Prefill-as-decode fills cache identically; no separate path.

## 6. Precision plan

- **Activations f32 everywhere** (residual, norms, attention, MLP).
  No f16/bf16 activation path in slice 1; the residual stream in f32
  matches llama.cpp CPU behavior and removes a class of drift bugs.
- **Weights**: Q4_K/Q6_K as stored; never dequantized wholesale
  (that would be 2.4/6.9 GB f32 and destroy bandwidth). Dequant
  exists only inside block-dot algebra and embedding-row lookup.
- **Activation quant**: Q8_K per matvec input (§3), re-quantized at
  each of the 4–5 points per layer. Error introduced ≈ ggml's own;
  this is the same numerics llama.cpp ships, so quality parity is
  expected, not hoped for.
- **Accumulation**: integer exact inside block; f32 across blocks
  (≤24 blocks/row — error trivial); f32 across ctx in softmax/AV
  (ctx ≤1024, pairwise not needed); f32 `Σx²` in RMSNorm over
  ≤6144 elems fine, f64 if reference-matching demands.
- **exp/sqrt**: std libm-quality f32/f64. Softmax/silu in f32;
  RoPE table built in f64.
- **Validation tolerances** (vs Python/llama.cpp reference, same
  GGUF): per-layer hidden state rel. L2 err < 1e-4 after 1 token;
  logits top-1 agreement on test prompts; greedy 32-token continuation
  exact-match on at least one prompt (greedy divergence after a
  near-tie logit is acceptable if top-2 gap < 1e-3, documented).

## 7. Smallest end-to-end slice that answers basic questions

Definition of done for the slice: hard-coded chat-templated prompt
token ids for e.g. "What is the capital of France?" → greedy generate
≤64 tokens → token ids printed (detokenized by the tokenizer piece
when it lands; ids + a tiny hard-coded id→string table for expected
answer tokens suffices to *verify* before that). 0.6B only, ctx 512,
single thread, f32 KV.

Staged, each stage independently verifiable (do not skip):

- **S0 — one layer, synthetic weights.** Forward one layer on random
  small dims (H=256, D=64, nq=4, nkv=2, I=512) with f32 weights and a
  plain f32 matvec (no quant). Compare every intermediate (h, q, k,
  v, post-norm, post-RoPE, scores, p, out, mlp) vs Python reference.
  Catches: QK-norm order, RoPE pairing, GQA mapping, SwiGLU order.
  ~This is where the bugs are; quant kernels are already tested.
- **S1 — full forward, real GGUF, one token.** Loader + Q4_K/Q6_K
  matvec (portable Simd / scalar block-dot acceptable) + all layers +
  logits. Check: top-5 logits for a fixed prompt's last position vs
  llama.cpp (`llama-cli` logit dump or Python gguf+torch dequant
  reference). Catches: shape/config errors, tensor-name mapping,
  tied-embedding handling, scale algebra.
- **S2 — greedy loop + KV cache.** Prefill-as-decode over hard-coded
  prompt ids, then 64 greedy steps with cache. Check continuation vs
  llama.cpp greedy same prompt. This is the "answers basic questions"
  milestone (0.6B Q4_K_M quality: short factual QA yes, reasoning
  mostly no — set expectations accordingly).
- **S3 — speed pass.** Swap block-dot to proved asm (#1, then #2),
  row-tiling, measure tok/s prefill/decode vs llama.cpp same machine/
  model/quant. Only now do threads / f16 KV / matmat prefill enter.
- **S4 — tokenizer + sampling + chat template** (other dirs' work
  plugs in here): BPE encode/decode, temp/top-p, stop strings.

Explicitly not in slice: batching, matmat prefill, speculative
decoding, grammar, multi-turn state reuse beyond cache reset,
1.7B-specific anything (it should just work via Config; test after
0.6B answers).

## 8. Proof strategy per kernel

Principle: **prove exactly what is integer and hot; contract-and-test
what is float.** Float exact-equality specs against libm `exp`/`sqrt`
are either false or a research project; pretending otherwise wastes
the overnight budget. No weakened contracts, no axioms/holes — the
honest float contract is bounds + totality + finite-in/finite-out,
with numeric accuracy carried by reference-vector tests.

| component | asm fn? | spec | evidence |
|---|---|---|---|
| `maddubs_dot` (exists, in fix loop) | yes | exact ℤ dot, AllU4/AllQ8 requires | AnTT proof + bench |
| `q4k_block_dot` (S,M) | yes, stage B | exact ℤ S,M from 144B/292B arrays | AnTT proof; 257-block vectors |
| `q6k_block_dot` (T) | yes if Q6_K share profiles hot; portable Simd until then | exact ℤ T | proof or vectors first |
| `quantize_q8k` | no (plain Rattle) | qs range, bsums = group sums, `|a − d·qs| ≤ d/2 + ε` | contract + vectors; proof of range/bsums plausible cheap |
| matvec row loop | no | totality, out length, finite-out given finite scales | contracts; tolerance vs reference |
| rmsnorm / rope / softmax / silu / attn | no | totality, shape, bounds (softmax p∈[0,1]; rope preserves per-pair norm² up to rounding — state with tolerance or not at all) | reference vectors per kernel (Python-generated, fixed seeds) |
| KV cache append/read | no | `pos < cap`, read-after-write identity for written positions | type/contract; S2 greedy match |
| f16→f32 | no | exact IEEE conversion | exhaustive 65536-case test; proof if cheap |
| argmax | no | result ∈ argmax set (first-max tie-break) | exact spec, easy proof or test |
| whole forward | no | totality given Config invariants (dims %256, nq%nkv=0, pos<cap) | S0/S1/S2 reference matches |

Cost driver to respect: proved builds are ~32 min cold on Colab
(warm-cache dependent). Keep proved surface *small and stable* —
asm kernels in their own crate, transformer wiring in unproved/
lightly-contracted crates that call them — so wiring iteration never
re-triggers theorem checking of the kernel crate, and kernel proofs
never wait on wiring churn. If Rattle crate granularity forces
re-checking dependents, that is a schedule risk to measure early
with a dummy dependent crate.

## 9. LOC / time estimate (realistic, one agent + Jon review)

Rattle LOC, excluding loader/tokenizer/QA harness (separate dirs)
and excluding AnTT proof text:

| piece | LOC | time |
|---|---:|---|
| Config + tensor table wiring (loader interface) | 150–250 | 1–2 h |
| Block-dot Rattle reference + matvec row loops (Q4_K+Q6_K) | 250–400 | 2–4 h |
| quantize_q8k + f16→f32 | 100–150 | 1 h |
| rmsnorm/rope/softmax/silu/attn/residual/argmax | 300–450 | 2–4 h |
| KV cache + forward + greedy loop + main | 300–450 | 2–4 h |
| Python reference + vector gen + compare harness | 300–500 (Python) | 2–3 h |
| **Slice S0–S2 total** | **~1.4–2.2k** | **~10–18 h focused** |
| Stage-B asm q4k_block proof (beyond maddubs_dot) | 200–400 AnTT+asm | 4–12 h, high variance |
| q6k asm (if needed) | similar | 4–10 h |
| Row-tiling + threads + f16 KV (S3) | 300–600 | 4–8 h + bench cycles |

Caveats: estimates assume Rattle std has f32 math (`exp`, `sqrt`),
file IO / mmap or read-into-memory for a ~400 MB GGUF, and Vec-like
buffers — all unverified (§10). Each missing std piece adds hours
and possibly a design detour. Proved-build latency (Colab warm
cache) taxes every asm iteration; budget bench cycles in wall-clock,
not just coding time. Whole-engine figure from prior research
(~4.5–6.5k LOC incl. loader/tokenizer) remains consistent.

## 10. Blockers / unknowns to resolve first

1. **Config numbers unverified** (header flag). Resolve: dump GGUF
   metadata + tensor directory for the actual Qwen3-0.6B Q4_K_M file;
   diff against §1. Also confirm Q4_K_M per-tensor type assignment
   and whether `output.weight` exists separately.
2. **Rattle std surface**: f32/f64 `exp`/`sqrt`/`sin`/`cos`,
   f16 type or conversion, file read of ~400 MB, allocation of
   56–224 MiB KV cache, threads. Each is a 10-minute spike program;
   do them before wiring, not during.
3. **Portable Simd f32 codegen quality** (only integer Simd measured:
   2.578 GB/s Q4_K). Determines whether #7/#9/#10 need asm attention
   (they shouldn't at ctx ≤512 even scalar — verify by S1 profile).
4. **maddubs_dot gate**: if proved asm benches at portable-Simd level
   (~2.6 GB/s ⇒ ~6 tok/s at 0.6B), wiring still proceeds (correctness
   milestone stands) but the speed story changes; S3 priorities
   invert toward row-tiling/threads. Decision point, not a blocker
   for S0–S2.
5. **Crate/proof rebuild granularity** (§8): does touching wiring
   re-check kernel theorems? Measure with dummy crate before
   structuring the workspace.
6. **Reference oracle**: need llama.cpp (or Python gguf dequant +
   torch/numpy forward) producing per-layer intermediates + logits
   for the same GGUF. Python dequant reference is self-contained and
   preferred for S0/S1; llama.cpp greedy continuation for S2.
7. **Chat template token ids** for the S2 hard-coded prompt: derive
   from tokenizer piece or llama.cpp `--verbose-prompt`; do not
   hand-guess ids.
