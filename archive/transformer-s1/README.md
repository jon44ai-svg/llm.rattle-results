# Transformer S1 — synthetic multi-layer forward + KV cache + greedy decode (2026-12-26)

Wiring template between S0 (one layer) and real-GGUF S1/S2 in
`~/workspace/llm.rattle/transformer/DESIGN.md` §2/§5/§7. Unproved
local build only; no Colab, nothing published.

## Shape (dims are consts in `s1.rt`, env in `ref.py`, marked synthetic -> Qwen3-0.6B)

H=64->1024, D=32->128 (**NQ*D=128 != H**, decoupled as in the real
0.6B), NQ=4->16, NKV=2->8 (GQA group 2), I=192->3072, V=128->151936,
L=3->28 (tested 2/3/4), CTX cap 64. RoPE theta=1e6 NeoX rotate-half,
RMSNorm eps=1e-6, per-head QK-norm **before** RoPE, SwiGLU
`silu(gate)*up`, tied embeddings (logits = emb rows), no biases,
causal-by-construction KV cache `[L][NKV][CTX][D]` f32, prefill-as-
decode over prompt `[3,17,42,5]`, then greedy argmax fed back for
20 generated tokens (23 fed positions, logits checked every step).

Structure chosen for scaling, not just passing: all weights in ONE
flat f32 blob addressed by `(offset, rows, cols)` (the GGUF tensor-
table seam), `matvec_into(w, off, x, y, rows, cols)` writing into
preallocated activation buffers (no per-token allocation in forward
except `head_norm_inplace` scratch — see below), layer weight cursor
walked from the documented layout. Weights synthetic via the S0 LCG
spec (f32 generation, f64 Python oracle, f32 Rattle).

- `ref.py` — oracle; `NEG=skip_qknorm|gqa_interleave|rope_interleaved`
  negative controls. Seed chosen by scan for varied greedy sequence +
  healthy top-2 gaps (random tied-embedding nets usually collapse to
  one repeated token).
- `s1.rt` — Rattle mirror. Note: `gen` is a reserved/unsupported
  keyword in this Rattle — variable is `generated`.
- `compare.py` — exact step/argmax/gen match + logits tolerances
  (max_abs<=2e-5, rel-L2<=1e-5, S0 tolerances).
- `run.sh` — L=3/2/4 (sed const + `L=` env) + 3 negative controls.
  `build.sh` — same unproved crate wiring as S0.

## Results (VM, 2026-12-26, `bash run.sh` ~12 s total incl. 3 builds)

| L | greedy tokens (20, exact match) | logits max_abs | rel-L2 | oracle min top2 gap |
|---|---|---|---|---|
| 3 | 66 66 20 74 109×10 23×6 | 1.19e-6 | 5.3e-7 | 0.0175 |
| 2 | 96 37×19 | 9.5e-7 | 3.9e-7 | 0.0360 |
| 4 | 66×7 112×5 73×8 | 1.15e-6 | 5.5e-7 | 0.0763 |

All PASS: tokens exact for 20 steps (>=16 required), 2,944 logits
per config within tolerance, gap >> f32 error so exactness is not a
near-tie accident. Negative controls all correctly FAIL (skip
QK-norm, interleaved GQA mapping, interleaved RoPE pairing each
diverge in tokens) — harness catches DESIGN traps #2/#5/#3 at
multi-layer/greedy level, not just per-stage. Binary runs in ~10 ms.

## What breaks / must change scaling to H=1024, L=28, V=151936

1. **Weight storage**: flat `Vec<f32>` = 2.2 GiB at 596M params and
   destroys bandwidth. Replace `gen_weights` with GGUF mmap/read +
   tensor table `(byte_offset, type_tag, rows, cols)`; offsets become
   bytes, not f32 indices. Consts become a runtime `Config` from GGUF
   metadata (DESIGN: nothing hard-codes a shape; assert NQ%NKV==0,
   in-dims %256 for K-quant blocks, pos<CTX, tok<V). Buffer sizes then
   computed at startup — all activation buffers stay trivial
   (logits 151936 f32 = 594 KiB, I=3072, scores CTX).
2. **Matvec interface**: `matvec_into(&[f32], off, x, y, rows, cols)`
   must become dispatch on per-tensor type (Q4_K/Q6_K x Q8_K, DESIGN
   §3): signature needs weight byte-slice + type tag + pre-quantized
   Q8_K activation (quantize `h` once, share across Q/K/V and
   gate/up — currently each matvec re-reads f32 `h`). Add row-tile
   width / thread split parameters; scalar f32 inner loop is
   ~596M MAC/token vs asm block-dot — kernel GB/s decides tok/s.
   Embedding lookup row-copy becomes Q6_K row dequant; tied logits
   matvec is 26% of per-token weight traffic, not a detail.
3. **KV cache**: same layout scales, size does not forgive: f32 =
   224 KiB/token at L=28/NKV=8/D=128 -> 112 MiB at ctx 512, 224 MiB
   at 1024 (DESIGN §5 slice-1 choice; f16 halves it, revisit >1024).
   Attention work O(L*NQ*ctx*D) ~5% of matvec at ctx 512, crossover
   ~ctx 10k — scalar loops fine until then.
4. **Per-token waste in this template**: `rope_inplace` recomputes
   powf+sin+cos per head per pair (43k trig/token at real dims) —
   precompute cos/sin table `[CTX][D/2]` once (256 KiB at ctx 512),
   share q/k. `head_norm_inplace` allocates 2 scratch Vecs per call
   (56 allocs/token at L=28) — hoist one D-scratch buffer.
   `println!` logits dump (V lines/step) is debug-only.
5. **Decode loop**: no EOS stop, no sampling, prompt hard-coded;
   prefill-as-decode streams all weights per prompt token (matmat
   prefill is the later seam, DESIGN §3). Argmax scalar over 151936
   is fine. Scale literals in `gen_weights` are tied to synthetic
   fan-ins — irrelevant once real weights load, but means dim
   changes other than L need ref.py/s1.rt scale sync (only L is
   variant-tested).
6. **Numerics**: f32 accumulation over cols<=192 here vs <=3072 real
   + Q8_K activation quant error — tolerance vs llama.cpp reference
   (rel-L2<1e-4/layer, top-1, greedy match with documented near-tie
   exception, DESIGN §6), never bit-equality. QK-norm/RoPE/GQA order
   proven here only against synthetic oracle, not real Qwen3 config
   values (theta/eps/tied/EOS still unverified vs GGUF header).
