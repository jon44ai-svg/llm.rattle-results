# perf-intdot — integer Q8_K × Q4_K/Q6_K matvec (2026-12-26)

Unproved Rattle slice, real `Qwen3-0.6B-Q4_K_M.gguf`, single thread,
`taskset -c 0`. No Colab, nothing published, nothing edited outside
this dir. Files: `perf_intdot.rt`, `build.sh` (Tier-0 pattern),
`oracle.py`, `check.py`, `oracle.txt`, `rattle.txt` (= run 1 of the
final pair; `rattle-run2.txt` kept), `check.txt`, binary
`perf_intdot`.

Run: `bash build.sh && python3 oracle.py > oracle.txt &&
taskset -c 0 ./perf_intdot ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf
> rattle.txt && python3 check.py`

## What was built

- **Q8_K quantizer**, exact port of ggml `quantize_row_q8_K_ref`
  (`llama.cpp/ggml/src/ggml-quants.c`): per 256-block signed max by
  amax (first wins ties), `iscale=-127/max`,
  `qs[j]=min(127, nearest_int(iscale*x[j]))` with ggml's
  magic-number `nearest_int` (round-to-even), `d=1/iscale`,
  `bsums[16]` i16 sums. One deviation: ggml leaves `bsums`
  unwritten on an all-zero block; we zero them.
- **Integer block dots**, exact integers + f32 epilogue per block:
  Q4_K `dot += d_q8*(d*S - dmin*M)`, `S=sum scale_j*D_j`,
  `M=sum min_j*(bsums[2j]+bsums[2j+1])`; Q6_K
  `dot += (d_q8*d)*T`, `T=sum scales[j]*(D_j-32*bsums[j])`.
- **Scalar integer** kernels, then **portable SIMD**
  (`std::simd::prelude`, exists and works unproved — Tier-0 spike
  `src/main.rt`): Q4 = spike `q4_simd4` (reduce_sum per
  32-subblock + bsums M); Q6 = spike `q6_simd3` (paired-swizzle i32
  accumulator, centered `u-32`, exact same T as bsums form).
- GGUF walk + scalar dequant copied from `../dequant-real/` so all
  three variants bench in one process. Activation quantized once
  per matvec, outside timing (as ggml vec_dot); quantizer timed
  separately. Same x as dequant-real:
  `x[i]=(((i*37+11)%17)-8)*0.125`.

## Correctness (CHECK PASS)

- Quantizer: 7 vectors (main, zero, amax tie ±, spike,
  nearest_int .5-ties, LCG) + 4 main-activation blocks —
  `d` bits, all 256 `qs`, all `bsums` **byte-identical** to the
  Python ggml-reference oracle.
- Rows (attn_q 0–3, attn_v 0–3, token_embd 151645/9707):
  int-scalar and int-SIMD **bit-identical** to oracle integer path
  (exact S/M/T + f32 epilogue mirror).
- Scalar vs SIMD: max diff **0.0 over every row** of attn_q,
  attn_v, token_embd (full matvecs).
- Integer vs f32 dequant (Q8_K activation quantization error, the
  same numerics change ggml makes): rel RMS **0.355%** attn_q,
  0.367% attn_v, **0.372%** token_embd; max abs diff 9.1e-3 /
  5.6e-3 / 1.13e-2 (max/rms_ref 1.5% / 1.1% / 1.9%); sampled-row
  rel diffs −0.08%..+1.18%. Logits argmax unchanged (88607).

## Timing (best-of-rounds; see steal caveat)

| matvec | variant | best ms | GB/s | Gelem/s |
|---|---|---:|---:|---:|
| attn_q Q4_K 2048×1024, 1.18 MB cache-resident | dequant | 2.35–2.39 | 0.49–0.51 | 0.88–0.91 |
| | int-scalar | 1.11 | 1.06 | 1.89 |
| | **int-SIMD** | **0.218** | **5.37–5.41** | **9.54–9.62** |
| token_embd Q6_K 151936×1024, 127.6 MB streaming | dequant | 598–1131* | 0.11–0.21* | 0.14–0.27* |
| | int-scalar | 419–576* | 0.22–0.32* | 0.27–0.39* |
| | **int-SIMD** | **26.6–28.4** | **4.49–4.79** | **5.47–5.84** |
| stream Q4_K 28×attn_q, 33.0 MB | int-scalar | 64–107* | 0.31–0.51* | 0.55–0.91* |
| | **int-SIMD** | **7.2–8.5** | **3.90–4.58** | **6.94–8.14** |
| quantizer, 1024 cols | scalar | 1.77–10.1 µs/row* | — | 441 ns/block best |

\* CPU-steal caveat: this shared VM now has steal bursts — means
run 5–10× best, and long rounds almost always catch one (dequant
token_embd best 598 ms here vs 204 ms / 0.625 GB/s in the quiet
dequant-real session; cache-resident attn_q dequant still matches
its 0.508 baseline, so compute rate is intact). Rounds were raised
(30 for streaming SIMD) so best-of finds a quiet window; treat
GB/s as quiet-window rates, not sustained-under-contention.
Ranges span 6 runs of the binary (final pair in rattle-run*.txt).

Vs baselines: int-SIMD is **10.8× dequant** on attn_q; streaming
Q4 4.58 and Q6 4.79 GB/s beat the Tier-0 synthetic spike
(2.58/3.74 — likely steal-contaminated best-of-5–7 there, plus
64 cycling activations). Vs ggml AVX2 vec_dot (Q4 11.4, Q6
13.8 GB/s): **40% / 35%** — portable SIMD alone still misses the
70% gate; fused `asm fn` (maddubs) remains the path. Scalar
integer alone is weak (Q4 2.1× dequant cache-resident, Q6 barely
above dequant streaming): SIMD is doing the work, not just
integer arithmetic.

## Tok/s implication

Whole-model Q4_K 214.7 MB + Q6_K 175.8 MB at streaming int-SIMD
rates: 46.9 + 36.7 = **83.6 ms/token matvec ⇒ ~12.0 tok/s ceiling**
(best-window; 10.7 at second-run rates), vs 0.71 s / ~1.4 tok/s
scalar dequant and 1.36 tok/s current engine decode — roughly
**8×** if the engine adopts this path, before norms/attention/
overhead and before steal. Quantizer adds ~788 blocks/token ×
0.44 µs ≈ 0.35 ms/token — negligible. Next lever is the proved
fused maddubs block kernel (ggml parity needs another ~2.5×).
