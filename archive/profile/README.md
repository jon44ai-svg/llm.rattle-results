# profile — engine-repack per-phase timers (2026-12-26/27)

Machine/threads: **VM (AMD EPYC 9D64, AVX-512+VNNI present but unused by
portable Rattle SIMD), single thread `taskset -c 0` [VM t1]**, unproved
build, real `Qwen3-0.6B-Q4_K_M.gguf` (H=1024 L=28 NQ=16 NKV=8 D=128
I=3072 V=151936 tied). Copied from `../engine-repack` (its README kept as
`README-engine-repack.md`; copied binary renamed `engine_repack_orig`).
Nothing edited outside this dir, no Colab, nothing published.

Run: `bash build.sh && python3 run_profile.py`
(pp128 `ids_pp128.txt` + gen128, orig / profile×3 / orig sandwich;
logs `run_*.txt`, `summary.txt`, `results.json`).

## Instrumentation

`profile_transform.py` (anchor-asserted) derives `engine_profile.rt`
from the copied `engine.rt`: `Instant` timers around existing segments
in `main` into 31 `Prof` buckets, printed as `prof <d|p> <name> ns=`.
Only non-timer changes: `matvec_rep`/`matvec` call sites split into
`quantize_input` + `matvec_q_rep`/`matvec_q` (exactly the wrappers'
bodies) so quantize times apart from matvec; `quantize_repack` returns
(quant_ns, repack-acts_ns) timed per 256-block. Decode matvec split by
role (qkv/wo/gateup = Q4_K r64-nib; down/logits = Q6_K r32-i8 — this
model's types); attention bucket includes KV-cache write; sampler =
top5 scan, checksum = weighted-logits sum, io = top5 `println!`
(all three are bench-only). Prefill: matmat by type (Q4 tlane4 / Q6
tlane), transpose_out = `transpose_rt` + residual scatter-add of
`out_c`, repack_acts = ActsT transpose inside `quantize_repack`,
logits_mv = original int-simd Q6 matvec (prefill logits are NOT
repacked), norm_rms is chunk-wide incl. pad lanes (no pads at pp128).

Correctness: checksum `-1477719662488382.5000000000` and all 128 gen
ids identical across orig×2 + profile×3 (= bench-fair); Q1 smoke ids =
Paris sequence. Bucket sums leave `other` = 0.06% decode / 0.13%
prefill of phase totals.

## Window caveat (read first)

This window was contended (loadavg ~2.0, sibling agents; cpu0 steal
~1% but a co-pinned neighbour): absolute times inflated **1.84×
prefill / 1.96× decode** vs bench-fair, orig sandwich equally slow
(orig pp 18.6/19.1, tg 14.7/11.5; profile pp 17.6–20.3, tg 10.7–11.3)
so timer overhead is inside run variance. **Percent shares are stable**
(per-run range ≤ ~1 pp on every big bucket, see results.json), so the
tables give median % and ms/token normalized to bench-fair medians
(pp 29.20 ms/tok = 3.738 s/128; decode 46.60 ms/step = 5.918 s/127
steps — gen128 = 1 prefill token + 127 decode steps). Raw contended
ms/tok in `summary.txt`. ggml bench-fair reference: pp ~114 tok/s
(8.77 ms/tok), tg ~38 (26.32 ms/step).

## Decode breakdown (per step, pos 128–254, avg ~191)

| bucket | % | ms/step (norm) |
|---|---:|---:|
| **attention (scalar, incl KV write)** | **33.74** | **15.72** |
| mv_gateup (Q4) | 18.41 | 8.58 |
| mv_logits (Q6, tied emb) | 16.61 | 7.74 |
| mv_qkv (Q4) | 12.17 | 5.67 |
| mv_down (Q6) | 9.34 | 4.35 |
| mv_wo (Q4) | 5.64 | 2.63 |
| rope | 1.35 | 0.63 |
| quantize | 0.68 | 0.32 |
| silu | 0.51 | 0.24 |
| norm_head / norm_rms | 0.35 / 0.22 | 0.16 / 0.10 |
| checksum / sampler / io (bench-only) | 0.33 / 0.22 / 0.14 | 0.32 total |
| resid / embed / other | 0.06 / 0.04 / 0.06 | 0.08 total |
| **matvec total (Q4 36.23% + Q6 26.06%)** | **62.30** | **29.03** |
| everything else | 3.90 | 1.82 |

Matvec reads 471.9 MB/step repacked (Q4 209.2 + Q6-down 95.0 +
logits 167.7; orig layout would be 390.5 MB, +21% bloat) at
normalized effective bandwidth **Q4 12.4 GB/s vs Q6 21.6 GB/s**
(logits/down both ~21.7–21.8, every Q4 role 12.2–13.3) — Q4 kernel
is op-bound (nibble and/or+shift+cast per 32B load, 4 i16 accs),
Q6 is near stream bandwidth. Attention is 21.9M scalar FMA/step
(16 heads × ~191 pos × 128 d × 2 × 28 layers) at ~1.4 GFMA/s norm —
pure scalar loops with per-element index math. This refutes the
engine-repack README guess: non-matvec is ~17.6 ms/step, of which
attention is 15.7; quantize+sampler+checksum+io+norms+rope+silu+
embed+resid together are only ~1.8 ms (3.9%). Dropping top5/checksum
buys 0.7%, not a lever.

## Prefill breakdown (per token, chunk 32 ×4)

| bucket | % | ms/tok (norm) |
|---|---:|---:|
| **matmat_q4 (tlane4)** | **56.53** | **16.51** |
| **attention (scalar, incl KV write)** | **17.92** | **5.23** |
| **matmat_q6 (tlane, ffn_down)** | **15.03** | **4.39** |
| transpose_out | 3.71 | 1.08 |
| rope | 2.17 | 0.63 |
| quantize | 1.38 | 0.40 |
| silu | 1.12 | 0.33 |
| repack_acts (ActsT transpose) | 0.81 | 0.24 |
| logits_mv (once, /128) | 0.80 | 0.23 |
| norm_head / norm_rms | 0.39 / 0.30 | 0.20 total |
| embed / sampler / checksum / io / other | ~0.15 | 0.04 total |
| **matmat total** | **71.30** | **20.82** |

Matmat = 440.4M MAC/tok at 21.2 GMAC/s norm (Q4 and Q6 within 7%
per-MAC despite tlane4 vs tlane-R1). Attention 7.34M scalar FMA/tok
(avg pos 64) — same scalar rate as decode, scales with context.
Quantize+repack_acts+transpose_out = 5.90% combined; norms/rope/
silu/embed/sampler ≈ 4.0%.

## Top 3 optimization targets

1. **Vectorize attention (both phases) — biggest single lever.**
   Decode 33.74% (15.72 ms) + prefill 17.92% (5.23 ms/tok). KV layout
   `[pos][d]` suits Simd<f32,16/32> over d for both QK dot (reduce)
   and V accumulation; exp count (86k/step) is not the cost (SiLU does
   the same count in 0.24 ms). At a conservative 1.5 ms/step decode /
   0.5 ms/tok prefill: decode 46.60→32.38 ms (**21.5→30.9 tok/s,
   +44%**), prefill 29.20→24.47 ms/tok (**34.2→40.9 tok/s, +19%**).
   Grows with context; at pos ~1024 attention would be ~65% of decode
   as-is. Also the prerequisite for any long-context claim.
2. **Prefill matmat throughput (71.30%, 20.82 ms/tok, 21.2 GMAC/s).**
   ggml's whole pp is 8.77 ms/tok (~59 GMAC/s implied, AVX-512-VNNI
   maddubs on this VM — portable SIMD won't match that ceiling, but
   2–3× is the gap to close): wider row tile (tlane4→8/16 sharing act
   load+cast), larger chunk (32→64/128 amortizes weight unpack +
   epilogue; weight stream is 270 MB/chunk re-read 4× at pp128),
   repack-native prefill (also frees the 391 MB arena). 2× matmat ⇒
   pp 53.2 tok/s (+55%); 3× ⇒ 65.3 (+91%), still < ggml 114.
   Experiment order: chunk 128 first (one constant + buffer sizes),
   then tile width.
3. **Decode Q4 matvec kernel efficiency (36.23%, 16.88 ms, 12.4 GB/s
   vs Q6's 21.6).** Not bandwidth-bound: per 32B nibble load it does
   and+shift+2 casts+2 i16 mul-adds for 64 rows. Options: pre-split
   even/odd nibbles at repack (152→~216 B/block, more bytes but
   drops and/shift/cast — net win only if op-bound confirmed by a
   spike), i8-lane dot formulation, or scale/min folding to cut the
   epilogue. Q4 at 20 GB/s ⇒ saves 6.42 ms/step (decode alone
   21.5→24.9 tok/s; **with target 1: 25.95 ms/step ≈ 38.5 tok/s ≈
   ggml tg38**). Secondary: logits is 16.61% / 167.7 MB — requantizing
   tied-emb logits to Q4-repack (92.4 MB) would save ~3.5 ms/step at
   current BW but is a numerics/quality change, not a free win;
   repack bloat overall is +81 MB/step (+21%) vs orig layout.

Small stuff, for completeness: RoPE 1.35% decode / 2.17% prefill
recomputes `powf`+cos+sin per head-pair (43k trig/step) — freq table
+ per-pos cos/sin once saves ~0.55 ms/step and ~0.55 ms/tok.
Transpose_out+repack_acts 4.52% prefill — fuse into epilogue if
matmat is reworked anyway. Quantize (0.68%/1.38%), norms, sampler,
embed: not levers.

## Files

- `engine.rt` (copied), `engine_profile.rt` (generated),
  `profile_transform.py`, `build.sh`, `engine_profile`,
  `engine_repack_orig` (copied binary), `run_profile.py`,
  `run_{orig,prof1,prof2,prof3,orig2}.txt`, `summary.txt`,
  `results.json`, `smoke_q1.txt`, `ids_*.txt`, plus copied
  `transform.py`/`bench.py`/`decode.py` (unused here; build.sh does
  NOT run transform.py, which would regenerate engine.rt from
  ../engine-prefill).
