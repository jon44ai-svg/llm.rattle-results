# perf-repack — Q4_K/Q6_K repacked decode layouts (2026-12-26)

Machine/threads: **VM (AMD EPYC 9D64, 4 vCPU), single thread
`taskset -c 0` [VM t1]**, unproved Rattle build, real
`Qwen3-0.6B-Q4_K_M.gguf`. Variants interleaved round-robin/pairs,
best-of-rounds = quiet window (steal caveat, same convention as
siblings; means in logs). No Colab, nothing published, nothing
edited outside this dir.

Run: `bash build.sh && taskset -c 0 ./perf_repack
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf > rattle.txt &&
python3 check.py rattle.txt` (CHECK PASS, runs 1–4 kept;
run1/2 predate the r64 probes, `rattle.txt` = run4).

Files: `body.rt` (layouts/converters/kernels/checks/bench),
`transform.py` (perf-intdot head verbatim + body → `perf_repack.rt`),
`build.sh`, `check.py`, binary `perf_repack`.

## Design

Task-literal layout first, then the decode analogue of perf-prefill
tlane (lanes = rows instead of tokens, activation scalar broadcast,
**no horizontal reduction**). All SoA, scales/mins pre-extracted,
d/dmin preconverted to f32. Bytes per 256-block (orig Q4_K 144,
Q6_K 210):

| variant | B/block | layout |
|---|---:|---|
| r1-u8 | 280 (1.94×) | `u[row][blk][j*32+k]` u8 in Q8_K qs order (nibbles de-interleaved), scales/mins u8, d/dmin f32. Kernel = int-simd `reduce_sum` minus and/shift + scale_min extraction |
| r1-meta | 152 (1.06×) | ablation: orig qs verbatim + pre-extracted scales/mins/d/dmin |
| r16/r32/r64-u8 | 280 | row-lane: `u[rg][blk][j][k][laneR]`, scales/mins `[rg][blk][j][laneR]`, d/dmin `[rg][blk][laneR]` f32. i16 acc over 16 cols (16·15·127=30480 fits), widen per subblock |
| **r32/r64-nib** | **152 (1.06×)** | nibble-paired rows: byte = `u_even \| u_odd<<4` at `u[rg][blk][j][k][pairR/2]`; scales/mins/d/dmin stored `[even\|odd]`. Dual even/odd accumulators |
| r1-i8 (Q6) | 276 (1.31×) | centered `c=u-32` i8 in qs order, scales i8, d f32 |
| **r32-i8 (Q6)** | **276 (1.31×)** | row-lane `c[rg][blk][j][k][lane32]` i8, scales `[rg][blk][j][lane32]`, d f32. i16 acc over 8 cols (8·32·127=32512 fits) |
| r64-i8 (Q6) | 276 | same, 64 lanes |

Row-lane needs rows % R == 0 — every Qwen3-0.6B matvec shape
qualifies even at R=64 (1024/2048/3072/151936); general engine
pads or falls back to r32/r1 for a tail.

## Correctness (CHECK PASS, all 4 runs)

- **Exact integer S/M** vs unpacked scalar, attn_q all 2048 rows ×
  4 blocks × 3 activation sets (pattern/alt/zero): bad=0 for
  r1-u8, r16-u8, r32-u8, r32-nib, r1-meta, r64-u8, r64-nib.
- **Exact integer T** vs unpacked scalar, ffn_down Q6_K all
  1024×12 (r1/r32-i8 bad=0); token_embd sampled 9 rows × 4 blocks
  (r1/r32/r64-i8 bad=0).
- **Full matvec bit-identical** to int-simd (max_abs_diff 0.0,
  bad_bits 0): attn_q all variants, stream 28×attn_q all variants,
  ffn_down, token_embd all 151936 rows (argmax 88607 unchanged).
  Same per-block f32 epilogue order, vectorized over rows.

## Timing [VM t1] (ranges over runs 1–4, best-of-rounds)

attn_q Q4_K 2048×1024, cache-resident-ish, 100 rounds interleaved:

| variant | Gelem/s | GB/s orig | GB/s repacked |
|---|---:|---:|---:|
| int-simd (baseline) | 9.16–9.40 | 5.15–5.29 | — |
| r1-u8 | 9.96–10.34 | 5.60–5.82 | 10.89–11.31 |
| r1-meta | 10.01–10.41 | 5.63–5.85 | 5.94–6.18 |
| r16-u8 | 15.13–15.98 | 8.51–8.99 | 16.55–17.47 |
| r32-nib | 19.49–20.60 | 10.96–11.59 | 11.57–12.23 |
| r32-u8 | 21.68–22.71 | 12.19–12.77 | 23.71–24.84 |
| r64-u8 | 16.33–18.13 | 9.18–10.20 | 17.86–19.83 |
| **r64-nib** | **22.04–22.56** | **12.40–12.69** | 13.09–13.39 |

Stream Q4_K 28×attn_q (33.0 MB orig), 30 rounds, paired vs baseline
(baseline 8.83–9.46 Gelem/s, 4.97–5.32 GB/s in these windows —
faster than perf-intdot's recorded 4.58, quieter VM):

| variant | Gelem/s | GB/s orig | GB/s repacked | vs int-simd |
|---|---:|---:|---:|---:|
| r1-meta | 8.56–9.20 | 4.81–5.18 | 5.08–5.46 | ~1.0× |
| r1-u8 | 9.71–10.27 | 5.46–5.78 | 10.62–11.24 | 1.1× |
| r16-u8 | 14.79–15.10 | 8.32–8.49 | 16.17–16.52 | 1.65× |
| r64-u8 | 13.89–14.42 | 7.81–8.11 | 15.19–15.77 | 1.55× |
| r32-nib | 19.08–19.15 | 10.73–10.77 | 11.33–11.37 | 2.1× |
| r32-u8 | 18.94–20.80 | 10.65–11.70 | 20.71–22.75 | 2.2× |
| **r64-nib** | **20.67–20.93** | **11.62–11.77** | **12.27–12.43** | **2.23–2.28×** |

Q6_K token_embd 151936×1024 (127.6 MB orig, streaming), 20 rounds:

| variant | Gelem/s | GB/s orig | GB/s repacked | vs int-simd |
|---|---:|---:|---:|---:|
| int-simd | 5.56–5.78 | 4.56–4.74 | — | — |
| r1-i8 | 6.90–6.93 | 5.66–5.68 | 7.44–7.47 | 1.23× |
| r64-i8 | 16.18–16.75 | 13.27–13.74 | 17.45–18.06 | 2.9× |
| **r32-i8** | **18.19–19.84** | **14.92–16.27** | **19.61–21.39** | **3.3–3.5×** |

Q6_K ffn_down 1024×3072 (cache-ish): int-simd 5.79–5.85,
r1-i8 7.02–7.43, **r32-i8 23.43–23.87 Gelem/s** (19.2–19.6 GB/s orig).

Vs ggml AVX2 vec_dot denominator (Q4 11.4, Q6 13.8 GB/s orig):
**r64-nib stream 11.6–11.8 = 102–103% of ggml Q4; r32-i8 token
14.9–16.3 = 108–118% of ggml Q6** — portable SIMD only.
Disassembly: **no zmm** (VM has AVX-512, compiler emits ymm only),
no `vpmaddubsw`/`vpmaddwd`/`vpdpbusd`; inner loop is
`vpmovzxbw`+`vpmullw`. So the width story is AVX2-honest, but EPYC
clocks/cache/DRAM ≠ Jon's 3450U or phone; r64-nib inner vectors are
i16×32 (2 ymm / 4 NEON), r32-nib i16×16 at only ~8% less stream
speed is the safer-width fallback.

Why: r1-u8/r1-meta gain ~0–10% — unpack and scale extraction were
never the bottleneck; `reduce_sum` was. Row lanes delete the
horizontal reduction (same lesson as tlane prefill), and nibble
pairing keeps traffic at 152 B/block so DRAM doesn't eat the win.
r64-u8/r64-i8 regress (i32×64 accumulator register pressure);
r64-nib's even/odd i32×32 pair is the sweet spot.

## Size + load-time cost

Whole model (Q4_K 1,490,944 blocks / 214.7 MB, Q6_K 837,120 blocks
/ 175.8 MB; quant tensors 390.5 MB orig):

| choice | repacked | overhead |
|---|---:|---:|
| Q4 r64-nib (152 B/blk) | 226.6 MB | +11.9 MB |
| Q4 r32-u8 (280 B/blk) | 417.5 MB | +202.8 MB |
| Q6 r32-i8 (276 B/blk) | 231.0 MB | +55.3 MB |
| **r64-nib + r32-i8** | **457.7 MB** | **+67.2 MB (+17%)** |
| r32-u8 + r32-i8 | 648.5 MB | +258.0 MB (+66%) |

Scalar converter, timed incl. zero-init allocation (attn_q best-of-20
cache-warm; stream/token single-shot incl. first-touch page faults):
Q4 nib 199–208 ns/block warm, 239–343 ns/block streaming;
Q4 u8 232–246 warm, 315–785 streaming; Q6 i8 348–359 warm
(ffn_down), 518–685 streaming (token_embd); r1-meta 22 warm /
61 streaming. Extrapolated whole-model load repack [VM t1]:
**r64-nib + r32-i8 ≈ 0.84–1.08 s** single-thread scalar
(0.36–0.51 + 0.48–0.57). Parallel/SIMD conversion or a cached
repacked file cuts this; convert tensor-by-tensor and drop/mmap the
orig to avoid holding 390+458 MB at peak.

## Decode implication

Whole-model matvec elems Q4 381.7M + Q6 214.3M at stream rates:
r64-nib + r32-i8 = **29.3–30.0 ms/token ⇒ 33–34 tok/s matvec
ceiling [VM t1]**, vs int-simd rates 80.7 ms ⇒ 12.4 (engine-prefill
measured decode 10.5, ggml prebuilt tg128 7.3 / source-native 16).
Before norms/attention/quantize/overhead and full-model streaming
(458 MB vs 33+128 MB bench streams); engine integration is the
measurement that counts. Integration notes: row-group (64/32 rows)
is the natural thread work unit; prefill tlane currently unpacks
orig blocks per row, so either keep both layouts (+390 MB), extract
rows strided from the repack (amortized over T=32 chunk, unmeasured),
or write a repack-native prefill kernel — decide in the engine slice.

**Recommendation: adopt Q4 r64-nib + Q6 r32-i8 for decode**
(r32-nib if a narrower-vector target regresses), integrate into
engine-prefill, measure decode tok/s + prefill-from-repack cost.
