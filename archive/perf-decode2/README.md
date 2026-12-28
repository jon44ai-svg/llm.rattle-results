# perf-decode2 — Q4_K decode kernel v2 (2026-12-27)

Machine/threads: **VM (AMD EPYC 9D64, 4 vCPU), single thread
`taskset -c 0` [VM t1]**, unproved Rattle build, real
`Qwen3-0.6B-Q4_K_M.gguf`. attn_q: all 17 variants interleaved
round-robin, 100 rounds. Stream 28×attn_q: each variant paired
interleaved vs r64-nib anchor, 30 rounds. Best-of-rounds; ranges
over runs 3–5 (final code; run1 = iter-1 9 variants, run2 = iter-2
14 variants, kept for the trail). VM was quieter than perf-repack
(r64-nib attn 12.83–13.12 here vs 12.40–12.69 there), so **paired
ratios are the claim**, not absolute deltas vs perf-repack.
No Colab, nothing published, nothing edited outside this dir.

Run: `bash build.sh && taskset -c 0 ./perf_decode2
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf > rattle.txt &&
python3 check.py rattle.txt` (CHECK PASS runs 3–5, `rattle.txt` = run5).

Files: `body.rt` (layouts/converters/kernels/checks/bench),
`transform.py` (perf-intdot head verbatim + body → `perf_decode2.rt`),
`build.sh`, `check.py`, binary `perf_decode2`, `run1–5.txt`.

## Result: extract nibbles in i16 domain, not byte domain

**`r64-nib-x16-u4` — same 152 B/block layout, same converter as
r64-nib, kernel-only change: attn_q 14.74–15.02 GB/s orig,
stream 13.48–13.97 GB/s orig, +13.7–15.6% vs paired r64-nib
stream, ~+14% attn.** Vs ggml AVX2 vec_dot denominator Q4
11.4 GB/s orig: **118–123%** (r64-nib was 102–103%).

The change: `v = bytes.cast::<i16>(); even = v & 0x0f;
odd = v >> 4` instead of `(bytes & 0x0f).cast::<i16>()` /
`(bytes >> 4).cast::<i16>()`, plus manual k-unroll ×4.
AVX2 has no byte shift, so portable `Simd<u8> >> 4` lowers to a
word-shift/and/pack sequence every k step; i16-domain extract is
`vpmovzxbw×2 + vpand×2 + vpsrlw×2` and deletes it. x16 alone:
+10.9–12.6% paired stream; u4 alone +0.6–2.2%; combo stacks.
Disassembly: no zmm, no `vpmaddubsw`/`vpmaddwd`/`vpdpbusd`, no
`vfmadd` (Rattle `Simd<f32>` has no `mul_add` — compile error,
fold variants use mul+add). Inner loop `vpmovzxbw+vpand/vpsrlw+
vpmullw+vpaddw`, i16×32 parity vectors (2 ymm / 4 NEON).
**NEON caveat:** AArch64 has native byte shift (`ushr`), so x16
may not win on the phone — retest there before adopting; on
AVX2 (VM, Jon's 3450U) the mechanism applies directly. Any other
kernel doing `Simd<u8> >> 4` (prefill unpack paths) is a candidate
for the same switch; not done here (outside this dir).

## Variants (bytes/256-block, orig 144; GB/s orig, runs 3–5)

| variant | B/blk | attn_q | stream | stream vs paired r64-nib |
|---|---:|---:|---:|---:|
| r64-nib (baseline) | 152 | 12.83–13.12 | 11.36–12.12 | anchor |
| **r64-nib-x16-u4** | **152** | **14.74–15.02** | **13.48–13.97** | **1.137–1.156×** |
| r64-nib-x16 | 152 | 14.47–14.67 | 13.22–13.31 | 1.109–1.126× |
| r64-nib-u4 | 152 | 12.97–13.17 | 12.03–12.28 | 1.006–1.022× |
| r64-nibc-x16 | 152 | 13.22–13.35 | 12.15–12.52 | 1.028–1.040× |
| r64-nibc (centered nib) | 152 | 12.25–12.43 | 11.49–11.65 | 0.962–0.974× |
| r64-nibc2 (split acc) | 152 | 11.89–12.07 | 11.12–11.26 | 0.926–0.936× |
| r32-i8c (centered) | 280 | 13.21–13.92 | 10.77–11.50 | 0.904–0.969× |
| r32-i8c2 (split acc) | 280 | 12.00–12.43 | 10.54–10.91 | 0.896–0.919× |
| r64-u8 (pre-split) | 280 | 8.58–10.35 | 7.90–8.40 | 0.656–0.693× |
| r64-i8c (centered) | 280 | 8.96–10.74 | 7.89–8.06 | 0.664–0.683× |
| dual-r64-nib (ILP) | 152 | 11.00–11.38 | 8.53–8.87 | 0.734–0.751× |
| dual-r32-nib (ILP) | 152 | 9.27–11.53 | 8.55–9.36 | 0.746–0.776× |
| r64-nib-fold | 192 | 9.93–9.97 | 9.38–9.45 | 0.785–0.795× |
| r64-nib-fold2 (blk acc) | 192 | 9.91–9.98 | 9.36–9.44 | 0.789–0.796× |
| r64-nib-fold2-x16 | 192 | 10.91–11.01 | 10.22–10.31 | 0.863–0.875× |
| r64-nibc-fold | 192 | 9.59–9.74 | 8.89–9.27 | 0.771–0.776× |

Task variants as specified, verdicts:

- **Pre-split nibbles u8 r64 (280 B)**: −31–34% stream. Single-acc
  reuse (vs perf-repack acc_a+acc_b) didn't rescue it; i32×64 S/M
  + f32×64 epilogue register pressure and 1.94× traffic dominate.
  Confirms perf-repack r64-u8 regression, worse in stream.
- **i8-centered Q4** (`c=u−8`, |c|≤8 ⇒ i16 acc spans full 32-col
  subblock, 32·8·127=32512, one widen/subblock, `D=D'+8·bsum`):
  r32-i8c is the best 280 B variant (attn beats r64-nib, stream
  traffic-capped at ~20 GB/s repacked); r64-i8c collapses like
  r64-u8; nibble-centered pays 2 byte-bias ops/k (−3% stream),
  and even with x16 extract the i16 `−8` subs cost ~8% vs
  x16-u4. Centering's widen saving is real but smaller than the
  extract/sub ops it adds at 152 B, and traffic at 280 B.
- **Epilogue folding scales into activation-side coefficients**
  (A_j=d·scale_j, C_j=−dmin·min_j, centered C_j=8d·scale_j−
  dmin·min_j, f32 per row/subblock; out += act_d·A_j·D_j +
  act_d·bsum_j·C_j): −21% stream. Removing the i32 scale/min
  epilogue does not pay for 512 B/subblock/group of A/C loads,
  per-subblock f32 mul+add (no FMA available), and f32×32 out
  accs live across the inner loop. Block-acc (act_d once/block)
  and x16 extract recover only to −13%. Closed at 192 B.
- **Dual row-group ILP** (2×r32 / 2×r64 interleaved k loop,
  8 acc chains): −25% stream both. Not latency-bound at
  r64-nib's 4 chains; extra live accs spill and dual-r32 adds
  ~20% inner ops per elem. Closed.

## Correctness (CHECK PASS, runs 3–5)

- **Exact integer S/M** vs unpacked scalar, attn_q all 2048 rows
  × 4 blocks × 3 activation sets (pattern/alt/zero): bad=0 for
  r64-nib, r64-u8, r64-i8c, r64-nibc, r32-i8c, dual-r32-nib,
  dual-r64-nib, r64-nib-x16, r64-nib-u4, r64-nibc2, r32-i8c2,
  r64-nib-x16-u4, r64-nibc-x16.
- **Fold exactness**: D_j/D'_j exact integer per subblock and
  A/C bit-exact vs recomputed d·scale / −dmin·min (bad=0, all
  rows/blocks/subblocks × 3 act sets).
- **Matvec**: integer variants bit-identical to int-simd baseline
  (attn_q) and to r64-nib (stream 28 layers), max_abs_diff 0.0,
  bad_bits 0. Fold variants max_abs_diff ≤1.43e-6 (f32 order),
  bad_bits ~47k/57k stream — reported, not gated as exact.

## Size + load-time cost

Whole-model Q4_K (1,490,944 blocks, 214.7 MB orig): 152 B/blk →
226.6 MB (+11.9), 192 → 286.3 MB (+71.6), 280 → 417.5 MB
(+202.8). **x16-u4 keeps r64-nib's 226.6 MB and its converter**
(attn warm ~209 ns/block, stream single-shot ~388 ns/block in
run5; same numbers as perf-repack) — adoption is kernel-only,
no repack change, no size change.

## Decode implication

Q4 stream at x16-u4 13.48–13.97 GB/s orig + Q6 r32-i8
(perf-repack 14.92–16.27): whole-model matvec ≈ 214.7/13.7 +
175.8/15.6 ≈ **26–28 ms/token ⇒ 36–38 tok/s matvec ceiling
[VM t1]**, up from perf-repack's 33–34 (r64-nib + r32-i8).
Before norms/attention/quantize/overhead and full-model
streaming; engine integration is the measurement that counts.

**Recommendation: adopt r64-nib-x16-u4 as the Q4 decode kernel**
(same layout/converter as r64-nib), retest on Jon's 3450U and
phone (NEON byte-shift caveat) before locking the ARM path;
audit other `Simd<u8> >> 4` extract sites for the same switch.
