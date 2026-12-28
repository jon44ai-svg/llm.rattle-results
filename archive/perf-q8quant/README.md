# perf-q8quant — Q8_K quantizer scalar vs AVX2 vs AVX-VNNI (s120, 2026-12-27)

Every number below is **[VM t1]** (AMD EPYC 9D25, `avx2`+`avx_vnni`
verified in `/proc/cpuinfo`, 4 vCPU, ~1.5-CPU quota, gcc 13.3,
`taskset -c 0`). Parallel benches were running during these runs:
round maxes spike 5–10× (quota bursts), so medians of 31 interleaved
rotated rounds + paired per-round ratios are the claim, and absolutes
should be re-run sequentially before quoting. Never compare to
another machine.

Run: `bash build.sh && taskset -c 0 ./q8quant_bench` (raw: `run1-3.txt`)

## Semantics (exact vs engine-v17 `quantize_block`)

Per 256-block: signed max by amax, **first wins ties**; amax==0 →
d=0, qs=0, bsums=0; `iscale=-127.0f/max`;
`qs[j]=min(127, nearest_int(iscale*x[j]))` with ggml magic
round-to-nearest-even, no lower clamp; `bsums[b]=Σ qs[16b..16b+16]`;
`d=1.0f/iscale`. SIMD exactness: per-lane IEEE mul/add make the magic
rounding bit-identical; saturating packs are exact since values ∈
[-127,127] after clamp; fabs+max amax matches engine `ax` for finite
x (incl. -0 → zero block); signed max recovered by scalar first-index
scan. Verified: 200 trials × 12 blocks (random, zero, negative spike,
±1 ties, 1e-30, 1e30, -0) **memcmp-identical** (d bits, qs, bsums)
for both SIMD paths vs scalar.

Paths: `scalar` = plain C translation, -O3 autovectorization allowed
(honest baseline, like Rattle/LLVM on `quantize_block`); `avx2` =
256-bit fabs/max amax, mul+magic+and/sub/min, 128-bit packs, bsums via
`cvtepi8_epi16`+`madd_epi16`; `avx-vnni` = same float core, bsums via
`vpdpbusd` (qs biased +128, dot ones, −2048/group). Generic binary,
per-function target attributes (dispatch per `perf-dispatch/DESIGN.md`).

## Timing [VM t1], median ns/row over 3 runs (31 rounds each)

| cols (blocks) | scalar | avx2 | avx-vnni | paired speedup avx2 / vnni |
|---|---:|---:|---:|---:|
| 1024 (4) | 2130–2969 (min ~1880) | 833–884 | 838–909 | 2.3–3.5× / 2.4–3.6× |
| 3072 (12) | 8790–9986 (min ~5650) | 2659–2702 | 2635–2711 | 3.2–3.6× / 3.2–3.5× |

Scalar medians are contention-inflated (its min, ~470 ns/block, is the
cleaner scalar figure; engine-v17 measured 580–650 ns/block in
bench-fair5 on a different VM host — indicative only). SIMD is stable
at **~210 ns/block (1024) / ~222 ns/block (3072) [VM t1]**, i.e.
~2.2–2.5× vs best-observed scalar, ~1.2 Gelem/s. **VNNI buys nothing
here** (within noise, sometimes slower): the quantizer is float
mul/round + pack bound; bsums are 16 dots of 16, too small for
`vpdpbusd` to matter. Don't spend dispatch complexity on it — AVX2
path everywhere, same code 3450U can run.

## Where quant sits / gain ceiling (profile2, engine-v11 [VM t1])

`quantize_block` is the single site behind `quantize_input` (decode
wo/down + single-consumer matvecs), `rmsnorm_quant_fused` (decode
qkv/gate-up inputs), and `quantize_repack` (prefill, + ActsT scatter).
Shares: **decode quantize_block-only = 1.03%** of step (norm+quant
buckets 1.31%); **prefill quant_repack = 3.51%** of tok (includes the
repack scatter, which SIMD quantize does not remove); bench-fair5
quant share_of_step 1.7–2.2% over pp128+gen128.

Ceiling math: eliminating quant entirely = +1.04% decode, ≤+3.64%
prefill. At the measured ~2.3× SIMD speedup: **~+0.6% decode,
~+2.0% prefill** (prefill less, scatter remains). Real but small —
worth doing only as a cheap drop-in at the one `quantize_block` site,
not as a headline lever; matmat/matvec (80–86%) remain the gap.

## Rattle integration design

1. Rewrite `quantize_block` body with `Simd<f32,8>` (engine already
   uses Simd f32/i8/i16 lanes): fabs via bit-and, lane max + reduce
   for amax, scalar first-index scan for signed max (tie rule),
   splat iscale, mul+magic, cast/and/sub/min in `Simd<i32,8>`, narrow
   to i8 (check Rattle Simd has pack/cast i32→i16→i8; if not, store
   i32 lanes to a scratch and scalar-narrow — still most of the win),
   bsums from qs via i16 widen + reduce_sum per 16.
2. Keep scalar `quantize_block` as reference; gate with the existing
   gen_sha `6f9867799d6f` + a memcmp-style unit check over edge blocks
   (zero/ties/negative-max) — bit-identical output means no numerics
   change anywhere downstream, proofs untouched (quantizer is outside
   the proved crates' contracts, cf. `crates/matvec-proved/DESIGN.md`).
3. If Simd narrowing is missing/weak, fallback is an `asm fn` like
   `crates/q4k-asm` — but measure the Simd version first; expected
   ceiling (+0.6% decode) does not justify asm unless free.
4. Prefill extra: fuse quantize into `quantize_repack`'s scatter
   (write qs directly to ActsT layout) to attack the non-quant part
   of the 3.51%; decode extra: fuse amax scan into the rmsnorm pass
   in `rmsnorm_quant_fused` (one less 256-read per block).
