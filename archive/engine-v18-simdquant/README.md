# engine-v18-simdquant — SIMD quantize_block (s183, 2026-12-27)

engine-v17 + `Simd<f32,8>` `quantize_block` per
`../perf-q8quant/README.md` integration design, via anchor
`transform.py` (v17 sha256 `5a2c35ff…3307` → v18 `2bfea4fa…72f4`,
6,451 → 6,538 lines). Scalar body kept verbatim as
`quantize_block_scalar` reference; all three call sites
(quantize_row, rmsnorm_quant_fused, quantize_repack) unchanged.
Unproved build (`--unproved -O3`, compiler
`~/workspace/openrattle-01736db1` @ `01736db1`), binary
747,928 B vs v17 747,392 B. **Zero `simplify` notes in both
engine builds** (`build.log`; the one note is `micro::check_block`
only). No FMA (`mul_add` asserted absent).

## Form

amax: `abs()`+`simd_max`, 4 accumulators; signed max = first
`|x|==amax` via `simd_eq` mask `to_bitmask` scan (first-wins
ties, exact ggml rule); qs: splat iscale, mul+magic
(12582912.0), lane cast to i32, −12582912, `simd_min` 127,
narrow `cast::<i16>().cast::<i8>()`, `copy_to_slice`; bsums:
`Simd<i8,16>` widen + `reduce_sum`; `d=1/iscale`. Exact for
finite x: magic-added val is integer-valued in [2^23,2^24), so
the truncating cast equals `nearest_int`'s bit trick bit-for-bit.
(NaN lanes would differ from scalar — activations are finite;
same scope as perf-q8quant's C SIMD.)

## Gates — all PASS [VM t1]

- Micro memcmp (`micro.rt`/`micro.txt`): scalar vs simd8 vs
  simd16 vs scratch vs simd8b (integrated form), d bits + qs +
  bsums identical over zero/−0/negative-spike/±tie (both
  orders)/1e-30/1e30-ties/all-127 + 2000 random blocks at 5
  scales. **PASS**
- Paris (`run_paris.txt`): "The capital of France is **Paris**."
- pp128 gen128 `--chunk 128` (`run_pp128gen128.txt`): gen_sha
  **`6f9867799d6f`**, identical to v17.

## The narrowing gap (exact, measured)

Rattle `Simd` cannot do the C AVX2 quantizer's core step:
core `simd/casts.rt` implements float↔int vector cast as
`by_lane` scalar loop ("MIR has no such operation on vectors"),
and `floats_to_bits` is `pub(crate)` — no public f32-bits
reinterpret, no slice type reinterpret (compile error verified).
objdump of micro: **0 `vcvttps2dq`**; qs loop body has 16
`vcvttss2si` (2/lane, saturating-cast checks) + lane extracts.
Manual array-literal cast (simd8b, integrated) does not
re-vectorize either. `asm fn` fallback doesn't help the unproved
engine: unproved builds run the reference body (cf.
`crates/q4k-asm`); proved Antt spec is out of scope here.

Phase split [VM t1] (micro.txt, loadavg ~4.4–5.0, sibling
contention — absolutes inflated ~4×, paired ratios are the
claim): amax+mask-scan 148 ns/block, bsums 104, **qs pass
1,597 of simd8b's 1,955 ns/block** — the scalar cast is ~82% of
the block. Micro paired vs Rattle scalar: simd8b **1.11×**
(range 0.66–1.27), simd8 1.08×, simd16 1.00×, scratch 1.02×
[VM t1]. Contrast perf-q8quant C AVX2 ~210 ns/block [VM t1]
(2.2–2.5× vs C scalar, earlier run): that win needs
`vcvttps2dq`+packs, which Rattle Simd doesn't expose. What
would unlock it: a public `Simd<f32,N>::to_bits`/bitcast or a
true vector float→int cast intrinsic in core.

## Engine bench [VM t1], paired interleaved vs v17

pp128 gen32 `--chunk 128`, `taskset -c 3`, 5 rounds order
alternating (`bench.py`/`bench.txt`): paired pp median **1.008**
[0.836–1.386], paired dec median **0.988** [0.774–1.037],
gen_sha single-valued `ff4a1374eb22` (gen32) both contenders.
Loadavg 4.4–7.7 during the bench (absolutes ~5× off quiet:
pp median 10.8–11.7, dec 5.5–5.6 tok/s [VM t1]) — **noise, no
engine-level claim**; consistent with micro (quant ~1.11× on a
1.0% decode / ≤3.5% prefill share ⇒ ≤+0.4% expected, below this
noise floor). Re-bench sequentially on a quiet VM before
quoting. Bit-identical output means merging is numerics-free
whenever the cast gap closes; until then this is a parity-plus
drop-in, not a lever.
