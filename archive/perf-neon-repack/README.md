# perf-neon-repack — s135 ARM repack layout for NEON dotprod

Converter prototype implementing the s135 contract from
`perf-neon/DESIGN.md` (s134). **No phone was available and no
performance is claimed**: correctness is checked on x86 [VM]; every
speed question below is an on-device gate, not a number.

Run: `sh run.sh` (Python round-trip/oracle + C kernel-feed check).

Files: `repack.py` (converter + inverse + integer oracle),
`test_repack.py`, `test_kernel_feed.c` (repacked bytes → s134
`neon_kernel.h`), `run.sh`.

## Layout (little-endian, SoA, R rows interleaved)

R ∈ {1, 2, 4}, default **R=4**: the `[j][k][row]` stride is exactly
what NEON `ld4` deinterleaves into one 16-byte vector per row, and 4
accumulator sets fit the 32×128b register file alongside the
activation vector (DESIGN.md point 4). Rows pad up to a multiple of
R with canonical zero blocks (dot = 0); Qwen3-0.6B matvec row counts
(1024/2048/3072/151936) are already multiples of 4.

| type | orig | repacked | sections |
|---|---:|---:|---|
| Q4_K | 144 B | **152 B** (1.06×) | `qs[blk][j=8][k=16][row]` subblock-major nibbles (low = `u[j*32+k]`, high = `u[j*32+16+k]`), `scales/mins[blk][j][row]` u8 pre-extracted 6-bit, `d/dmin[blk][row]` f32 |
| Q6_K | 210 B | **276 B** (1.31×) | `c[blk][j=16][k=16][row]` i8 centered `u-32`, `scales[blk][j][row]` i8, `d[blk][row]` f32 |

Whole Qwen3-0.6B Q4_K_M (Q4_K 1,490,944 blocks, Q6_K 837,120):
390.5 MB → **457.7 MB (+17.2%)**, arithmetic only. Q4 expansion to
centered i8 (280 B/block, 1.94×) is rejected per DESIGN.md point 3;
biased nibbles (`u XOR 8`) not adopted — same unpack op count,
measure first if unpack binds.

## Correctness (checked [VM])

`sh run.sh` → `PASS: 2040 cases` + `PASS: 4 rows … S/M/T exact`:

- **Byte-exact round-trip** `unrepack(repack(x)) == x` for random
  blocks (2000 bulk + structured shapes: R ∈ {1,2,4}, rows
  {1,3,4,5,7,8} incl. padding tails, 1 and 3 blocks/row) and corner
  blocks (all-zero, all-0xFF, 0x88/0xA5/0x80/0x5A fills, f16
  subnormal-min and ±0 / max-finite `d`).
- **Oracle dot equality**: integer S/M (Q4) and T (Q6) from the orig
  block == parsed directly from repacked bytes, for q ∈ {+127, −127,
  0, alternating, random} — so the f32 epilogue
  `d_q8*(d*S − dmin*M)` / `(d_q8*d)*T` is unchanged bit-for-bit
  (`d/dmin` f16→f32 is exact; inverse rejects non-f16-representable
  or non-finite values instead of rounding).
- **Kernel feed**: a random R=4 group deinterleaved into the s134
  NEON kernel (portable emulation on x86) reproduces oracle S/M/T
  for all 4 rows. Pad rows dot to exactly 0.
- Rejections tested: non-finite `d`, R ∉ {1,2,4}, ragged rows,
  out-of-range centered Q6 value in corrupt repacked data.

## Open / on-device gate (needs Jo's phone or ARM64 runner)

1. Q6 centered-i8 (276 B) vs a packed-6-bit variant (210 B class):
   DESIGN.md point 2 — worth it only if unpack, not DRAM, binds.
   This prototype implements centered only; the A/B decides.
2. R=4 vs R=2 vs R=1 decode rate and whether `ld4` deinterleave
   beats plain loads + independent row streams [phone t1/t2].
3. Q4 unpack pressure (~1 op/SDOT modeled in s134) and the biased-
   nibble variant if it binds.
4. Load-time conversion cost on device and peak RSS holding orig +
   repacked (convert tensor-by-tensor, drop orig, as perf-repack
   notes for x86).

Until those run, the only claims are the byte sizes and exactness
above.
