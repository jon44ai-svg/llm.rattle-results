# s134 design — ARM NEON SDOT kernels for Dimensity 7050

Reference kernel: `neon_kernel.h` (real intrinsics on aarch64+dotprod,
portable emulation elsewhere), oracle check `test_neon.c`, runner
`run.sh`. **No phone was available**: everything performance-shaped
below is *modeled*, labeled as such; the only measured facts are the
x86 [VM] oracle check and the clang aarch64 syntax-check (see end).

## Target

Jo's realme 11 Pro+ 5G: Dimensity 7050, 2× Cortex-A78 @ 2.6 GHz +
6× Cortex-A55 @ 2.0 GHz, Mali-G68 MC4, LPDDR5/LPDDR4X support
(MediaTek spec page). Both core types implement FEAT_DotProd
(`SDOT`/`UDOT`, ARMv8.2-A optional extension, standard on A78/A55
implementations of this class) — but that is a datasheet claim, not a
measurement: first on-device step is checking `HWCAP_ASIMDDP` (and
`HWCAP_I8MM`, below) via `getauxval(AT_HWCAP)` and pinning threads to
the A78 cluster for decode. Never compile-time-assume dotprod for a
binary that might run elsewhere; dispatch once at engine init, same
policy shape as s133 (`perf-dispatch/DESIGN.md`).

## Kernel shape (what the reference implements)

Activation is Q8_K (`q` i8 in [-127,127], `bsums` i16[16]), exactly
as `perf-intdot`. `SDOT` (`vdotq_s32`) is signed×signed, 16 i8
products per instruction into 4 i32 lanes (4 consecutive elems/lane) —
half the width of AVX2 `vpmaddubsw`, but no i16 saturation stage.

- **Q4_K**: center `u' = u-8 ∈ [-8,7]` so SDOT applies; the
  `+8·Σq` correction folds into the scalar epilogue through the
  already-computed `bsums`. Per 256-block: 8 packed loads, 16 unpack
  ops (`vand`/`vshr` + `vsub` per half), **16 SDOT**, then a
  `vpaddq` tree (7 ops) reducing 8 subblock accumulators to
  `D'[0..7]` in 2 registers, 2 `vmlaq` against the scale vector, 1
  horizontal sum, ~16 scalar epilogue ops (correction + min term).
  Unpack is ~1 op per SDOT — the Q4 kernel is unpack-bound before it
  is dot-bound *if* A78 SDOT throughput is 2/cycle (modeled).
- **Q6_K**: repacked centered `c = u-32 ∈ [-32,31]` is already i8, so
  per block: 16 loads, **16 SDOT, zero unpack**, `vpaddq` tree to
  `D[0..15]`, 4 `vmlaq`, 1 horizontal sum. This is the clean kernel;
  Q4 wants the same treatment from s135 (below).
- **Overflow**: none possible. |S| ≤ 8·63·32·15·127 ≈ 30.7M,
  |T| ≤ 16·127·16·32·127 ≈ 132M, both ≪ i32. The maddubs saturation
  proof obligation the x86 crates carry simply does not exist here;
  a future proved NEON body needs only the i32 bound above.
- **Optional I8MM**: if `HWCAP_I8MM` is present, `USDOT`
  (`vusdotq_s32`, u8×s8) removes Q4 centering *and* the correction
  term; `SMMLA` could serve prefill. A78 I8MM is implementation-
  optional and unverified on this SoC — runtime-detect, SDOT path is
  the baseline design, USDOT is a labeled variant, not an assumption.

## Interaction with s135 (ARM repack layout)

The reference kernel already fixes the s135 contract it wants;
s135 should confirm or amend these, in priority order:

1. **Subblock-major nibbles for Q4** (`qs[j*16+k]`, low = first 16
   elems of subblock j, high = second 16) so one load feeds two SDOTs
   with no shuffle. Scales/mins pre-extracted u8[8], d/dmin f32 —
   same SoA direction as `perf-repack`, which measured repack wins
   on x86 [VM t1]; ARM needs its own measurement.
2. **Centered-i8 Q6** (`c = u-32`, scales i8[16]): 276 B/block
   (1.31× orig 210) buying zero unpack. Decode is DRAM-bound
   (below), so the 1.31× byte cost must be weighed against unpack
   saved — modeled as worth it only if unpack, not bandwidth, binds;
   s135 gate: measure both on device.
3. **Do not pre-expand Q4 to centered i8** (280 B/block, 1.94×):
   modeled DRAM cost exceeds the ~16 unpack ops saved. Middle option
   if unpack binds: biased nibbles (`u XOR 8`) so unpack becomes
   `vshl`+arithmetic `vshr` sign-extension (2 ops/half, same count,
   no `vsub` constant) — marginal, measure before adopting.
4. **Row interleave for latency hiding**: single-row decode has one
   SDOT dependency chain per subblock; interleaving R=2–4 rows
   (`[blk][j][k][row]`, activation vector reused across rows) gives
   independent chains and amortizes activation loads, at the cost of
   R accumulator sets. This is the ARM analogue of perf-repack's
   row-lane idea but at R=4, not 32: NEON accumulators are 4-lane
   i32, and register file (32×128b) caps useful R. s135 owns the
   exact R; kernel contract only needs rows grouped in fours.
5. Prefill (matmat) reuses the same block dot per token with weight
   vectors held across a token tile; no `SDOT`-by-lane exists in
   base NEON (that is SVE/I8MM territory), so prefill tiling is
   token-outer, weight-inner — opposite of the x86 tlane layout.

## Rattle asm/SIMD surface for aarch64 (checked 2026-12-27)

Pinned Open Rattle `01736db1` (`~/workspace/openrattle-01736db1`):

- Compiler targets are **x86-only**: `--processor` accepts
  `x86-64-v3` (default) or `x86-64-v4+vbmi2+vnni+vpopcntdq`
  (`rattle/compiler/cli/src/arguments.rt`), `asm fn` bodies name
  `for "x86-64-v3" { .. }` and the resolver errors on anything else
  (`rattle/compiler/resolve/src/error.rt`); crates declare
  `#![targets("x86_64-linux")]`. There is no aarch64 codegen, no
  NEON intrinsic surface, and no runtime feature detection to plug
  dispatch into.
- `arm64-model/` is a Lean 4 A64 model (tracking issue #7) covering
  integer GP instructions; SIMD/FP forms are explicitly out of scope
  ("the floating-point and SIMD forms not listed above" are not
  modeled), so `SDOT` has no semantics to prove against yet.
- Portable `std::simd` exists and works unproved on x86
  (`perf-intdot`), but with x86-only codegen it cannot emit a phone
  binary today.

Consequence: the phone path is currently **outside Rattle** — this C
reference is the spec/oracle a future port proves or ports against,
in the same role `perf-intdot`'s oracle plays for x86. Options, in
order of increasing upstream dependency: (a) ship NEON as a labeled
unproved C body behind the same integer contract (`result ≡ dot`,
bounds above) if/when an aarch64 host shim exists; (b) wait for /
contribute upstream aarch64 codegen + SDOT in the A64 model, then an
`asm fn for "aarch64+dotprod"` body proves against the shared spec
exactly as s133 describes for VNNI. Nothing here weakens existing
x86 proofs; a NEON body is additive and must be labeled per-path.

## Modeled roofline (no phone numbers measured)

Assumptions, all labeled modeled: A78 SDOT throughput 2/cycle
(16 elem each) at 2.6 GHz ⇒ ~83 Gelem/s/core dot peak; A55
1/cycle at 2.0 GHz ⇒ ~32 Gelem/s. Decode streams ~0.391 GB/token
of weights (Q4_K 214.7 MB + Q6_K 175.8 MB, perf-intdot accounting).
Theoretical DRAM: 34.1 GB/s (LPDDR4X-4266) to 44 GB/s
(LPDDR5-5500) per public spec aggregators; usable fraction modeled
at 50–70%.

| usable DRAM (modeled) | decode ceiling | elem rate needed |
|---:|---:|---:|
| 15 GB/s | ~38 tok/s | ~23 Gelem/s |
| 20 GB/s | ~51 tok/s | ~31 Gelem/s |
| 25 GB/s | ~64 tok/s | ~38 Gelem/s |

Reading: even the optimistic row needs only ~46% of one A78's
modeled SDOT peak, so **decode should be DRAM-bound, not
dot-bound**, provided Q4 unpack (~1 op/SDOT) dual-issues and threads
stay on A78s. The risks to that are unpack issue pressure, A55
migration, and thermal throttling over sustained decode — all
device measurements, none modeled away. Threading across 2×A78
(+A55 spill) is for saturating DRAM, not for dot throughput.

Vs **Mali-G68 MC4**: same DRAM ceiling, so GPU decode cannot beat
the table above; it adds per-token dispatch/sync across 28 layers
and Vulkan int8-dot support is unverified here. Modeled verdict:
CPU SDOT for decode, GPU only interesting for prefill where compute
density rises. Vs **Ryzen 5 3450U** (Jon's PC, AVX2-only per s133):
32-wide maddubs at higher clocks gives it the higher dot peak, and
dual-channel DDR4 theoretical bandwidth is in the same class as the
phone's LPDDR — modeled as comparable decode ceilings, with the PC
ahead on prefill compute; the s133 AVX2 body already covers it.
Cross-machine ratios stay indicative until both are measured under
the bench-fair rules.

## Verification done / gates before claiming more

Done [VM]: `sh run.sh` — emulation backend passes 2006 cases
(6 bound-pinning edges + 2000 random) with exact S/M/T vs scalar
oracle; clang `--target=aarch64-linux-gnu -march=armv8.2-a+dotprod`
syntax-checks the real intrinsics path clean. Not done: any
execution on ARM, any timing, HWCAP presence, thermal behavior.

On-device gate (needs Jo's phone or an ARM64 runner): HWCAP dump,
kernel vs oracle on real Qwen3-0.6B blocks, STREAM-style triad +
SDOT microbench [phone t1/t2] labels, then decode tok/s vs the
modeled table. Until then every number above stays "modeled".
