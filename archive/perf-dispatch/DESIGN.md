# s133 design — ISA dispatch for integer dot kernels

Context: engine-v17 is portable SIMD only; ggml loads its zen4
AVX-512/VNNI backend on this VM and leads 1.89× prefill / 1.33×
decode [VM t1] (`bench-fair5/`). The proved crates
(`crates/q4k-asm` etc.) prove one AVX2 `vpmaddubsw` body. Engine asm
integration is s121/s122; this design is what those tasks plug into.
Measured dot-loop numbers: `README.md` in this dir, all [VM t1].

## The ladder

```
avx512-vnni (512-bit vpdpbusd)   -- only where measured to win
avx-vnni    (256-bit vpdpbusd)   -- best streaming/decode here [VM t1]
avx2        (vpmaddubsw+vpmaddwd) -- proved today, x86-64-v3
portable SIMD / scalar           -- fallback, ARM phone, correctness oracle
```

Key decision: **dispatch is a per-machine policy table, not
"max feature wins."** On this VM, 512-bit streaming is ~2× slower
than 256-bit VNNI [VM t1], so the default policy prefers
AVX-VNNI-256 for decode-shaped (streaming) kernels and reserves
512-bit for cache-resident/prefill shapes *if* a per-machine check
confirms it wins there (~1.12× [VM t1]). Policy inputs, in order:
(1) explicit override (env/flag, for CI fallback testing and
debugging), (2) optional startup microbench autotune (the
`dispatch_bench.c` kernels at small size, ~ms), (3) static default
table keyed by detected features. Autotune is the robust answer to
host variability (below); static default must be safe without it.

## Feature detection (CPUID + OS state)

Detect once at startup, cache in a struct, pass down — never
CPUID in a hot loop, never assume from build flags.

| feature | check |
|---|---|
| AVX2 | CPUID.7.0:EBX bit 5, plus OSXSAVE + XCR0[2:1] (xmm/ymm state) |
| AVX-VNNI | CPUID.7.1:EAX bit 4 (VEX-encoded `vpdpbusd`, 128/256-bit) |
| AVX512-VNNI | CPUID.7.0:ECX bit 11, plus AVX512F+BW+VL, plus XCR0[7:5] (opmask/zmm state) |

The XCR0 checks are load-bearing: CPUID bits alone SIGILL under
hypervisors/OSes that don't save vector state. This bench uses
`__builtin_cpu_supports`, which does these checks; a Rattle-side
implementation must do them explicitly (see unknowns).

## Per-target machines

| machine | ISA reality | path taken |
|---|---|---|
| This VM (EPYC 9D25) | AVX2 + AVX-VNNI + AVX512 F/BW/VL/VNNI (verified flags) | avx-vnni-256 decode; 512 prefill only if autotune confirms |
| Jon's PC, Ryzen 5 3450U (Zen+) | AVX2 only, no VNNI | avx2 maddubs — the already-proved body; dispatch must not assume VNNI |
| GH Actions ubuntu-24.04 | Host varies by runner pool; AVX-512 often present, never guaranteed | Runtime dispatch mandatory; CI must force each ladder rung via override or the fallback paths rot untested |
| Colab | Host varies (older Xeons with/without AVX512-VNNI both seen in the wild) | Same: dispatch + autotune, no build-time assumption |
| Phone (Dimensity 7050, ARM) | No x86 ISA at all | Portable SIMD path; untouched by this design |

## Plugging into s121/s122 and the proved crates

- One contract, many bodies. The proved spec is already
  ISA-independent: `result ≡ specs.dot u q` under `AllU4`/`AllQ8`
  bounds (`crates/q4k-asm/src/main.rt`). Each ISA body proves (or
  fails to prove) against the *same* spec; dispatch chooses among
  bodies whose contract is identical, so selection cannot change
  results — checksums in this bench confirm the three paths agree
  exactly, as integer dot must.
- `vpdpbusd` is *easier* on one proof obligation and different on
  another: no i16 saturation (it accumulates exact products into
  i32 lanes), so the maddubs saturation bound disappears; but the
  i32 lane-overflow bound must be re-derived for the accumulation
  pattern (products of 4 per lane per instruction). Q6 values
  (u ≤ 63) keep maddubs pair sums ≤ 2·63·127 = 16002 < 32767, so
  the AVX2 body stays valid for Q6_K too.
- Dispatch lives at kernel-selection time (engine init / first
  matvec), producing a function pointer or enum the matvec loop
  branches on once per tensor, never per block.
- Nothing here weakens existing proofs: the AVX2 body and its proof
  are untouched; new bodies are additive. An unproved VNNI body
  behind the same contract would be a *new* trust decision, not a
  weakening of the old one — but it must be labeled as such wherever
  "proved" is claimed (README's "proved AVX2 quantized kernels"
  wording stays accurate only if claims stay per-path).

## What is known / unknown about Rattle `asm fn`

Known from the tree: `asm fn` takes a contract plus
`for "x86-64-v3" { specs.maddubs_body }`, where the body is an
Antt-notation instruction list (`crates/q4k-asm/specs/Maddubs.antt`)
with ymm registers and `vpmaddubsw`/`vpmaddwd`; an unproved build
runs the reference body instead. All five proved crates use exactly
this one target string.

Unknown — needs a spike before s121/s122 commit to a shape:

1. Does the Antt notation have `vpdpbusd` (and EVEX encoding)?
2. Does it have zmm registers / AVX-512 instructions at all?
3. Can one `asm fn` carry multiple `for "<target>"` bodies, and
   what target strings exist (`x86-64-v4`? feature-level strings
   like `avxvnni`, which is *not* a psABI level — AVX-VNNI machines
   exist below v4, e.g. Alder Lake / Zen 5 without full v4 use)?
4. Is there a CPUID intrinsic or any runtime feature detection in
   Rattle, or must dispatch happen outside (host shim / build-time
   variant selection)?
5. If multiple bodies exist, who selects — compiler-emitted
   dispatch, or does the program choose?

Fallbacks if the notation lacks `vpdpbusd`: (a) extend the notation
(upstream Rattle change, proof semantics for the new instruction
needed in Antt); (b) ship VNNI as unproved body behind the proved
contract, clearly labeled; (c) stay AVX2-proved and get speed from
unpack/epilogue work instead. (a) is the only option that keeps
"proved" claims uniform across paths.

## Risks

- **512-bit can lose.** Measured here streaming [VM t1]; classic
  AVX-512 downclocking (Skylake-X era) is the known version of
  this, double-pumped 256-bit datapaths (Zen 4, Zen 5c) cap the
  upside elsewhere. Autotune + override is the mitigation; never
  hardcode widest-first.
- **SIGILL from bad detection** (missing XCR0 check, hypervisor
  masking). Mitigate: full checks above, override to force lower
  rungs, CI matrix over forced rungs.
- **Proof surface grows per body.** Each new body is a new proof
  (or a labeled unproved exception). Budget s121/s122 accordingly;
  the shared spec keeps this linear, not combinatorial.
- **Ratios compress in real kernels.** Dot-only ~1.5× [VM t1] will
  shrink once unpack/scales/epilogue are included; s121/s122 should
  re-measure end-to-end before claiming decode gains vs ggml.
- **Parallel-bench contamination** in the numbers above: medians of
  15 interleaved rounds, 4 runs, ranges reported; re-run
  sequentially before merge.
