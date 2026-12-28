# perf-neon-engine-s448 — s448 NEON SDOT engine path (design + exact sim)

Layer above s134 (`perf-neon/`, block kernel) and s135
(`perf-neon-repack/`, layouts): how SDOT would wire into the engine
as a dispatch rung, and an exact Python simulation of that path's
arithmetic and dispatch policy. **This VM is x86_64: it cannot bench
NEON.** Nothing here is a phone number; every performance-shaped
figure is analytic/modelled and labelled. Gate for any speed claim
remains Jo's device (Dimensity 7050) or a labelled ARM64 runner —
no cross-machine claims. Distinct from the s179/s209 phone pack.
No engine/shipped code touched; no downloads.

## Hypotheses

Stated before running `sim.py` (rule 12). All checks are [VM x86,
Python sim] unless labelled modelled arithmetic.

- H1 exactness: simulated SDOT lane semantics (4 i32 lanes, lane l
  sums elems 4l..4l+3) + Q4 centering/correction + Q6 centered form
  reproduce scalar-oracle integer S/M (Q4_K) and T (Q6_K) with diff
  exactly 0 on seeded random blocks, q ∈ {+127,−127,0,alternating},
  and bound-pinning blocks (u/scales/q at extremes). Why: SDOT has
  no saturation stage, |S| ≤ 30.7M, |T| ≤ 132M ≪ i32 (s134), so the
  only failure mode is a layout/lane-order bug, which exact integer
  comparison catches.
- H2 epilogue order: f32 epilogue `d_q8*(d*S − dmin*M)` (Q4) /
  `(d_q8*d)*T` (Q6), each op rounded to f32 in that order, is
  bit-identical between sim and oracle mirror on all cases; and a
  reassociated variant differs in bits on at least one seeded case
  (so op order must be pinned in the engine contract, not left to
  the compiler). Why: f32 mul/add are not associative; S/M/T exact
  does not by itself pin the last bit.
- H3 op counts: instrumented sim counts per 256-block match the
  s134 formulas exactly — Q4: 8 packed loads, 16 unpack ops,
  16 SDOT; Q6: 16 loads, 0 unpack, 16 SDOT — i.e. Q4 unpack:SDOT
  = 1:1, the modelled issue-pressure risk. Why: counts are a pure
  function of the loop shape; any mismatch means the sim and the
  design describe different kernels.
- H4 dispatch safety: the dispatch policy function never selects
  an SDOT/USDOT rung without the corresponding HWCAP bit, USDOT
  requires I8MM **and** DotProd bits, an unsupported override falls
  back (warn) rather than selecting, and the scalar kill-switch
  always wins — over all 2^2 HWCAP combos × override set. Why:
  compile-time assumption of dotprod is the crash risk s134 flags;
  policy must be total and safe-side.
- H5 traffic arithmetic (modelled): s135 repacked weights for
  Qwen3-0.6B Q4_K_M total 457.7 MB vs 390.5 MB orig (+17.2%),
  recomputed from block counts (Q4_K 1,490,944 blocks × 152 B,
  Q6_K 837,120 × 276 B); at a modelled 20 GB/s usable DRAM that is
  a ~44 tok/s decode ceiling vs ~51 orig-layout — i.e. if decode
  is DRAM-bound (s134 modelled), the repack byte cost is a real
  tax the on-device A/B must repay via unpack saved, especially
  Q6 centered-i8 (1.31×). Prediction: arithmetic reproduces s135's
  published totals within rounding.
- H6 R=4 interleave: deinterleaving `[j][k][row]` groups in the
  sim reproduces per-row oracle S/M/T for all 4 rows, and padded
  rows (row count not a multiple of 4) dot to exactly 0. Why:
  s135 contract; a stride bug here corrupts every row silently.

## Design: engine path

### Where it hooks

Same seams as the x86 dispatch design (`docs/DISPATCH-AUTOTUNE-ENGINE.md`,
s340), one more rung family, selected once at engine init, branched
once per tensor — never per block:

```
engine init (once)
  dispatch_init(override) -> {decode_fn, prefill_fn, rung, source}
    arch ladder: x86 CPUID ladder (s230) | aarch64 HWCAP ladder (here)
    aarch64: getauxval(AT_HWCAP)
      HWCAP_ASIMDDP clear        -> scalar/portable rung only
      HWCAP_ASIMDDP set          -> neon-sdot rung (baseline)
      + HWCAP_I8MM set           -> neon-usdot variant eligible
                                    (Q4 centering+correction drop out;
                                    still gated on device A/B, s134)
    override RATTLE_DISPATCH=scalar is the kill-switch on every arch;
    unsupported override -> warn + static fallback, never select
  banner: dispatch=<rung> source=override|auto|static, trust label
matvec_q (decode) / matmat (prefill): branch once per tensor
```

Regimes stay separate (s340): decode is the SDOT matvec (R=4 row
interleave, activation vector reused across rows); prefill is
token-outer / weight-inner tiling of the same block dot (no
SDOT-by-lane in base NEON, s134 point 5), so prefill rung choice
is independent and may stay portable until measured.

### Load path

GGUF tensors repacked once at load to s135 layouts (Q4 152 B/block
subblock-major nibbles + pre-extracted scales/mins; Q6 276 B/block
centered i8), tensor-by-tensor, orig dropped after conversion so
peak RSS is orig+repacked for one tensor, not the model. Row
counts pad to R=4 with canonical zero blocks (dot = 0, H6).
Activation quantized to Q8_K once per matvec (ggml-exact quantizer,
perf-intdot), outside the row loop; `bsums` serve both the Q4 min
term and the +8·Σq centering correction.

### Threading (modelled, device-gated)

Decode threads pinned to the 2× Cortex-A78 cluster first; A55 spill
only to saturate DRAM, since s134 modelling says decode is
DRAM-bound, not dot-bound (~46% of one A78's modelled SDOT peak at
the optimistic ceiling). Migration to A55 mid-token and thermal
throttling are device measurements, not design assumptions.
Threading shape reuses the engine's existing row-split pool; the
rung changes the per-row body, not the partitioner.

### Exactness / trust contract

- One integer contract across rungs: S/M/T exact (H1), f32 epilogue
  op order pinned (H2). Selection cannot change results; gate is
  gen_sha identical under every forced rung + auto, as s340.
- Trust labelling: Rattle codegen is x86-only and the A64 model has
  no SIMD forms (s134), so a NEON body today is foreign/unproved C
  behind the contract — same decision class as foreign VNNI, Jon's
  call, labelled in banner/docs/release wording. Dispatch must not
  launder trust. Boundary requires (q ∈ [−127,127], block bounds)
  runtime-checked if foreign.
- Rollback: `RATTLE_DISPATCH=scalar`, or drop the foreign object;
  engine reverts bit-identically.

### Rollout gates (in order, none skipped)

1. On device: HWCAP dump (ASIMDDP/I8MM actually present), kernel vs
   oracle on real Qwen3-0.6B blocks [phone t1].
2. Microbench: STREAM-style triad + SDOT throughput [phone t1/t2],
   R ∈ {1,2,4}, Q6 centered (276 B) vs packed-6-bit variant — the
   H5 byte-tax A/B. If DRAM binds and unpack doesn't, Q6 packed
   wins and s135 layout changes before engine wiring.
3. Engine A/B same-session [phone t2/t4]: neon-sdot vs scalar rung,
   decode tok/s + gen_sha identity; claim only measured numbers.
4. Only then: default-on consideration + Jon's foreign-body trust
   decision recorded; notebook/docs updated in the same change.

Non-goals: Mali-G68 GPU decode (same DRAM ceiling + dispatch sync,
s134), SMMLA prefill before I8MM presence is measured, any
cross-machine ratio vs the 3450U/VM numbers.

## Hypotheses checked

Run: `python3 sim.py` [VM x86_64, Python 3.12] → `sim.txt`,
`RESULT PASS all (2010 block cases)`. No NEON executed, no phone
number claimed anywhere below.

| # | predicted | measured [VM x86 sim] | verdict | what it changes |
|---|---|---|---|---|
| H1 | S/M/T diff exactly 0 | 2010 cases diff=0; max\|S\|=30,723,840, max\|T\|=132,128,768 (bound cases hit the s134 bounds), i32 headroom ×16 | held | integer contract is sim-exact; remaining risk is purely device/layout, gated in rollout step 1 |
| H2 | pinned epilogue bit-identical; reassoc differs somewhere | pinned 2010/2010 identical; reassociated differs in 991/2010 cases | held, stronger than expected | epilogue op order is load-bearing in ~half of blocks — must be pinned in the rung contract and compiler flags (no fast-math reassoc) or gen_sha identity across rungs fails |
| H3 | Q4 8 loads/16 unpack/16 SDOT; Q6 16/0/16 | Q6 exact; Q4 loads/SDOT exact but unpack = **32** (vand+vsub, vshr+vsub per subblock, confirmed against `perf-neon/neon_kernel.h` source) | **failed for Q4** | s134's "~1 unpack op per SDOT" undercounts 2×; real ratio 2:1, so Q4 issue pressure is the top device risk, ahead of DRAM. Mitigations to A/B on device, in order: USDOT if I8MM present (drops both vsub → 16 unpack, 1:1); biased-nibble repack `u XOR 8` (vshl+vshr lo, vshr hi → 24 unpack, 1.5:1, same bytes); pre-centered i8 Q4 (0 unpack, 280 B/block — H5 byte tax likely kills it). Activation loads (16/block single-row) also uncounted in s134; R=4 interleave amortizes them, another reason R is a device A/B not a constant |
| H4 | dispatch never unsafe | 20/20 HWCAP×override combos safe; unsupported override → scalar+warn; kill-switch always wins; I8MM without DotProd → scalar | held | policy function is total/safe-side; port as-is, banner the rung+source |
| H5 | 390.5 → 457.7 MB (+17.2%) | reproduced exactly; modelled @20 GB/s ceiling 51.2 → 43.7 tok/s | held (arithmetic) | repack byte tax is real if DRAM-bound; Q6 centered-vs-packed A/B (rollout step 2) decides layout before engine wiring, Q4 repack (+5.6%/block) is cheap by comparison |
| H6 | R=4 interleave exact, pad=0 | 6 rows padded to 8, all rows exact, pads dot 0 | held | s135 stride contract sim-verified at engine-row granularity |

Net: engine path is design-complete and arithmetic-exact in sim;
the two open risks are both device-only — Q4 unpack issue rate
(2:1, H3) and repack byte tax vs DRAM (H5) — and both are settled
by rollout steps 1–2 on Jo's phone, not by more x86 work. Foreign/
unproved-C trust decision (Jon's, cf. VNNI) still gates default-on.

Files: `sim.py` (exact sim + dispatch policy + traffic arithmetic),
`sim.txt` (run output). Run: `python3 sim.py`.
