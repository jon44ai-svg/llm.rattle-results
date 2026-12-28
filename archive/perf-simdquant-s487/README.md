# perf-simdquant-s487 — SIMD quantize variants, exact (s487)

Row s487: "Kernel simd quantize variants". Disjoint dir
`perf-simdquant-s487/` only; shipped `engine-v19-kvauto` untouched,
nothing integrated/promoted (Jon's call), no downloads, no VNNI, no
AVX-512 (AVX2 form only, also runs on Jon's 3450U), no .kanban/STATUS
edits from this worker.

## Why / what is already known (not re-measured as novelty)

- s120 (`perf-q8quant/`): C AVX2 magic-rounding quantizer ~210-222
  ns/block [VM t1], 2.2-2.5x vs best scalar; VNNI bsums bought
  nothing. Quant share: ~1.03% decode, <=3.51% prefill incl. scatter
  (profile2) — ceiling math there stands.
- s183 (`engine-v18-simdquant/`, now in shipped engine): Rattle
  `Simd<f32,8>` form is exact but only ~1.11x micro paired [VM t1]
  because Rattle Simd has no vector f32->i32 cast / f32-bits
  reinterpret; the scalar lane cast was ~82% of the block.
- s208 guards (shipped): `quantize_block` now also runs a scalar
  `guard_finite` loop over all 256 elements before the SIMD amax —
  never priced. s467: bsums are unread by Q6-only consumers
  (43% of prefill blocks, decode down/logits), priced there only
  inside `quantize_repack` scatter, not in the pure quantizer.

Unpriced variants this row tests, all against the s120 semantics
(signed max first-wins ties, amax==0 -> zero block, iscale=-127/max,
qs=min(127, nearest_int(iscale*x)) round-half-even, no lower clamp,
bsums=16-sums, d=1/iscale; hypothesis H from s174: finite x,
amax==0 or >=2^-121):

- `base` — s120 form: magic add/and/sub, 128-bit packs, bsums by
  cvtepi8+madd_epi16 in a separate pass over qs. `baseAA` = identical
  code, A/A noise control.
- `cvt` — `_mm256_cvtps_epi32` direct round-half-even (MXCSR default)
  instead of magic add/and/sub; rest identical to base.
- `cvt_sad` — cvt + bsums via biased `sad_epu8` (xor 0x80, sad vs 0,
  pair-combine, -2048/group), separate pass over qs.
- `cvt_sad_fused` — sad bsums computed from the packed registers
  inside the qs loop; no qs reload pass.
- `cvt_pack256` — cvt + 256-bit packs (2x packs_epi32 + packs_epi16
  + permute4x64 fixup) instead of 6x 128-bit packs, sad-fused bsums.
- `cvt_nobsums` — cvt, bsums skipped entirely (Q6-only consumer
  ceiling, s467 flag priced in the pure quantizer).
- `cvt_sad_x2` — two blocks interleaved (amax pair, then qs pair)
  for ILP; odd tail block via the single-block path.
- `guard_scalar` — cvt_sad_fused + shipped-form scalar finite guard
  (256x `x*0!=0` fail-check) before quantizing each block, C form.
- `guard_simd` — cvt_sad_fused + finite check fused into the amax
  pass: cmpunord accumulate (OR) + amax finite check, one movemask
  per block, fail flag returned. (Inf also surfaces as amax=inf;
  NaN is what the cmpunord accumulator exists for.)

Exactness gate: full Q8K memcmp vs scalar oracle (d bits, qs,
bsums) on edge blocks (zero, -0, negative spike, +/-amax ties both
orders, 1e-30, 1e30 ties, all-equal, single nonzero, subnormal dust
with amax>=2^-121) + >=2000 random blocks at 5 scales, every variant
(`cvt_nobsums`: qs/d memcmp + bsums sentinel untouched). Plus a
rounding-equivalence sweep: cvtps vs magic nearest_int over dense
[-200,200] incl. every .5 tie and random in-range bit patterns.
Guard variants additionally: NaN/+inf/-inf blocks must be flagged,
finite edge blocks must not. Any mismatch aborts before timing.

Bench: rows 1024 (4 blocks, hidden) and 3072 (12 blocks, ffn),
32-row ring, interleaved rotated rounds, `taskset -c 0`,
CLOCK_THREAD_CPUTIME_ID (excludes steal under wave19 sibling load),
median ns/block + median paired same-round ratio vs base [VM t1].
Absolutes are C-form; transfer to Rattle needs the cast intrinsic
(s183) except where noted in Hypotheses checked.

## Hypotheses

Written before any code was built or run (CLAUDE rule 12); never
edited after results exist. All speed numbers [VM t1].

- H1 (exactness): every variant bit-identical (memcmp) to the scalar
  oracle on all edge+random blocks, cvtps==magic on the whole
  rounding sweep, guards flag exactly the non-finite blocks. Why:
  cvtps and magic are both round-half-even and |iscale*x|<=127+ulp
  under H, so both land in [-128,127] identically incl. .5 ties;
  sad/pack256/x2 only regroup exact integer ops; packs saturate
  only outside [-127,127], unreachable after min(127) under H.
  Falsifier = any memcmp diff (indexing/permute bug, not rounding).
- H2 (cvt vs magic): cvt/base paired >= 1.03 at 3072 [VM t1],
  expected 1.03-1.12. Why: per 8 elems magic is add+and+sub (3 ops,
  2 ports) vs 1 cvtps; but cvtps throughput on this host may be
  1/cycle-class, capping the win — if <1.03, magic is not the bound
  and the s183 cast gap is about cast existence, not its form.
- H3 (sad bsums): cvt_sad/cvt paired >= 1.03 and
  cvt_sad_fused/cvt_sad >= 1.02 at 3072 [VM t1]. Why: madd bsums =
  16x(load+cvtepi8+madd+extract+add+2 hadd+cvtsi) with serial hadd
  chains; sad = 8x(load+xor+sad+combine); fused also drops the qs
  reload pass. If fused <1.02 over separate, qs is L1-hot and the
  pass structure doesn't matter, only the op choice.
- H4 (no-bsums ceiling): cvt_nobsums/cvt_sad_fused paired
  1.05-1.15 at 3072 [VM t1]. Why: sad-fused bsums is ~8 sad + xor +
  combines per block against a ~210 ns/block base. This prices the
  s467 flag in the pure quantizer: engine ceiling = this share x
  43% of prefill blocks x <=3.5% quant_repack share (sub-0.1%
  prefill) unless the ratio is >>1.15 — Rattle-expressible today
  (a flag), unlike cvt.
- H5 (pack256): cvt_pack256/cvt_sad_fused paired >= 1.02 at 3072
  [VM t1]. Why: 3 packs + 1 permute vs 6 packs per 32 elems, packs
  are shuffle-port bound. If <1.02, shuffle port is not saturated.
- H6 (x2 interleave): cvt_sad_x2/cvt_sad_fused paired 1.00-1.08 at
  3072 [VM t1], recommend only if >=1.03. Why: single-block form has
  serial chains (amax h-reduce -> iscale div -> qs; bsums hadd);
  interleaving hides latency only if not already throughput-bound
  at ~210 ns/block (~1.2 Gelem/s, s120).
- H7 (guard cost): guard_scalar/cvt_sad_fused paired <= 0.85 at
  3072 [VM t1] (scalar 256-iteration check is a first-order cost,
  possibly making shipped quantize slower than the s183 micro
  suggested); guard_simd/cvt_sad_fused >= 0.95 (cmpunord+or fused
  into amax loads, one movemask/block). If H7 holds, the actionable
  shipped-engine fix is a SIMD finite check (Rattle-expressible via
  Simd cmp+bitmask, no cast needed) — bigger than any qs-loop win
  available without the cast intrinsic.
- H8 (A/A noise): baseAA/base paired median within 0.99-1.01 at
  both shapes [VM t1] under CPU-time + same-round pairing; if not,
  quote only ratios that clear the A/A spread.
- H9 (decision gate): recommend a form for integration only if exact
  AND >=1.10x base at 3072 (quant share is ~1% decode / <=3.5%
  prefill incl. scatter, so <1.10 quant = <~0.35% engine, below
  bench noise); prediction: cvt_sad_fused or cvt_pack256 clears it,
  but transfer is blocked on the Rattle vector-cast intrinsic
  (s183) — the immediately actionable items are the no-bsums flag
  (H4) and SIMD guard (H7), both Rattle-expressible today.

## Hypotheses (addendum, written after run1, before guard_qs runs)

run1 (guard_scalar in accumulate form) showed the scalar guard
dominating; two corrections/additions before final runs, H1-H9
unchanged: (a) `guard_scalar` becomes fail-fast
(`if (x[j]*0!=0) return 1`), faithful to shipped `guard_finite`
which fails on first bad element rather than accumulating a count;
(b) new variant `guard_qs`: finite check via the qs themselves —
NaN lane -> cvtps indefinite 0x80000000 -> min(127) keeps it ->
packs saturate to -128, and qs==-128 is impossible under H
(iscale*x > -127.5, rounds to >= -127); inf surfaces as amax=inf;
amax==0 path (where a NaN could hide behind max_ps operand order
and skip the qs loop) does an explicit cmpunord scan, rare path.
Per 32 elems: cmpeq_epi8 + or-accumulate (2 ops) vs guard_simd's
4x(cmpunord+or) in the amax pass (8 ops).

- H10 (guard_qs): exact on finite blocks, flags NaN (incl.
  NaN+zeros amax==0 block and all-NaN) and +-inf, and
  guard_qs/cvt_sad_fused paired >= 0.98 at 3072 [VM t1], i.e.
  cheaper than guard_simd's run1 0.946. Why: 4x fewer guard ops,
  fused into the qs loop where q32 is already in a register.
  Falsifier: any missed non-finite case (operand-order hole) or
  ratio <= guard_simd's.

## Results [VM t1]

Final code = run3/run4 (`run1.txt` = pre-guard_qs, accumulate-form
scalar guard; `run2.txt` = guard_qs before its zero-path scan was
moved out-of-line — inlined+unrolled it cost 0.905x, a code-bloat
artifact, fixed by `noinline`). Loadavg 1.0-6.7 during runs (wave19
siblings); CPU-time + paired same-round medians are the claim,
ranges in run files are wide from contention spikes. Absolutes
run3, cols=3072: scalar 254, base 157, cvt 152, cvt_sad 141,
cvt_sad_fused 141, cvt_pack256 145, cvt_nobsums 131, cvt_sad_x2 147,
guard_scalar 324, guard_simd 148, guard_qs 144 ns/block [VM t1].
(Base 157 vs s120's ~210: different host, EPYC 9D64 vs 9D25, and
CPU-time vs wall — do not cross-compare absolutes; ratios only.)

Paired medians, run3/run4, cols=3072 (1024 in run files, same
ordering): cvt/base 1.039/1.048, cvt_sad/cvt 1.083/1.081,
cvt_sad_fused/cvt_sad 0.987/0.987, cvt_nobsums/cvt_sad_fused
1.076/1.059, cvt_pack256/cvt_sad_fused 0.976/0.970,
cvt_sad_x2/cvt_sad_fused 0.968/0.978, guard_scalar/cvt_sad_fused
0.436/0.428, guard_simd/cvt_sad_fused 0.949/0.943,
guard_qs/cvt_sad_fused 0.973/0.979, guard_qs/guard_simd
1.025/1.028, baseAA/base 0.992/1.001, cvt_sad_fused/base
1.118/1.121, cvt_pack256/base 1.087/1.097 [VM t1].

## Hypotheses checked

- H1 exactness: HELD. All 12 variants memcmp-identical to scalar
  oracle over 4096 blocks (edge + random, 5 scales; nobsums qs/d +
  bsums sentinel untouched); rounding sweep 1,040,401 values, 0
  cvtps-vs-magic diffs; guards flag NaN@0/@255, +-inf, and
  guard_qs also NaN+zeros and all-NaN, not all-zero. (First
  pack256 attempt failed exactness at qs[16] — lane-splice bug,
  caught by the gate, fixed; that is the gate working.)
- H2 cvt vs magic: HELD, low end. 1.039-1.056 paired across
  runs/shapes [VM t1] vs predicted >=1.03, expected 1.03-1.12.
  Magic is a real but small cost; cvtps throughput caps it.
- H3 sad bsums: HALF HELD. cvt_sad/cvt 1.074-1.089 (>=1.03 ✓,
  sad is the single biggest qs-side win), but fused/separate
  0.987-0.997, not >=1.02 — qs is L1-hot, separate pass is as
  fast and simpler. Recommend sad-separate form.
- H4 no-bsums ceiling: HELD. 1.059-1.108 over sad-fused [VM t1],
  inside 1.05-1.15. Engine ceiling stays sub-0.1% prefill /
  similar decode (43% of blocks x ~7% of quant x ~1-3.5% share);
  a trivial flag if touched anyway, not a project.
- H5 pack256: FAILED at 3072 (0.970-0.988 vs fused), +1.4% at
  1024 only — shape/alignment-dependent, not reliable. The
  256-bit packs need permute+2 unpack+insert fixup (7 shuffle ops
  vs 6 packs128); shuffle port was not the bound. Drop it.
- H6 x2 interleave: FAILED. 0.968-0.985 paired [VM t1], below the
  1.00-1.08 range — single-block form is throughput-bound, and
  x2's register pressure costs more than latency hiding buys.
  Do not interleave blocks.
- H7 guard cost: HELD, stronger than predicted. guard_scalar
  (fail-fast, shipped form) = 0.42-0.44x of unguarded fused,
  +183 ns/block over fused at 3072 [VM t1] — the scalar finite
  guard costs MORE than the entire SIMD quantizer (141 ns/block).
  guard_simd = 0.943-0.956, just under the >=0.95 line.
  C-form caveat: shipped Rattle guard_finite loop cost is
  unmeasured and plausibly worse (bounds/indexing, format! fail
  branch); this C number is a lower-bound class estimate.
  Engine-size estimate [VM t1, C-form]: 788 blocks/token decode
  (28/layer x28 + logits) x 183 ns = ~144 us/step, ~0.4% of a
  33 ms decode step; prefill same blocks/token against ~15 ms/tok
  = ~1%. Bigger than the whole cvt+sad win's engine effect
  (~12% of a 1-3.5% share = 0.1-0.4%). Note profile2 shares
  (1.03% decode) predate the s208 guard, so current quant+guard
  share is larger than quoted there.
- H8 A/A: HELD. baseAA/base paired median 0.992-1.008 across
  runs/shapes [VM t1]; medians quotable, per-round ranges are
  contention spikes.
- H9 decision gate: cvt_sad (separate) ~1.13x base and
  cvt_sad_fused 1.12x base clear the >=1.10 C-form gate, but as
  predicted transfer to shipped Rattle is blocked on the vector
  f32->i32 cast intrinsic (s183) — sad bsums alone might be
  Rattle-expressible if Simd exposes sad/min-reduce equivalents,
  untested here. Immediately actionable, Rattle-expressible
  today: replace scalar guard_finite loop with a SIMD check
  (H7/H10) and optionally the no-bsums flag (H4). Neither
  integrated here — disjoint row, promotion is Jon's call.
- H10 guard_qs: MOSTLY HELD. Exact incl. operand-order holes;
  guard_qs/fused 0.967-0.980 [VM t1], just under the >=0.98
  line in run3, at it in run4 (1024: 0.980); consistently
  1.023-1.034x guard_simd, so it is the cheapest exact guard
  measured: ~3 ns/block over unguarded vs ~7 for cmpunord-fused
  vs ~183 scalar. Bonus: it also flags iscale-overflow (tiny
  amax, H violation) via the same -128 sentinel. In Rattle this
  is a Simd<i8,16> min/eq scan over qs — no cast intrinsic
  needed; engine-side A/B is the follow-up that prices transfer.

Follow-ups proposed (not done here): (1) engine A/B replacing
scalar guard_finite with guard_qs-form check in quantize_block,
gen_sha + guard-firing tests as gates; (2) if/when Rattle core
gains vector f32->i32 cast, cvt+sad-separate is the form to port
(1.13x base C-form), not pack256/x2/fused-bsums.
