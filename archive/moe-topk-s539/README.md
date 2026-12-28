# MoE top-k routing exactness, expanded (s539)

Row s539 "MoE topk routing exact expand" (group Refill 2026-12-28: moe).
Disjoint dir `moe-topk-s539/` only; `kernels-moe/` (s113) is linked
read-only, not edited. No kanban/STATUS/shipped-engine edits from this
worker, no download, no VNNI, no promotion (Jon's call).

## Why / what this expands

s113 proved `moe_route` (logit-select insertion top-k, ties to lower id,
exp only on selected, renormalise) on one synthetic case (E=8, k=3), one
crafted tie (3 equal top logits, k=2), and k guards (k=0, k>E), plus a
routing bench at E=256, k=8 (0.43 us/token [VM t1]). That leaves the
routing contract untested exactly where an integration would break:

- Ties at scale: quantised/coarse router logits, constant logits,
  k=E, k=1, E=1 — tie-break and boundary semantics are asserted, not
  exhaustively checked.
- Non-finite logits: a NaN/+Inf/-Inf router logit (overflow upstream,
  masked expert) — current behaviour is unspecified. Silent NaN weights
  would poison the whole token output with no error code.
- Invariances an integration may rely on: shift invariance (adding a
  constant to all logits), permutation equivariance, weight underflow
  when the k-th logit is far below the max.
- Scaling: insertion top-k is O(E + accepted*k) with worst case
  ascending logits (every element shifts k). Whether a binary-heap
  variant ever wins at plausible MoE shapes (E=64..256, k=6..8) or only
  at large k / adversarial order decides if s113's simple loop is the
  final shape.

## Plan

- `probe.c` links `../kernels-moe/moe.c` unchanged and adds, in this dir
  only: (a) an independent f64 oracle (full sort by (-logit, id),
  softmax-renormalise in f64 — different algorithm from insertion);
  (b) `route_checked`, a pre-scan wrapper: reject NaN/+Inf and the
  all-(-Inf) case with a distinct rc (-5) before touching outputs,
  allow -Inf as a masked expert when >=1 finite logit exists (its
  renormalised weight is then exactly exp(-Inf-mx)=0), otherwise call
  `moe_route` unchanged; (c) `route_heap`, a min-heap top-k with the
  same tie semantics and the same exp/renormalise order, so outputs
  should be bitwise identical to `moe_route` on finite inputs.
- Exactness suites: exhaustive binary logits (E=1..10, all 2^E
  assignments, all k) and ternary {-1,0,2} (E<=8, all 3^E, all k) vs
  oracle; seeded random suites over E in {1,2,3,8,64,128,256},
  k in {1,2,4,8,16,32} (k<=E), distributions: gaussian-ish,
  0.5-quantised (heavy ties), scale x30 / x0.01, shifted +-100,
  ascending, descending, constant, single spike; edge k=1 / k=E / E=1;
  non-finite matrix (NaN/+Inf/-Inf at first/middle/last, all-(-Inf),
  all-(+Inf), masked -Inf with k>E_finite); shift c in
  {-100,-10,10,100,1e6,1e8}; permutation equivariance (distinct
  logits); underflow gaps {80,90,100,110,200}.
- Bench [VM t1], `taskset -c 0`, interleaved paired rounds, median
  ratio, A/A control (insertion vs itself): insertion vs heap vs
  checked over E in {64,128,256,512,1024} x k in {1,4,8,16,32},
  random logits (64 pre-generated vectors cycled) and ascending logits
  (insertion worst case) at selected shapes. Load is high tonight
  (parallel waves), so ratios + A/A, not absolutes, are the evidence;
  absolutes labelled [VM t1 contended] if loadavg > 2.

## Hypotheses

Written and committed before any probe ran (CLAUDE rule 12). Speed
numbers [VM t1] unless labelled contended.

- H1 (exhaustive ties): binary + ternary exhaustive suites match the
  oracle ids exactly on 100% of (assignment, k) cases, weights within
  2e-6 abs of f64, sum-to-1 within 2e-6. Insertion shifts only on
  strict `<`, so equal logits keep lower ids first — any failure is a
  tie-break bug s113's single crafted case could not see.
- H2 (random exactness): across all random suites, ids exact vs f64
  oracle on 100% of cases (f32 logit order = f64 order of the same
  f32 values, so no near-tie ambiguity), max weight error < 2e-6,
  |sum-1| < 5e-6 even at k=32. Error should grow only with k (wsum
  rounding), not E (exp only on selected).
- H3 (boundaries): k=1 weight is exactly 1.0f bitwise; k=E weights
  equal full softmax within 2e-6; E=1,k=1 gives id 0 weight 1.0f;
  constant logits give ids 0..k-1 at weight 1/k within 1e-6.
- H4 (non-finite is silent today): `moe_route` returns MOE_OK with all
  weights NaN for any single NaN (any position), any +Inf, and
  all-(-Inf) — no error code, NaN poisons every weight via wsum.
  Single -Inf among finite is benign: not selected unless forced, and
  then weight exactly 0. `route_checked` rejects NaN/+Inf/all-(-Inf)
  with rc=-5 leaving outputs untouched (sentinel check), allows masked
  -Inf, and is bitwise identical to `moe_route` on every finite +
  masked case in the suites.
- H5 (invariances + their f32 limits): shift c in {-100,-10,10,100}
  keeps ids exact and weights within 1e-6; c=1e6 (f32 spacing 0.0625)
  already changes some ids on gaussian logits (gaps below spacing
  collapse to ties -> lower id wins); c=1e8 (spacing 8) collapses
  almost all to ties, ids = 0..k-1 for most cases. Permutation
  equivariance exact for distinct logits. Underflow: gap >= 110 gives
  weight exactly 0.0f with sum still 1 within 1e-6; gap 90 is f32
  subnormal territory (rel. error vs f64 > 1%, abs error < 1e-38,
  harmless).
- H6 (heap crossover): on random logits heap is slower than insertion
  at k<=8 for all E<=1024 (ratio heap/insertion time 1.1-2.5x — heap
  sift branches vs insertion's mostly-reject scan) and only reaches
  parity or wins at k=32, E>=512. On ascending logits (insertion
  worst case, every element shifts k) heap wins >= 2x at E=1024,k=32
  and >= 1.3x at E=256,k=8. If H6 holds, s113's insertion loop is the
  right shape for real MoE dims (E<=256, k<=8, router logits not
  adversarially sorted) and heap is insurance only for large-k.
- H7 (checked overhead): `route_checked` / insertion time ratio
  1.05-1.30 at E=256,k=8 random (one extra isfinite scan of E f32 vs
  0.43 us routing) and < 1.10 at k=32 (scan amortised). If it exceeds
  1.30, the scan should be fused into the selection loop instead of a
  separate pass before any integration.
- H8 (scaling): insertion ns/token at k=8 random grows ~linearly in E:
  E=1024 / E=256 time ratio 3.0-4.5. Ascending k=32 grows faster than
  linear in k at fixed E=1024: k=32/k=8 ratio >= 2.5 (shift work),
  while random k=32/k=8 ratio < 1.8 (most elements rejected by the
  threshold compare). A/A control ratio within 0.95-1.05 or the bench
  is not evidence.

## Exploratory follow-up (NaN sweep) — hypotheses before running

Stated after check.txt, before the sweep ran. check.txt showed a single
NaN at position 4 of 8 was silently ignored (correct ids, no NaN
weights) while NaN first/last poisoned all weights — position-dependent,
contrary to H4's "any NaN poisons". Sweep: NaN at every position
(E=8, ascending base), plus NaN injected at a random position into
1000 gauss vectors (E=128, k=8), classified poisoned (any NaN weight) /
benign (ids+weights equal routing with NaN treated as -Inf) /
wrong-finite (finite weights, wrong ids).

- P1: poisoned fraction in the random sweep is 20-60% — NaN survives
  selection iff few enough larger logits arrive after it to evict it
  from the insertion list; benign otherwise; wrong-finite ~0% (if NaN
  is evicted, the remaining selection is exactly the finite top-k).
  Either way the contract is position-dependent silent behaviour,
  which is the argument for the checked guard regardless of fraction.

## Exploratory follow-up (checked cost) — hypotheses before running

bench-run1 [VM t1 contended, loadavg ~4.8]: checked/insertion paired
ratio 1.93 at E=256,k=8 random — H7's 1.05-1.30 failed as implemented.
Disassembly: the pre-scan is scalar, 3x ucomiss/elem (~13 insns), i.e.
the guard costs about as much as routing itself. Two cheaper shapes,
same contract, both must stay bitwise identical on allowed inputs:
`checked_bit` (branchless exponent-bit scan: masked bits with -Inf
mapped to 0, reject if max >= 0x7f800000 or no finite) and
`checked_fused` (insertion loop copied into this dir with the
non-finite test fused into the single selection pass).

- P2: checked_bit/insertion <= 1.35 and checked_fused/insertion
  <= 1.15 at E=256,k=8 random [VM t1 contended, paired median, A/A
  within 0.95-1.05 for the shape to count]. If fused holds, the guard
  is free enough to ship fused; a separate pre-scan pass is not.

- P3 (stated after bench-run2, before running): bench-run2 showed
  checked_bit x1.84 and checked_fused x1.64 at E=256,k=8 random
  (A/A x0.99) — P2 failed; scalar compare/max chains cost ~2-3
  cycles/elem however they are arranged. An AVX2 vector pre-scan
  (8 f32/op: cmpunord | cmpeq(+Inf) for bad, exponent-eq for
  finite-any; no VNNI) should bring checked/insertion <= 1.15 at
  E=256,k=8 and <= 1.25 at E=1024,k=8. If P3 also fails, the honest
  conclusion is the guard costs ~0.4 us/layer/token scalar and should
  be justified in token terms (x48 layers vs expert-matvec token
  time), not routing-relative terms.

## Results

Run: `bash build.sh && taskset -c 0 ./probe` (`check.txt`, ALL GATES
PASS) and `taskset -c 0 ./probe bench` x3 (`bench-run{1,2,3}.txt`;
run1 = insertion/heap/scalar-checked, long blocks, several A/A cells
corrupted by contention; run2 = +bit/fused, shorter blocks; run3 =
+mavx2 SIMD scan — flag change also auto-vectorised parts of heap/fused,
so cross-run variant ratios are not comparable, within-run paired
ratios are). Loadavg 4.7-5.9 on 4 vCPU throughout (parallel waves):
all speed numbers [VM t1 contended], paired median ratios with A/A
control are the evidence, absolutes are indicative. `vpdpbusd` count 0.

Correctness (`check.txt`): 122,746 cases vs the f64 full-sort oracle —
exhaustive binary 18,434 + ternary 73,812 (every assignment, every k),
random 30,500 (10 distributions x E/k grid + k=E). Ids exact on 100%,
max weight error 4.47e-07, max |sum-1| 3.31e-06. Heap, scalar-checked,
bit-checked, fused-checked and SIMD-checked all bitwise identical to
`moe_route` on every finite case. Boundaries: k=1 weight exactly 1.0f
(1000 trials), E=1, constant logits ids 0..k-1 at 1/k.

Non-finite is the real finding. `moe_route` returns MOE_OK in every
non-finite case tested. +Inf (any position), all-(+Inf) and all-(-Inf)
poison all weights to NaN. A single NaN is position-dependent silent
behaviour: E=8 sweep poisons at pos 0,1,7 and is benign at pos 2-6;
random injection (E=128, k=8, 1000 trials) gives poisoned 65, benign
847, wrong-but-finite ids/weights 88 — i.e. 15.3% of single-NaN cases
silently corrupt routing, the rest look fine, so it would present as
intermittent wrong experts, not a crash. Single -Inf is benign (masked
expert; forced selection gets weight exactly 0, verified 2-finite k=4).
All checked variants reject NaN/+Inf/all-(-Inf) with rc=-5 (pre-scan
variants leave outputs untouched), allow masked -Inf, and are bitwise
identical on allowed inputs.

Invariances: shift |c|<=100 keeps ids exact (200/200) with max |dw|
1.04e-06 at |c|=100, 1.49e-07 at |c|=10; c=1e6 breaks ids in 139/200
cases, c=1e8 in 200/200 (f32 spacing collapse, as predicted).
Permutation equivariance exact (0/1600 slots). Underflow: gap>=110
weight exactly 0.0f, sum still 1; gap=100 rel. error 1.7% (subnormal),
gap=90 only 4.8e-07 — abs errors <1e-38, harmless either way.

Speed [VM t1 contended], paired median ratios vs insertion, run3
(A/A 0.98-1.02 on cited cells; two cells, E=64/128 k=32, show x3-4
outlier ratios for single variants with A/A ~1.0 — contention bursts,
disregarded): insertion E=256,k=8 random 416 ns (s113: 430 ns quieter),
E=128,k=8 284 ns, E=1024,k=8 1068 ns. Heap loses at every k>=4 shape
random (k=8: x1.22-1.84; k=32: x1.35-1.57) and every ascending shape
(x1.15-3.05); it wins only k=1 (x0.56-0.69, run3 mavx2 build; parity
in run2). No heap crossover exists at E<=1024, k<=32 — insertion's
mostly-reject scan plus heap's sift/sort branches decide it, even in
insertion's ascending worst case (E=1024,k=32 ascending insertion
24.8 us vs heap x1.22 slower). Guard cost at E=256,k=8: scalar
pre-scan x1.84, bit-scan x1.75, fused x1.51, AVX2 scan x1.09. In token
terms even the scalar guard is ~0.35 us/layer extra (~17 us/token at
48 layers) against a per-layer expert cost of 31 ms scalar / ~1.3 ms
AVX2-estimated (s113 shape) — token-negligible; SIMD makes it
routing-relative negligible too. k-scaling is insertion's real cost:
random k=32/k=8 time ratio ~4.8-5.0 at E=1024 (shift latency chains),
ascending 3.4x; if a future arch used k>=32, selection shape should be
revisited (threshold-select, not heap, per these numbers).

What this does not prove: real Qwen4 router semantics (softmax-renorm
assumed from s112/s113; sigmoid/no-renorm variants untested — no
authorised GGUF, Jon hard gate), and nothing about expert matvec speed
(s540/s541). Integration recommendation if promoted (Jon's call): keep
s113 insertion loop as-is, add the AVX2 checked scan (or scalar
pre-scan where AVX2 is unavailable) with rc=-5, treat -Inf as masked
expert. No shipped-engine edit made here.

## Hypotheses checked

| # | predicted | measured | verdict |
|---|---|---|---|
| H1 | exhaustive ties ids exact 100%, weights/sum within 2e-6 | 92,246 exhaustive cases exact; global max werr 4.47e-07 | held |
| H2 | random ids exact, werr <2e-6, sum <5e-6 | 30,500 cases exact, sum err max 3.31e-06 | held |
| H3 | k=1 exactly 1.0f, k=E softmax, E=1, constant 0..k-1 | all exact/within 1e-6 | held |
| H4 | any NaN/+Inf/all-(-Inf) => MOE_OK + all-NaN weights; checked rc=-5, bitwise | +Inf/all-Inf held; single NaN poisoned only 6.5%, wrong-finite 8.8%, benign 84.7% (random E=128k=8); checked contract held for all 4 variants | partially failed: NaN behaviour is position-dependent intermittent corruption, worse than uniform poisoning for debuggability — guard argument strengthened |
| H5 | shift ids exact \|c\|<=100, dw<1e-6; 1e6/1e8 collapse; perm exact; gap>=110 zero, gap90 rel err >1% | ids exact, dw 1.04e-06 @\|c\|=100; 139/200 and 200/200 id breaks; perm 0/1600; gap110 zero, gap90 rel err 4.8e-07 (>1% only at gap100) | partially failed: dw line missed by 4% at \|c\|=100; subnormal rel-err boundary is gap~100 not 90. Both harmless magnitudes |
| H6 | heap slower k<=8, parity/win k=32 E>=512 random; heap wins ascending >=2x E1024k32, >=1.3x E256k8 | heap slower at all k>=4 random (k32 x1.35-1.57) and all ascending (x1.15-3.05); wins only k=1 | FAILED: no crossover at E<=1024,k<=32. Insertion is final shape; large-k revisit should try threshold-select, not heap |
| H7 | scalar checked ratio 1.05-1.30 @E256k8, <1.10 @k32 | x1.84-2.05 @E256k8, x1.33-1.52 @k32 | FAILED as implemented: scalar guard ~ routing cost itself. Token-relative cost still negligible; SIMD scan (P3) fixes routing-relative |
| H8 | E1024/E256 insert ratio 3.0-4.5 @k8; asc k32/k8 >=2.5; random k32/k8 <1.8 @E1024 | 2.57-2.69; asc 3.36; random 4.8-5.0. A/A 0.98-1.02 cited cells | partially failed: E-scaling sublinear (fixed expf overhead ~130ns), k-scaling far worse than predicted (shift chains) — k, not E, is insertion's cost driver |
| P1 | NaN random sweep poisoned 20-60%, wrong-finite ~0% | poisoned 6.5%, wrong-finite 8.8%, benign 84.7% | FAILED both fractions; 15.3% silent corruption total is the number to quote |
| P2 | checked_bit <=1.35, checked_fused <=1.15 @E256k8 | x1.75-1.84, x1.51-1.64 | FAILED: scalar chains ~2-3 cyc/elem however arranged |
| P3 | AVX2 scan checked <=1.15 @E256k8, <=1.25 @E1024k8 | x1.09, x1.17 (A/A x1.00 both) | held |

Belief updates: (a) s113 routing semantics are exact far beyond the
original single case — ties, boundaries, invariances all hold;
(b) the one real hazard is non-finite logits, and it is intermittent
(15.3% silent corruption per single NaN), so a guard with an error
code is worth its ~9% routing-relative / ~0.03% token-relative cost;
(c) heap top-k is a dead end at MoE dims — do not re-propose it
without k>>32 or E>>1024 evidence; (d) insertion cost scales with k
much more than E, so arch changes in k matter more than expert count
for router cost.
