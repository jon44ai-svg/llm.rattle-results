# perf-qkrope-kv-v2-s494 — fusion qk-norm+rope+kv v2 probe, exact (s494, 2026-12-28)

Foreign-C micro spike + audit only; shipped
`engine-v19-kvauto` and candidate `engine-v19-kvauto-decode2`
untouched, nothing integrated, no promotion (Jon's call).
Disjoint dir on `quill/s494`. No downloads, no VNNI, no
Qwen 3.5/3.8/4. f32 KV path only (default; f16 scalar
convert is s423/s473 territory, not re-litigated here).

## Audit: what v1 (s146, shipped) left on the table

Current `qk_norm_rope_kv` (`engine-v19-kvauto/engine.rt:2734`,
d==128, Qwen3-0.6B nq=16 nkv=8, 28 layers), per layer/token:

1. Per head (24): scalar `ss += x[i]*x[i]` over 128 elems —
   a single sequential f32 dependency chain per head,
   24 x 128 = 3072 dependent adds/layer, heads processed
   strictly one after another. Exactness pins each head's
   accumulation order, but nothing pins heads relative to
   each other: interleaving 2/4/8 independent head chains
   is bit-exact by construction (same operands, same order
   within a head) and exposes ILP the serial form hides.
   A SIMD tree ss would reassociate and is out of scope.
2. Per head, per 16-lane chunk (4): reloads the same
   q_norm/k_norm vectors (8/head) and the same cos/sin row
   vectors (8/head) — 192 norm + 192 rope vector loads per
   layer for 16+8 distinct vectors. s475 priced rope reload
   vs register-hoist alone: inconclusive under contention,
   ceiling <=0.2% decode. Norm reload was not priced.
3. Q apply in place; K RoPE output straight to kcache at
   head stride `cap*d` floats (128 KiB at cap 256), v
   SIMD-copied to vcache in the same chunk loop.

Ceilings (profile2 [VM t1], engine-v11): prefill bucket
`qk_norm_rope_kv` 1.62% (0.290 ms/tok); decode
head_norm+rope 0.33% + kv_write 0.68% = 1.01%
(~0.34 ms/step, ~12 us/layer) pre-fusion, so the shipped
fused component is <= those shares. Any v2 gain is a
fraction of 1.01% decode / 1.62% prefill — bundle-scale,
never a standalone promotion. This probe prices whether
the exact restructures below are worth bundling when the
function is next touched, and which form.

Candidate exact restructures priced (all same per-element
ops/association, no FMA, same ss order per head, same
guard point semantics — ss complete before inv):

- `ss2`/`ss4`/`ss8`: interleave ss chains of 2/4/8 heads
  (Q heads in groups, K heads in groups), apply unchanged.
  inv computed per head after its ss completes.
- `chunkouter`: precompute inv[24] first (serial ss),
  then chunk-outer/head-inner apply: norm+rope chunk
  vectors loaded once per chunk (32 loads/layer total),
  minimal live registers; price is strided head access
  (512 B head stride in q/k, cap*d stride in caches) and
  interleaved KV stores across heads.
- `v2`: ss4-interleaved inv precompute + chunk-outer apply.
- `hoist`: head-inner apply with norm (8) + rope (8)
  vectors register-hoisted across heads; 16 live zmm plus
  working set — spill risk priced.

## Hypotheses (written before runs, rule 12)

Machine [VM t1], `taskset -c 3`, CLOCK_THREAD_CPUTIME_ID,
paired interleaved rounds, order rotated, A/A control;
wave sibling load expected (loadavg ~5 at write time),
absolutes steal-affected, paired medians are the claim.
Component = one layer (16 Q + 8 K heads, d=128, f32 KV,
cap=256 cache stride), 28 rotating layer sets.

- H1 (exactness): every variant bit-identical (memcmp) to
  `cur` on q-out, kcache, vcache [VM t1] across random
  inputs and adversarial cases: all-zero heads (ss=0),
  single spike, subnormal x, huge x with finite ss, tiny
  x (ss underflows to 0), +-0 mixes, zero/negative norm
  weights, synthetic cos/sin outside [-1,1]. Why: identical
  ops per element/head; only scheduling of independent
  heads/chunks changes.
- H2 (ss interleave): `ss4` vs `cur` paired median
  1.10-1.45x on the component, saving 0.8-3.5 us/layer;
  `cur` itself 5-13 us/layer. Why: 3072 dependent f32
  adds at ~3-4 cyc latency ~= 3-4 us serial floor inside
  cur; 4 independent chains should hide most of it behind
  the SIMD apply, ss8 no better than ss4 (apply becomes
  the bound), ss2 between cur and ss4.
- H3 (chunkouter): 0.95-1.15x vs cur. Why: removes ~352
  redundant L1 vector loads/layer but pays strided head
  access, inv[] reload/splat per head-chunk, and KV
  stores interleaved across 8 cache regions 128 KiB apart.
- H4 (v2): ss4+chunkouter 1.15-1.60x vs cur and within
  3% of the best single restructure. Why: ss-chain and
  invariant-load costs are largely disjoint.
- H5 (hoist): 0.98-1.20x vs cur; if it spills (16 live
  zmm + a/b/an/bn/cv/sv working set near the 32-zmm
  limit once addresses/constants count), it lands at the
  low end or below chunkouter despite fewer loads.
- H6 (translation/gate): even at 1.5x component, modelled
  gain <=0.34% decode (1.01% ceiling) and <=0.54% prefill
  (1.62% ceiling) — below any standalone 1.01 promotion
  gate. Bundle-worthy only if H1 exact AND best variant
  >=1.15x paired median in both runs with A/A median
  tighter than the effect; otherwise priced-null and the
  shipped form stands.
- H7 (noise): curAA/cur paired median 0.97-1.03; per-round
  range may exceed +-10% under sibling load. Effects
  inside the A/A median band are inconclusive.

Gate: no integration/promotion from this row regardless;
output is an exact, priced bundle candidate (or a priced
null) for Jon / the next engine touch. Exactness failure
of a variant kills that variant regardless of speed.

## Hypotheses checked (2026-12-28, `run2.txt`-`run4.txt`)

Method: gcc -O3 -march=x86-64-v3 -mavx512f
-ffp-contract=off, 21 rounds x 3000 layer-iters, variant
order rotated per round, 28 rotating layer sets, pos
rotating in cap=256 cache arena, `taskset -c 3`,
CLOCK_THREAD_CPUTIME_ID [VM t1], loadavg1 0.6-1.7 falling
across runs. Hypotheses above were not edited. `run1.txt`
superseded (restrict-alias warning in apply helpers, fixed
before run2; numbers similar). Exploratory arms `ss16x`
(ss16 Q/ss8 K) and `v2ss8x` (chunkouter+ss8) were added
after run2 showed ss8 > ss4 — not pre-registered, labelled
x, exactness included from run3. Model limit: C `cur`
median 3.76-3.86 us/layer vs profile2-implied ~12 us/layer
decode / ~10 us/layer prefill in Rattle (scalar indexing,
bounds checks, guard, colder caches after matvec streams,
timer overhead) — component ratios and absolute savings
are C-model claims; in-engine size needs the integration
gate below, and Rattle must actually emit interleaved
chains (explicit ss0..ss7 scalars in source).

Paired-vs-cur median [VM t1, CPU-time], run2/run3/run4:
curAA 1.012/1.001/0.997; ss2 1.465/1.417/1.456;
ss4 1.832/1.803/1.816; ss8 2.014/1.916/2.040;
chunkouter 1.113/1.028/1.101; v2 (ss4+chunk)
1.716/1.685/1.674; hoist 1.003/1.015/1.015;
ss16x -/1.833/1.977; v2ss8x -/1.816/1.921.
Median us/layer: cur 3.86/3.76/3.86, ss8 1.94/1.94/1.88.

| # | predicted | measured [VM t1, CPU-time] | verdict |
|---|---|---|---|
| H1 | all variants bit-identical q/kcache/vcache, 14 cases | 84/84 (run2) and 112/112 incl. exploratory arms (run3/4): zero/spike/subnormal/huge-finite/ss-underflow/+-0/zero+negative weights/cos-sin outside [-1,1]/denormal v/cancellation pairs | held |
| H2 | ss4 1.10-1.45x, saving 0.8-3.5 us/layer, cur 5-13 us, ss8 <= ss4 | ss4 1.80-1.83x (above range), ss8 1.92-2.04x best, saving ~1.8-2.0 us/layer, cur 3.76-3.86 us | FAILED high — the serial ss chain is ~half the C component, not a third; apply does not bound until ss8; ss16x adds nothing over ss8 (1.83/1.98) |
| H3 | chunkouter 0.95-1.15x | 1.03-1.11x | held (low end: invariant-load removal mostly offset by strided access) |
| H4 | v2 1.15-1.60x, within 3% of best single | v2 1.67-1.72x but ~8% BELOW ss4 alone (1.80-1.83); v2ss8x 1.82/1.92 below ss8 alone | FAILED — chunkouter subtracts once ss is interleaved; the two costs are not disjoint, strided head/KV access is exposed when the chain stops hiding it |
| H5 | hoist 0.98-1.20x | 1.00-1.02x, inside A/A band | held at null end — register-hoisting norm+rope buys nothing measurable (compiler/L1 already cover reloads, consistent with s475) |
| H6 | <=0.34% decode / <=0.54% prefill at 1.5x; bundle iff exact + >=1.15x both runs | ss8 exact + 1.92-2.04x all runs; C-model saving 1.8-2.0 us/layer x28 = 51-56 us/step = ~0.16% decode (32.7 ms) / ~0.35% prefill (15.2 ms/tok) | held — bundle gate passed by ss8 alone, standalone promotion gate not approached |
| H7 | A/A median 0.97-1.03, range >+-10% | median 0.997-1.012, per-round range up to [0.85, 1.25] | held |

Verdict: **bundle candidate = ss8 interleave only.**
Exact (H1), ~2x the C-model component in every run, and
the smallest possible diff: restructure only the ss loops
(Q in groups of 8 heads, K as one group of 8; explicit
per-head ss scalars, same accumulation order per head,
guard after each head's ss completes as today — note
chunkouter/v2 would also move all guards before any
store, unobservable since `guard_finite` fails the
process, but ss8 does not even change that). Apply,
norm/rope reloads, and KV append stay byte-for-byte the
shipped form; chunkouter and hoist are priced null-to-
negative on top and dropped. Modelled gain ~0.16% decode
/ ~0.35% prefill from the C absolute saving; in-engine
could be larger if Rattle's scalar ss loop carries
per-element overhead the interleave also hides, or
smaller if LLVM already overlaps chains (it cannot across
the sequential head loops as written, but verify in the
integration bench). Integration gate when next touched:
gen_sha `6f9867799d6f` (f32) + `4a9dee8c4031` (f16)
pp128/gen128 and Paris unchanged, paired [VM t1] vs
shipped; do not spend a promotion cycle on this alone —
bundle with the next qk_norm_rope_kv/engine touch.
