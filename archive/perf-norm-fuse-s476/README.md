# perf-norm-fuse-s476 — decode norm fuse residual probe, exact (s476, 2026-12-28)

Foreign-C micro spike + audit only; shipped `engine-v19-kvauto`
and candidate `engine-v19-kvauto-decode2` untouched, nothing
integrated, no promotion (Jon's call). Disjoint dir on
`quill/s476`. No downloads, no VNNI, no Qwen 3.5/3.8/4.

## Audit: current decode residual -> norm chain

Qwen3-0.6B shape: h=1024, 28 layers. Per decode token the
shipped engine (`engine-v19-kvauto/engine.rt`, decode loop
~:7833-7946; `rmsnorm_quant_fused` :2875, `quantize_block`
:1182) runs, per layer:

1. `rmsnorm_quant_fused(x, attn_norm, hn, h, eps, acts)` —
   scalar sequential `ss += x[i]*x[i]` pass over x, then per
   256-block scalar `y[i]=x[i]*w[i]*inv` into hn, then SIMD
   `quantize_block` per block (scalar finite-guard pass,
   AVX amax, first-amax scan, mul+magic qs with per-lane
   cast, bsums).
2. QKV matvecs, attention, wo matvec -> proj.
3. Scalar residual pass `x[i] += proj[i]` (h=1024).
4. `rmsnorm_quant_fused(x, ffn_norm, ...)` as (1).
5. gate/up, silu, down matvec -> proj; scalar residual
   `x[i] += proj[i]` again.

Plus one final `rmsnorm_quant_fused(x, output_norm, ...)`
after the last layer. Totals/token: 57 norm_quant calls,
56 residual passes. Every residual is immediately followed
by a norm_quant: wo-residual -> same-layer ffn_norm (28),
down-residual -> next layer attn_norm (27) or output_norm
(1). Only layer-0 attn_norm has no preceding residual
(x = embedding row). So all 56 residual passes are in
principle fusable into the following norm, at the price of
restructuring the layer loop for the down-residual case
(hoist attn_norm out of the loop head / carry it across
iterations); the wo-residual case is a local change.

Candidate exact fusion ("fuse"): one pass
`xn = x[i]+proj[i]; x[i]=xn; ss += xn*xn;` in the same
scalar index order, then inv and the y/quantize phase
unchanged. Bit-exact by construction: same f32 add for the
residual, same ss accumulation order and operands, same
`y=x*w*inv` expression (no FMA anywhere), same quantize
input. Guard parity: `guard_finite(ss)` sees the identical
ss and x is fully updated before it fires, as today.
What it saves: one read pass over x (4 KiB, L1-hot) per
residual — the residual pass and the ss pass collapse.
What it cannot save: the scalar ss dependency chain itself
(1024 sequential f32 adds; reassociating it SIMD-style
would change ss bits and is out of scope for an exact
probe), the y pass, or quantize_block's guard/amax/qs
passes over hn.

Second candidate ("fuse+recompute"): fuse as above, but
don't materialize hn; quantize recomputes `y=x*w*inv` in
its guard/amax/scan/qs passes (identical expression, same
rounding, no FMA). Exact for acts; hn is only consumed by
the non-repack fallback in `matvec_q_rep` (rep_kind 1/2
read acts only), so this form needs the fallback to keep
the materializing path. Saves hn store + up to 4 hn read
passes per block, pays 2 mul/elem in each quantize pass.

Ceiling variant ("noresid", NOT exact): norm_quant alone,
no residual pass at all — bounds what any residual fusion
could ever recover.

Profile context (profile2, decode): norm_quant total
0.56% of step (0.186 ms/step over 57 calls ~= 3.3 us/call,
quantize subset included), resid+embed+other 0.14%
(0.047 ms/step). The whole chain is <0.75% of decode
before any fusion.

This probe prices cur / curAA / fuse / fuse+recompute /
noresid in a foreign-C AVX2 model mirroring the engine ops
(scalar ss chain, scalar y expression, quantize_block
structure), `-ffp-contract=off` (engine is no-FMA),
rotating 56 (x, proj, w) sets so w streams like the 57
distinct norm weights/token and x/proj stay cache-hot;
x drifts by repeated proj adds across reuses (finite,
labelled; exactness checked separately on fresh inputs).
Absolute us/norm delta x56 is the translation input, not
the component ratio. Rattle codegen for the scalar loops
may differ from gcc's; that is a stated model limit.

## Hypotheses (written before runs, rule 12)

- H1 (exactness): fuse and fuse+recompute are bit-identical
  to cur [VM t1] on x (post-residual), hn (fuse), and acts
  (d/qs/bsums per block) across random inputs and
  adversarial cases: all-zero x+proj (amax==0 path),
  proj==-x exact cancellation, +-0 mixes, amax tie with
  opposite signs (first-wins signed max), subnormal y,
  huge/tiny scales (finite ss), single spike. Why: same
  ops, same order, no FMA, recompute repeats the identical
  expression.
- H2 (fuse price): fuse vs cur paired per-round median
  [VM t1, CPU-time] is 1.03-1.20x faster on the component,
  saving 0.1-0.6 us/norm. Why: one 4 KiB L1-hot read pass
  plus loop overhead removed; the scalar ss chain
  (1024 dependent adds, ~1-1.5 us at 3-4 cyc/add latency)
  and quantize passes are common to both and dominate.
- H3 (decode translation): H2 saving x56 / decode step
  (32.7 ms at bench-fair6 30.55 tok/s [VM t1]) is
  0.02-0.10% — far below a 1.01 decode gate (needs
  ~327 us/step). Even deleting resid+norm_quant entirely
  (profile2 0.70%) cannot reach 1.01. Predicted verdict:
  priced-null; fuse is an exact bundle-only change if the
  decode loop is restructured for other reasons (and the
  down-residual half needs loop restructuring, so it is
  not even a free local edit).
- H4 (noise floor): curAA/cur paired median [VM t1,
  CPU-time] within 0.98-1.02; per-round range may exceed
  +-5% under wave17 sibling load. Component ratios inside
  the A/A range are inconclusive, not wins.
- H5 (recompute): fuse+recompute is 0.90-1.10x fuse
  [VM t1] — recomputing y in quantize's guard/amax/scan/qs
  passes (2 mul/elem/pass, scalar guard) eats the hn
  store/load saving. Even at the favourable end, H3's
  arithmetic still kills any integration claim.
- H6 (ceiling): cur/noresid <= 1.25 [VM t1], i.e. the
  residual pass is <=20% of the cur component, bounding
  every exact residual-fusion variant.

Gate: integration/bundling claim only if H1 exact AND
modelled decode gain >=1.01. H3 predicts the gate fails on
arithmetic; then the row closes as priced-null with fuse
recorded as bundle-only. Exactness failure of fuse at any
case kills the candidate regardless of speed.

## Hypotheses checked (2026-12-28, `run.txt`, 2 runs)

Method: gcc -O3 -mavx2 -ffp-contract=off, 25 rounds x 2000
iters, variant order rotated per round, 56 rotating
(x, proj, w) sets, `taskset -c 3`, CLOCK_THREAD_CPUTIME_ID
[VM t1] at loadavg ~7.6-8.0 (wave17 siblings). Hypotheses
above were not edited. Model sanity: cur median
2.92/2.88 us/norm vs profile2-implied ~3.3 us/norm_quant
call (residual included here, profile2 resid bucket
separate) — same ballpark; Rattle scalar-loop codegen may
still differ from gcc's.

| # | predicted | measured [VM t1, CPU-time] | verdict |
|---|---|---|---|
| H1 | fuse + fuse+recompute bit-identical x/hn/acts, all cases | 16/16 PASS both runs (8 random scales 1e-6..300, all-zero amax=0, proj==-x, +-0 mix, amax ties both signs, subnormal y, huge finite ss, last-elem spike w<0) | held |
| H2 | fuse 1.03-1.20x cur, saving 0.1-0.6 us/norm | paired median 1.050/1.045, saving 0.138/0.123 us/norm; fuse median 2.76/2.75 vs cur 2.92/2.88 us | held (low end: residual pass mostly hides under the ss chain) |
| H3 | saving x56 = 0.02-0.10% decode, << 1.01 gate | 7.7/6.9 us/step = 0.024/0.021% of 32.7 ms; gate needs ~327 us/step, ~45x more than exists | held |
| H4 | A/A median 0.98-1.02, range may exceed +-5% | median 0.998/1.003, range [0.70, 1.86] / [0.84, 1.38] | held on median; per-round range very wide under sibling load, medians only |
| H5 | fuse+recompute 0.90-1.10x fuse | 3.32/3.39 vs fuse 2.76/2.75 us = ~0.83x fuse speed, 0.57/0.61 us/norm SLOWER than fuse (and slower than cur) | FAILED — recompute is worse than predicted: scalar guard + amax/scan/qs recompute (2 mul/elem/pass) costs far more than the hn store/loads it saves; candidate dropped, not bundle-only |
| H6 | cur/noresid <= 1.25 (residual <=20% of component) | paired median 1.053/1.038; fuse ~= noresid (2.76/2.75 vs 2.75/2.82 us) | held — fuse recovers essentially the whole residual pass, and that whole pass is only ~5% of the component |

Verdict: priced-null, as H3 predicted. Fuse is exact
(H1) and recovers ~all of the residual pass (H6), but the
pass is worth 0.02% of decode — ~45x short of a 1.01 gate,
and half of it (down-residual -> next attn_norm) needs
layer-loop restructuring. Record fuse as bundle-only if
the decode loop is ever restructured for other reasons;
do not spend a promotion/bench cycle on it. The remaining
norm cost is the exactness-pinned scalar ss chain plus
quantize_block passes, neither touched by this fusion.
Fuse+recompute is dead (H5 failed): materializing hn is
cheaper than recomputing y inside quantize.
