# perf-attn-pair-s474 — decode attn pair fuse ctx sweep, exact (s474, 2026-12-28)

Foreign-C micro spike + audit only; shipped `engine-v19-kvauto`
and candidates untouched, nothing integrated, no promotion
(Jon's call). Disjoint dir on `quill/s474`. No downloads, no
VNNI, no Qwen 3.5/3.8/4.

## Audit: pair fuse already shipped, what this sweep adds

`attn_decode_pair` (v17 pair_fused) is in shipped
`engine-v19-kvauto/engine.rt:2920`, dispatched from
`attn_decode_simd` when `group==2` (Qwen3-0.6B: nq16 nkv8
d128, 28 layers), plus an f16 copy `attn_decode_pair_f16`
(`:3557`, s234) dispatched under `--kv f16`; `--kv auto`
selects f16 at `cap >= 4096` (`:7293`). Per KV head, query
heads 2kv/2kv+1 share each K/V load; per-head arithmetic is
the per-head loop's (4-acc 16-lane dot, scalar softmax exp,
8-acc weighted-V, no FMA); fused divide splats
`probs[s]/denom` in the V loop instead of a `probs/=denom`
pass. `scalar_dot` (`--attn w`) shares the K element with
exact-order dots per head.

Prior pricing (`perf-attention-next`, Rattle micro, hot KV,
all 28 layers): pair_fused vs per-head paired 1.193 ctx128 /
1.204 ctx512 / 1.169 ctx2048 [VM t1], bit-identical; engine
v17 paired decode 1.014 repack at ctx~191 [VM t1]. Gaps this
row closes: (a) small ctx (32) where exp/overhead share is
highest and pair register pressure (16 q vec + 16 o vec)
could in principle lose; (b) ctx4096 f32 and the f16 regime
ctx2048/4096/8192 that `--kv auto` actually runs at long
ctx — pair ratio and absolute attn ms/token there decide
whether pair-share still matters once KV bytes halve and
whether attn dominates decode; (c) pair-share vs fused-divide
split across ctx (prior pair-only numbers were noisy above
pair_fused); (d) exactness re-verified per dtype/ctx incl.
odd ctx and adversarial scores, CPU-time timing under
sibling contention (s471 lesson: wall clock unusable here).

## Micro design (attn.c)

One layer-equivalent per iteration (nq16 nkv8 d128,
scale 1/sqrt(128)), per-token = 28x layer time. KV layout
`[nkv][ctx][d]` as engine. Arms, all no-FMA
(`-ffp-contract=off`, explicit mul+add intrinsics; 16-lane
chunk = `__m512` (engine `Simd<f32,16>` width; a first
AVX2 2x`__m256` form, `run_avx2_array.txt`, spilled the
pair accumulators to stack and is kept only as form-
sensitivity evidence), same 4-acc dot association and 8-acc V
as engine; horizontal reduce tree is this micro's, identical
across arms — the exactness claim is pair == per-head
bit-for-bit, complementing v17's engine-level identity):

- `perhead`: shipped group!=2 fallback form per head
  (K/V loaded twice per KV head, `probs/=denom` pass).
- `pairshare`: pair-shared K/V loads, pre-divide pass kept.
- `pairfused`: shipped form (share + fused divide splat).
- `pairfusedAA`: A/A control, same fn as `pairfused`.

f16 arms mirror with `_mm512_cvtph_ps` loads (exact
conversion, as `kv16_load`). Cold-KV model: rotating layer
buffers totalling ~64 MiB KV per config, cycled per
iteration (engine streams ~372 MiB weights/token between
layers, so per-layer KV is not L2-hot; prior hot-KV ratios
were labelled conservative). Inputs q,k ~ U[-1.5,1.5],
v ~ U[-0.5,0.5] (score std ~0.75, as perf-attention-next).
Configs: f32 ctx 32/128/512/2048/4096; f16 ctx
2048/4096/8192. 15 rounds, arm order rotated, paired
per-round ratios, `CLOCK_THREAD_CPUTIME_ID`, `taskset -c 3`
[VM t1]. Exactness: memcmp of all 2048 attn outputs
perhead vs pairshare vs pairfused per config, plus
ctx 1/3/37 both dtypes, scalar_dot pair vs per-head, and
adversarial fills (scores ~+-50, identical paired heads,
large V) at ctx37.

## Hypotheses (written before runs, rule 12)

- H1 exactness [VM t1]: pairshare and pairfused outputs
  bit-identical to perhead (memcmp, 2048 f32) at every
  config above, ctx 1/3/37 both dtypes, scalar_dot form,
  and adversarial fills. Why: identical per-head op order;
  share only removes duplicate loads, fused divide performs
  the same f32 division per element.
- H2 pairfused/perhead paired median [VM t1]: ctx32
  0.98–1.12; ctx128 1.10–1.30; ctx512 1.10–1.30; ctx2048
  f32 1.08–1.28; ctx4096 f32 1.05–1.25. Why: KV traffic
  halves (pair reads ctx*8KiB/layer f32 vs perhead 2x) but
  scalar exp (16*ctx/layer) and dot/V flops are common;
  prior hot-KV 1.17–1.20 at 128–2048, cold-KV should not
  shrink the traffic term; ctx32 KV is 256 KiB/layer so
  cache-resident and exp share is maximal.
- H3 f16 [VM t1]: pairfused/perhead at ctx2048 f16
  1.05–1.25 (<= f32 ratio + 0.03: halved traffic saving,
  partly offset by halved f16->f32 converts); f16 pairfused
  absolute layer time at ctx2048 and ctx4096 is 1.10–1.40x
  faster than f32 pairfused at same ctx (KV bytes halve,
  exp/flops common dilute). ctx8192 f16 pairfused/perhead
  1.05–1.25.
- H4 attn cost/token (28x layer, pairfused) [VM t1]:
  ctx128 f32 1.2–2.2 ms (prior 1.558 hot); ctx2048 f32
  18–30 ms (prior 22.898 hot); ctx8192 f16 45–90 ms.
  Against ~31 ms non-attn decode step (bench-fair6
  30.55 tok/s at ctx~191 [VM t1]), attn passes half the
  step around ctx ~2–4k even with pair+f16 — long-ctx
  decode stays attn-bound, pair-share does not change
  that regime, only its slope.
- H5 fused-divide split [VM t1]: pairfused/pairshare
  paired median 0.99–1.03 at every ctx. Why: divide pass
  is 16*ctx scalar divisions vs ctx*128*8 KV elements;
  at ctx32 the pass is relatively largest but still small
  next to exp. Prior pair-only > pair_fused read as noise.
- H6 noise floor [VM t1]: pairfusedAA/pairfused paired
  median 0.99–1.01 per config on CPU-time; per-round range
  may exceed +-5% at loadavg ~5 (wave17 siblings). Ratios
  inside the A/A median band are inconclusive, not wins.

Gate: no integration claim (already shipped). Verdict
sought: keep pair dispatch at all ctx/dtypes unless some
config's pairfused/perhead paired median < 0.98 (then a
dispatch threshold is a candidate row), and record the
ctx where attn dominates decode under pair+f16 for the
long-ctx queue. Exactness failure at any config kills the
corresponding shipped-form claim and is reported as a bug
candidate, not tuned around.

## Hypotheses checked (2026-12-28, `run.txt`, 2 runs x 15 rounds)

Method note: first form was AVX2 2x`__m256` with array
accumulators (`run_avx2_array.txt`, loadavg ~8): pair
accumulators spilled to stack (`vmovaps %ymm,-0x150(%rbp)`
etc.), pairfused/perhead 0.95–1.14, small ctx <1. That form
does not mirror the engine's `Simd<f32,16>` width, so the
micro was changed to `__m512` (hypotheses untouched, commit
before rerun) and rerun at loadavg 5.7–6.7. CPU-time excludes
descheduling but not shared-L3/memory-bandwidth contention;
paired medians of 2 runs quoted, ranges in `run.txt`.

| # | predicted | measured [VM t1, CPU-time] | verdict |
|---|---|---|---|
| H1 | bit-identical all configs/odd/adv/scalar_dot | 46/46 EXACT PASS per run, both runs, EXACT_FAILS 0 | held |
| H2 | pairfused/perhead ctx32 0.98–1.12, 128/512 1.10–1.30, 2048f32 1.08–1.28, 4096f32 1.05–1.25 | 1.24–1.29 / 1.31–1.34 / 1.33–1.38 / 1.47–1.48 / 1.48–1.58 | failed upward at every ctx |
| H3 | f16 2048 pair 1.05–1.25; f16 pair abs 1.10–1.40x f32; 8192f16 pair 1.05–1.25 | 1.32–1.38; abs 1.32–1.43x ctx2048, 1.40–1.56x ctx4096; 8192 pair 1.32–1.41 | failed upward |
| H4 | attn ms/token pairfused ctx128f32 1.2–2.2, 2048f32 18–30, 8192f16 45–90 | 1.51–1.53; 21.4–23.2; 64.3–64.9 | held |
| H5 | pairfused/pairshare 0.99–1.03 all ctx | 0.996–1.030 in 15/16 config-runs; ctx4096f32 run2 1.068 | held (one noisy config-run) |
| H6 | AA median 0.99–1.01 | 0.955–1.037 across config-runs, most 0.996–1.010; ranges wide | partly failed: small-ctx/4096f32 AA medians outside band under sibling cache/BW contention; pair effect (1.24+) still >> AA deviation |

Why H2/H3 failed upward: the cold-KV model (64 MiB rotating
footprint) makes the duplicate K/V stream in perhead cost
real memory traffic, where perf-attention-next's hot KV
(ratios 1.17–1.20, labelled conservative) and my ranges
anchored on it understated the share saving. Pairfused
absolutes match the prior hot-KV absolutes (ctx128
1.51 vs 1.558 ms/token; ctx2048 21.4–23.2 vs 22.898
[VM t1]) — it is the perhead baseline that cold KV
penalizes, consistent with engine decode streaming weights
between layers. Caveat: C perhead codegen may differ from
Rattle's; the engine-level v17 paired decode gain was
1.014 at ctx~191 [VM t1], so do not translate 1.3x attn
at ctx128 into a decode claim beyond attn's ~5% share
there (1.5 ms of ~32.7 ms step).

## Verdict

Exact at every ctx/dtype/form tested; pairfused beats
perhead at every ctx 32–8192 in the engine-width form
(paired median 1.24–1.58 [VM t1]), no small-ctx crossover,
so **keep pair dispatch at all ctx/dtypes; no dispatch
threshold row**. Fused divide is worth ~1–2% of attn over
pairshare alone (H5), share is the main term. Long-ctx
regime: attn pairfused 16.2 ms/token ctx2048 f16,
33.6–34.8 ctx4096 f16, 64.3–64.9 ctx8192 f16 [VM t1]
vs ~31 ms non-attn step — attn passes half the decode
step around ctx ~3.5–4k under pair+f16 (auto threshold
4096 is well placed; f16 pair is 1.4–1.56x f32 pair at
4096), and at 8192 attn is ~2/3 of the step. Further
long-ctx decode gains must cut attn bytes/flops
themselves (KV quant below f16, sparse/window, online
softmax does not cut traffic), not fusion. AVX2-width
warning recorded: pair form spills and loses at small
ctx without AVX-512-width registers — relevant if a
non-AVX512 target (phone/PC Vega-era x86) ever gets this
kernel; there perhead or a register-blocked pair needs
re-pricing. No engine change, no promotion claim.
