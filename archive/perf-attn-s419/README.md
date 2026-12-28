# perf-attn-s419 — multi-query prefill attention KV-slab reuse (s419, Rank 16)

## Problem / current path (engine-v19-kvauto `attn_prefill_pair`, line 3324)

Prefill attention loop order is `t` (query token in chunk, up to 128) outer,
`kv` head middle, `s` (position) inner. The 2 GQA query heads of a kv head
share each K/V row load (pair-share, shipped), but **every query token
re-streams the whole K and V slab** for every kv head: logical K+V traffic
per chunk-layer = n * nkv * ctx * d * 4B * 2 (n=128, ctx~576: ~75 MiB),
served mostly from L3 (per-kv slab 576 KiB fits L2 1 MiB, but all 8 kv slabs
= 4.5 MiB are touched between consecutive t, so t+1 misses L2). No prior
fastkv/slab work in repo (grep fastkv|slab|multi-query: no hits);
perf-attention/perf-attention-next cover decode pair-share only.

## Design: slabBQ — BQ query tokens share each K/V row load

Loop order per kv head, per block of BQ consecutive query tokens
(2*BQ query heads): phase 1 `s` outer, load K row once, dot against all
2*BQ heads (q chunks reloaded from L1-resident q_c); phase 2 per-head
softmax; phase 3 `s` outer, load V row once, accumulate into all 2*BQ
heads' accumulators. Causal tails: shared main loop runs s <= pos_min of
the block; the <= BQ-1 extra positions per query are done per-query after
(same arithmetic), so no masking and no -0/exp(-inf) edge cases.

Numerics: per-head arithmetic is operation-for-operation the current
kernel's (4-acc dot chunk pattern a0:chunks0,1 a1:2,3 a2:4,5 a3:6,7,
reduce_sum tree, *scale; scalar exp/denom/probs-divide in ascending s;
8-acc weighted-V in ascending s). Only load sharing / loop order change,
so outputs must be **bit-identical** to cur. Variants: slab2 (BQ=2,
4 heads), slab4 (BQ=4, 8 heads), slab8 (BQ=8, 16 heads; acc/q spill
expected to hurt). Microbench harness (gen.py -> attn_s419.rt), not an
engine copy; no shipped dirs touched, no promotion.

Unit: one prefill chunk-layer, Qwen3-0.6B shape nq16 nkv8 d128, n=128,
chunk_start 512 (pos 512..639, avg ctx 576) and 1920 (pos 1920..2047).
NL=4 distinct layer KV/q buffers rotated per rep (K+V 5 MiB/layer at
cap640, 16 MiB at cap2048; 20/64 MiB total > 16 MiB L3) so KV is not
L3-hot across reps — closer to the real engine, where 28 layers + weight
streaming sit between chunk reuses. Inputs q,k ~ U[-1.5,1.5], v ~ U[-0.5,0.5]
(splitmix, as perf-attention-next). Paired interleaved rounds, order
rotated, round 0 warmup discarded, taskset -c 3 [VM t1], load recorded.

Gate (row): bit-identical (or documented f32 order — aiming bit-identical)
AND paired attn >= 1.3x at ctx>=512 [VM t1]. Claim only if paired median
>= 1.3 at both chunk_starts; one passing = partial/park with evidence.

## Hypotheses

Committed before any bench/probe run of this harness.

- H1 (correctness): slab2/slab4/slab8 outputs bit-identical to cur
  (bad_bits=0 over all 128*16*128 outputs) at both chunk_starts [VM t1].
  Why: per-head op order unchanged; only loads shared, causal tail exact.
  Pass/fail: any bad bit fails that variant regardless of speed.
- H2 (speed ctx~576): paired median vs cur [VM t1] slab2 1.15–1.45x,
  slab4 1.20–1.60x, slab8 0.90–1.30x (spill-bound). Why: cur logical
  traffic ~75 MiB/chunk-layer from L3 vs 604 MFLOP; arithmetic intensity
  ~1 flop/B logical, so L3 bandwidth is a first-order term and cutting it
  2–4x should show, partly offset by q-reload/acc-spill L1 traffic
  (2*BQ heads x 8 acc vecs; AVX-512 has 32 zmm, slab4 phase-3 alone wants
  64 acc vecs). Gate line 1.3x sits inside slab4's range, not guaranteed.
- H3 (speed ctx~1984): paired median slab4 1.30–1.80x [VM t1], larger
  than at ctx576. Why: per-kv slab 2 MiB > L2, layer KV 16 MiB ~ L3 size,
  cur re-streaming spills toward DRAM; slab reuse cuts that traffic 4x.
- H4 (noise): cur-vs-cur paired median within 0.95–1.05 [VM t1] across
  rounds (shared VM steal recorded via loadavg per run). If H4 fails,
  ratios are inconclusive and rounds must increase before any claim.
- H5 (best BQ): slab4 >= slab2 > slab8 at both ctx [VM t1]. Why: BQ=2
  leaves L3 traffic halved only; BQ=8 acc spill (128 vec accs) + scores/
  probs footprint (16 heads x cap) outweighs 8x load sharing.

## Interim run1 (run1.txt, load_before 2.92/1.68/1.13, load_after 6.33/5.50/2.93)

Bit-identical: bad_bits=0/1048576 all variants both chunk_starts.
Paired medians [VM t1] ctx576: slab2 0.81, slab4 0.72, slab8 0.99,
cur_aa 0.85 (range 0.63-1.88); ctx1984: slab2 0.90, slab4 0.85,
slab8 0.94, cur_aa 0.99. Noise (H4) too large for a claim either way,
but slab mins are consistently worse than cur mins, and slab8 (8x load
sharing) only reaches parity: load sharing is not the binding term —
per-s q-chunk reloads (phase 1) and 2*BQ*8 accumulator spill (phase 3)
add L1 load/store traffic that eats the saved K/V loads. Cur is already
load-port balanced: per (t,kv,s) 16 vec loads vs 32 mul + 32 add.

## Hypotheses (v2, committed before v2 bench; informed by run1)

- H6: slab2r (q chunk vars hoisted out of s loop for 4 heads; phase 3
  split by d-half, 4 acc vecs/head/pass, two s passes) paired median
  0.95-1.25x vs cur at ctx576 and 1.00-1.30x at ctx1984 [VM t1].
  Why: removes q slice reloads + halves acc spill; remaining spill
  (32 q vars + 16 dot accs phase 1) caps the gain; gate 1.3 unlikely.
- H7: slab4r (same, 8 heads) paired median 0.90-1.20x ctx576 [VM t1],
  <= slab2r. Why: 64 q vars spill to stack; sharing gain < spill cost.
- H8: bit-identical again (bad_bits=0) for slab2r/slab4r [VM t1]:
  d-half split does not change per-element s-order accumulation.
- H9: cur_aa paired median within 0.90-1.10 this run [VM t1] with
  rounds=9/reps halved; if not, all v2 ratios inconclusive, park on
  run1+v2 min-ratio evidence only.

## Results run2 (run2.txt, load_before 4.64/5.16/2.92, load_after 3.07/4.50/2.89)

Paired median vs cur [VM t1], 8 paired rounds, order rotated:
ctx576: slab2 0.702, slab2r 0.641, slab4r 0.643, cur_aa 1.004
(range 0.972-1.060). ctx1984: slab2 0.807, slab2r 0.726, slab4r 0.732,
cur_aa 1.026 (0.987-1.074). Min-ms ratios agree (ctx576 cur 48.8 vs
slab2 72.5; ctx1984 cur 197.6 vs slab2 236.6). Bit-identical everywhere:
bad_bits=0/1048576, all variants, both chunk_starts, both runs.

## Hypotheses checked

| # | predicted [VM t1] | measured | verdict | what it changes |
|---|---|---|---|---|
| H1 | bad_bits=0 all slab | 0/1048576 x3 variants x2 ctx (run1) | held | exactness is free; speed is the whole question |
| H2 | ctx576 slab2 1.15-1.45, slab4 1.20-1.60, slab8 0.90-1.30 | run1 (noisy): 0.81/0.72/0.99; run2 slab2 0.702 | failed | K/V re-streaming from L3 is NOT binding at ctx576; cur pair-share already load-port balanced (16 vec loads vs 32 mul+32 add per (t,kv,s)). Slab adds q-reload/acc-spill/addressing L1 traffic > saved K/V loads |
| H3 | ctx1984 slab4 1.30-1.80, > ctx576 gain | slab2 0.807, slab4r 0.732 (run2); slab4 0.85 (run1) | failed | even with per-kv slab 2 MiB > L2 and layer KV ~L3, sharing loses; DRAM/L3 traffic still not the binding term vs instruction/load-port cost |
| H4 | cur_aa median 0.95-1.05 | run1 0.849/0.993 (wide), run2 1.004/1.026 | failed run1, held run2 | run1 ratios inconclusive alone; run2 (8 rounds) is the claim-grade run |
| H5 | slab4 >= slab2 > slab8 | slab8 best-of-slabs run1 (~0.99), slab2 > slab4r run2 | failed | more sharing monotonically does not help; spill/addressing scale with heads |
| H6 | slab2r 0.95-1.25 ctx576, 1.00-1.30 ctx1984 | 0.641 / 0.726 | failed | hoisting q vars spills worse than L1 q reload; d-half phase 3 adds a second s pass + probs reloads. Compiler LICM/stack allocation is the wall, not slice bounds checks (2 panic refs/fn) |
| H7 | slab4r 0.90-1.20, <= slab2r | 0.643 ctx576, ~equal slab2r | failed (range), held (ordering) | BQ beyond 2 buys nothing in this form |
| H8 | slab2r/slab4r bad_bits=0 | 0/1048576 both ctx | held | d-half split preserves per-element s-order |
| H9 | cur_aa 0.90-1.10 run2 | 1.004 / 1.026 | held | run2 ratios are conclusive |

## Verdict: PARKED, gate not met

Gate was paired attn >= 1.3x at ctx>=512 [VM t1] with bit-identical or
documented f32 order. Bit-identical: yes, all variants. Speed: best slab
form is 0.81-0.99x (run1 slab8, noisy) / 0.70-0.81x (run2, clean A/A).
Exact KV-slab reuse across query tokens, in the current kernel's
arithmetic form, cannot win on this VM: the shipped pair-share kernel is
instruction/load-port bound, not KV-traffic bound, at ctx 576 and 1984.

What could plausibly clear 1.3 (new row, not this one): a documented-order
broadcast-GEMM form — K transposed [d][ctx] once per chunk/layer (or
written transposed at projection), scores vectorized over 16 positions
with scalar q broadcasts + FMA, PV by d-chunk with scalar p broadcasts +
FMA. That cuts loads per FMA ~4x instead of sharing loads at equal
instruction count, at the cost of f32 order change + transpose/layout
work. Confound noted: generated slab code recomputes h*cap addressing per
(s,head); pointer-increment addressing might recover some percent, but
the gap to 1.3x (best clean 0.81x) is far larger than that effect.
