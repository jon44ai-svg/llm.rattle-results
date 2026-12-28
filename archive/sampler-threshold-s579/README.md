# s579 sampler topk threshold integrate — cap-cliff probe

Disjoint row: only this directory is touched. No engine, crate,
spec, CI, or kanban file is edited; nothing is promoted (Jon's
call), no downloads, no VNNI.

State found: threshold-select is already integrated in shipped
`engine-v19-kvauto` (s182, retained through v19 stack):
`select_topk_masked` (engine.rt:6787), call site
`use_topk = temp > 0 && top_k > 0 && top_k <= 256`
(engine.rt:6857). So "integrate" cannot mean adding it; the
remaining integration gap is the cap cliff: `top_k > 256`
silently falls back to collect-all + full sort of ~151.6k
candidates per token (s526: k0 full-softmax paired decode
~0.60 vs greedy [VM t1]; bench-sampler: k300 control ~0.98 vs
v17 full-sort, k256 threshold 1.72x vs v17). perf-topk (s154)
flagged k>=128 dispatch as unmeasured. Nobody has priced
raising the cap, nor gated threshold-vs-fallback seeded
identity at k in (256, 1024] on the real model.

Probe: candidate = shipped engine.rt with exactly one anchor
change, `top_k <= 256` -> `top_k <= 1024` (transform.py
asserts single occurrence; generated file in this dir only).
Fresh unproved builds of shipped + candidate, pp128
(`engine-v17/ids_pp128.txt`) gen64 seed42 temp0.7,
`taskset -c 3 --kv f32 --load-threads 1` [VM t1], 3 rounds,
config order rotates, loadavg per run. Configs per round:
greedy, k256, k300, k512, k1024, k2048 x {shipped, cand}.

## Hypotheses
Written and committed before any build/run (CLAUDE rule 12):
- H1 exact [VM t1]: gen_sha shipped == candidate for every
  config incl. k300/k512/k1024 (threshold-select truncated to
  k == full-sort truncated to k, same descending order, same
  f32 CDF/RNG stream) and k2048 (both fallback); single-valued
  across rounds. Why: s518 proved path equivalence in replica
  for k<=256; kernel is k-generic, cap is the only change.
- H2 cliff [VM t1 paired]: shipped k300 decode / shipped k256
  decode paired median 0.50-0.70. Why: k300 pays collect+sort
  ~151.6k/token like k0 (s526 paired ~0.60 vs greedy), k256
  is greedy-class (bench-sampler k256 ~ k20 speed).
- H3 cap-raise win [VM t1 paired]: candidate/shipped decode
  paired median >=1.40 at k300 and k512, >=1.25 at k1024;
  candidate k1024 / candidate k256 paired median >=0.90.
  Why: threshold scan is one compare/logit common case;
  insertions into k=1024 buffer are rare for realistic
  (id-random) logits, shifts bounded; denom/CDF walk over
  m<=1024 exp() is the only k-linear term left.
- H4 controls [VM t1 paired]: candidate/shipped paired decode
  median 0.93-1.07 for greedy and k256 (identical code path,
  only cap constant differs) and for k2048 (both fallback).
  Why: A/A-class; wider band than idle for sibling contention
  (loadavg recorded; absolutes not quotable if contended).
- H5 integration verdict shape: if H1+H3 hold, raising cap
  256->1024 is a one-line, seeded-identical integration with
  no greedy/k<=256 regression surface; if H3 fails at k1024
  only, cap 512 is the fence; promotion still Jon's call.

## Hypotheses checked
Attempt 1 (engine paired bench.py, raw `bench.txt`): ABORTED
after 1 run — loadavg 12.2->15.4 on 4 vCPU (sibling waves),
shipped greedy pp128/gen64 wall 137.8s, dec 2.12 tok/s
[VM t1 contended]; 36 runs infeasible and paired ratios at
that starvation would price scheduler, not sampler. Replaced
by (a) engine exact gate pp32/gen8 seed42 (`exact.py`,
`exact.txt`, fresh builds shipped 870656 B / cand 870416 B,
1 simplify note each) and (b) in-process paired micro
(`micro.c`, `micro.txt`, gcc -O3 -march=native, taskset -c 3,
vocab 151936, 9 rounds order-rotated, loadavg ~15->8.7;
absolutes contended/not quotable, within-process medians and
exactness are the claim). Engine paired decode H2-H4 as
written: **inconclusive** (not run to completion); micro
sampler-cost ratios below are the substitute evidence, and
decode-level translation uses s526/bench-sampler priors.

| H | predicted | measured | verdict |
|---|---|---|---|
| H1 exact | shipped==cand all k | engine pp32/gen8: greedy `eed3bbd98650`, k256/k300/k512/k1024/k2048 all `841c47ba1be9` both engines, EXACT x6; micro threshold+heap vs full-sort bad=0, 3 dists x k{256,300,512,1024,2048} x 4 sets, id+float-bits | **held** (note: temp draws landed in top-256, so engine sha alone is weak discrimination; micro bad=0 is the strong gate) |
| H2 cliff | shipped k300/k256 dec 0.50-0.70 | engine paired not completed; micro normal full-sort 418.6ms vs threshold k256 0.251ms per call [VM t1 contended] — sampler term alone explains s526 k0 ~0.60 decode ratio | **inconclusive** engine-level, mechanism confirmed |
| H3 win | cand/shipped dec >=1.40 k300/k512, >=1.25 k1024; cand k1024/k256 >=0.90 | micro normal threshold: k300 0.292ms (1433x vs full-sort), k512 0.566ms (675x), k1024 28.582ms (13.6x), k2048 97.571ms (3.8x); heap k1024 0.799ms, k2048 1.372ms. Ties threshold k1024 0.820ms. Ascending adversarial threshold collapses (0.1-0.3x vs full-sort), heap ~full-sort | **partly failed**: k300/k512 win overwhelming; k1024 threshold insertion cost is NOT greedy-class on normal logits (28.6ms contended ~ decode-step scale) — cap-1024 threshold fence fails H3's >=0.90 shape; heap is the right k>512 kernel |
| H4 controls | cand/shipped 0.93-1.07 greedy/k256/k2048 | exact shas identical (H1); paired decode not completed | **inconclusive** speed, held exactness |
| H5 verdict | cap1024 one-line if H1+H3 | H1 held, H3 failed at k1024 | **revise**: integrate cap **512** threshold (one-line, seeded-identical, 0.566ms micro) OR heap dispatch for 512<k<=2048 (exact bad=0, <=1.372ms normal); do NOT raise threshold cap to 1024 blind. Promotion Jon's call |

Next row shape: engine candidate cap512 (anchor 256->512)
+ quiet paired k300/k512 vs shipped, or heap-select kernel
for k>512 with same exact gate; ascending-logit adversarial
case must stay fenced (real logits id-random, but a sorted-
by-id vocab/model would make threshold O(N*k) — heap/full-
sort fallback is the guard).
