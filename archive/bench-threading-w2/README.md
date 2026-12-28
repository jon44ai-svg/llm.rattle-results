# bench-threading-w2 — s590 t2 decode / s591 t2 prefill / s595 pool wake / s596 range-split logits t2

Wave2 worker D, 2026-12-28. Reuses archived candidate
`archive/engine-v19-kvauto-threaded` (s447, exact, NOT shipped;
shipped `engine-v19-kvauto-decode2` untouched, no promotion).
Prior confirms s489 (decode) / s490 (prefill) were INCONCLUSIVE:
wave contention saturated the VM ~1.5-CPU shared quota (4 vCPU
visible). This rerun is one serial experiment serving all four
rows, paired per-round ratios only; absolutes quota-affected.
[VM t2] is quota-affected, not unquota'd scaling truth.

Arms, pp128/gen128, Qwen3-0.6B Q4_K_M, `--prefill orig-drop
--chunk 64 --load-threads 1`, nested pins t1=`taskset -c 3`,
t2=`-c 2-3`, 5 rounds, arm order rotated per round:
- A: `--threads 1` (serial control)
- B: `--threads 2` defaults (spin1000, min-bytes 1500000)
- C: `--threads 2 --min-bytes 10000000` — only kind-9 fused
  argmax (range-split logits, work_bytes=repq6_bytes >>10MB)
  stays parallel; gate/up/down (1.87MB) go serial. Isolates
  s596: C/A decode delta = range-split logits + 1 wake/step.

Load gate: runner waits <=240s for zero sibling engine/llama
procs AND load1<=2.0; between rounds pauses <=120s if a sibling
appears. If gate fails, runs anyway and quiet claims are
inconclusive (paired ratios still reported, labelled).

## Hypotheses

Written before any run/build in this dir (Jon rule 12).
- H1 identity [VM t1/t2] (all rows): gen_sha `6f9867799d6f`
  exact every arm/round, 128 gen ids, rc=0. Why: s446/s447/
  s489/s490 H1 held; every kind is a pure row/range partition,
  per-row accumulation unchanged, argmax reduce smallest-index.
- H2 s590 decode [VM paired t2/t1]: B/A paired median
  1.05-1.40, >=4/5 rounds >1.0 = direction confirmed under
  quota; median >=1.15 = quiet-grade confirm (s446 1.2902,
  s447 bench 0.988 contended / sweep 1.244). Why: gate/up/down
  + logits parallelize, wk/wv/wq/wo serial at min1.5M, quota
  caps below 2x. Median <=1.0 or mixed = inconclusive under
  quota, NOT a refutation; unquota'd rerun owed.
- H3 s591 prefill [VM paired t2/t1]: B/A paired median
  1.10-1.40, >=4/5 rounds >1.05. Why: s446 1.2965, s447
  1.243/1.354, every prefill matmat clears min_bytes
  (work=weight x t_count); serial transpose/attn caps it.
  Median <1.10 = s446/s447 windows were lucky or quota ate it.
- H4 s595 pool wake [VM t2]: B decode dispatch_us_per_call
  median 1-25, wait median 20-200; B prefill dispatch median
  1-25. Why: s447 decode dispatch median ~12.6 (3.1-22),
  wait 137-159 contended; spin1000 expires between decode
  dispatches so most pay parked-check+unpark; s138 empty
  spin-gen 0.144us does not survive quota. Dispatch median
  >25 or wait >200 = quota starvation dominates, wake cost
  itself inconclusive. C decode par_calls/step == 1 (argmax
  only) checks the s596 isolation mechanically.
- H5 s596 logits [VM paired]: C/A decode paired median
  1.00-1.20, >=3/5 rounds >=1.0. Why: logits argmax is the
  largest single decode matvec (~22% of step, s138 profile);
  halving it at quota-capped ~1.3x section scaling gives
  ~+5-8% step, minus 1 wake/step. C/A > B/A would indict
  B's extra 84 dispatches/step; C/A <1.0 = wake/quota eats
  the split. Also C pp ~= A pp (prefill all serial at
  min10M except none): C/A pp median 0.90-1.10 sanity.
- H6 absolutes [VM t1/t2]: quotable only if median
  load_before_1m <=2.0 and no sibling pauses; then A tg
  25-35, B tg 30-45, A pp 50-75, B pp 65-95 tok/s
  (s446 quiet 31.84/39.49 tg, 65.12/84.65 pp). Else
  absolutes labelled quota-affected, paired only.

## Hypotheses checked

2026-12-28 ~17:44-17:54 IST. Load gate FAILED (240s wait,
load1 5.16, median load_before_1m 5.19, wave siblings benching;
siblings() missed non-`engine_v19` names). Absolutes roughly
half quiet. Evidence: `summary.txt`, `results.json`, `run_*.txt`,
`build.log` (1 known simplify note; binary sha256 `0c68e93b...`,
rebuilt from committed archived `engine.rt`, transform skipped
because it expects the pre-archive sibling path).
- H1 HELD: gen_sha `6f9867799d6f` exact, 128 ids, rc=0,
  all 15 runs [VM t1/t2]. Range-split logits exact.
- H2 s590 INCONCLUSIVE (quota voids): B/A decode paired
  median 2.9722, rounds 2.74-4.07 — physically impossible for
  t2 (ceiling <2x), proving the A arm pinned to cpu3 was
  starved by pinned siblings while B escaped onto cpu2.
  Not a scaling claim, not a refutation. Quiet/unquota'd
  rerun owed; absolutes A tg median 5.69 / B 16.99 tok/s
  [VM t1/t2 quota-affected] vs s446 quiet 31.84/39.49.
- H3 s591 INCONCLUSIVE (same void): B/A pp paired median
  3.4805 (one round 1.2038), A pp median 11.39 / B 38.83
  [VM quota-affected] vs s446 quiet 65.12/84.65.
- H4 s595 FAILED as predicted-range / quota-dominated:
  B decode dispatch median 239.54 us/call (173-244), wait
  95.94; B prefill dispatch 1699.62, wait 712.18 [VM t2].
  >>25us dispatch = quota starvation, wake cost itself
  inconclusive. Mechanical check HELD: C decode
  par_calls=128 = exactly 1/step (argmax only); B=10796
  (85/step). C dispatch 1266.09 us/call (worker parked
  between steps) but only 128 calls vs B's 10796.
- H5 s596 PARTIAL: C/A decode 3.3550 is void with H2, and
  C/A pp 3.5628 refutes my sanity line — prefill stayed
  parallel at min10M (par_calls=392, work=weight x chunk64
  >>10MB), my error. Valid same-pins paired: C/B decode
  median 1.1846, rounds [1.109,1.190,1.185,1.187,0.768]
  [VM t2 paired, quota-affected]: logits-only range split
  beat the full pool under quota — B's extra ~84
  dispatches/step cost more than they earn when quota
  starves the worker. Direction only; magnitude not
  quotable for unquota'd hardware.
- H6 FAILED: gate_pass=false, absolutes not quotable.

Verdict per row: s590/s591 quiet confirm INCONCLUSIVE again
(third session: s489/s490/this; needs unquota'd 3450U or a
genuinely quiet VM window — do not rerun during a wave).
s595 wake latency quota-dominated, dispatch counts exact.
s596 range-split logits exact + same-pins C/B direction
favouring logits-only under quota. No promotion, shipped
engine untouched, proofs intact (no proof files touched).
