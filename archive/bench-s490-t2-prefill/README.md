# bench-s490-t2-prefill — thread pool t2 prefill confirm, quiet (s490)

Replication/confirmation of s446's E prefill t2/t1 paired median
1.2965 [VM] (rounds 1.2554-1.3795, load1 0.63-1.11), narrowed to
the two arms that matter: `engine-v19-kvauto-threaded` (s447
candidate, NOT shipped; shipped `engine-v19-kvauto` is serial)
`--threads 1` vs `--threads 2`, Qwen3-0.6B Q4_K_M, pp128/gen128,
`--prefill orig-drop --chunk 64 --load-threads 1`, pool defaults.
Binary reused from s446: sha256 `7657c30b...` (893,496 B, built
from committed engine.rt `e5e508ee...`, unproved -O3) — no rebuild,
so this isolates run-to-run/load variance, not build variance.
7 rounds, order alternates t1,t2 / t2,t1 per round (ABBA),
nested pinning t1=`taskset -c 3`, t2=`-c 2-3`. Paired per-round
ratios are the claim; absolutes load/steal-affected. VM is
~1.5-CPU shared quota, 4 vCPU visible: t2 partially fits quota,
this is not an unquota'd scaling verdict. No promotion (Jon).

Quiet protocol: runner waits up to 480s for loadavg-1m <= 1.5
(poll 15s) before round 1; load recorded before every run.
If the wait times out it runs anyway and H5 marks the quiet
claim inconclusive (paired ratios still reported).

## Hypotheses

Written and committed before any s490 run (Jon rule 12):
- H1 identity [VM t1/t2]: gen_sha `6f9867799d6f` at both thread
  counts, 128 gen ids, rc=0 all 14 runs. Why: s446 H1 held at
  t1/t2/t4; same binary/config here.
- H2 prefill confirm [VM paired]: pp t2/t1 paired median
  1.15-1.40, every round > 1.05. Confirm criterion: median
  >= 1.15. Why: s446 median 1.2965, min round 1.2554 in a quiet
  window; orig-drop matmats parallelize, quota caps below 2x.
  Median < 1.15 would mean s446 was a lucky window.
- H3 decode secondary [VM paired]: decode t2/t1 paired median
  1.10-1.45. Why: s446 1.2902 (rounds 1.1805-1.4428); recorded
  because same runs produce it, not the s490 claim.
- H4 absolutes [VM tN]: t1 pp median 50-75, t2 pp median 70-95
  tok/s. Why: s446 65.12 / 84.65 quiet; wider for residual load.
- H5 quiet gate [VM]: median loadavg-1m before runs <= 1.5.
  Why: s446 ran at 0.63-1.11; above ~1.5 the ~1.5-CPU quota is
  saturated by peers and "quiet confirm" is not established,
  whatever the paired ratio says.

## Attempt 1 (contended, not the confirm)

04:12-04:19 IST: quiet-wait exited at load1 1.48 after 105s, then
peer benches (s458/s492 engine procs observed in ps) saturated the
quota: median load_before_1m 3.60, t1 pp median 27.07 tok/s
(~0.42x s446 quiet), pp paired median 0.9568, decode 0.8403.
H1 held; H5 failed, so H2/H3/H4 are inconclusive from attempt 1 —
under quota saturation t2 gains nothing, which is itself the
expected quota signature. Evidence in `attempt1-contended/`.

## Attempt 2 protocol (written before attempt 2 runs)

Same hypotheses H1-H5, same arms/rounds. Tightened quiet gate,
because loadavg alone lagged peer starts in attempt 1: wait up to
900s for zero sibling `engine_v19*`/`llama-bench` processes AND
load1 <= 1.2, sustained over two checks 20s apart; between rounds,
pause up to 300s if a sibling bench appears. If gates time out,
run anyway and H5 decides inconclusive vs confirm.

Attempt 2 aborted before round 1 (~04:37 IST): 900s quiet gate
timed out with siblings=2-4 and load1 rising to 8-9 (peer waves
benching on the shared quota); killed during round-1 pause, zero
runs recorded, log in `attempt2-aborted/`. Running contended
again would only re-measure attempt 1.

## Attempt 3 protocol (written before attempt 3 runs)

Same H1-H5/arms/rounds. Quiet gate extended for the overnight
window: wait up to 3600s for zero sibling bench procs AND
load1 <= 1.2 sustained 2 checks 20s apart; between-round pause
up to 600s if siblings appear. Timeout => run anyway, H5 decides.

Attempt 3 first launch killed by runtime restart during quiet-wait
(waited 1320s, siblings 2-8, load1 up to 12.56, zero runs; log in
`attempt3-restart-killed/`). Relaunched under identical attempt-3
protocol/hypotheses; no results existed to bias the relaunch.

Relaunch note: runtime restart also wiped /tmp, so the s446 binary
is gone. Rebuilding from the same committed engine.rt (`e5e508ee...`)
via `engine-v19-kvauto-threaded/build.sh` to /tmp/s490 before any
attempt-3 run; binary sha/size/simplify-note recorded in build
output, H1 gen_sha still gates identity. This adds build variance
attempt 1 did not have — if H2 fails with H1 held and H5 held,
build variance is a named suspect.

## Hypotheses checked

No quiet window occurred in ~2h of attempts (04:12-06:03 IST):
attempt 1 ran contended (median load_before_1m 3.60), attempt 2
aborted pre-run (load 8-9), attempt 3's 3600s sibling+load gate
timed out (load1 15.2 at expiry, peer waves benching throughout,
siblings rarely 0 and never with load1 <= 1.2 sustained), killed
in round-1 pause. Verdicts therefore rest on attempt 1 + gate logs.

| # | predicted | measured [VM] | verdict | changes |
|---|---|---|---|---|
| H1 | gen_sha 6f9867799d6f t1/t2 | single gen_sha, 128 ids, rc=0, 14/14 attempt-1 runs | held | threaded exactness re-confirmed |
| H2 | pp t2/t1 paired median 1.15-1.40, rounds >1.05 | attempt1 contended 0.9568 (rounds 0.8287-1.4301); no quiet run | inconclusive | s446 1.2965 neither confirmed nor refuted; do not quote 0.9568 as scaling — quota saturated |
| H3 | decode t2/t1 1.10-1.45 | attempt1 contended 0.8403 | inconclusive | same quota caveat |
| H4 | t1 pp 50-75, t2 pp 70-95 | attempt1 medians 27.07 / 24.64 tok/s | failed (contended) | absolutes ~0.42x s446 quiet; load, not engine |
| H5 | median load_before_1m <= 1.5 | attempt1 3.60; attempt3 gate never passed in 3600s | failed | quiet confirm needs orchestrator-level bench serialization or unquota'd host; per-agent gates cannot create quiet while waves spawn |

Next step for a real confirm: rerun `run.py` unchanged when no
peer waves are benching (gate will pass in ~40s), or on Jon's
3450U. Row s490 stays open/doing — confirm not established.
Evidence: `attempt1-contended/` (results.json, summary.txt,
14 run files), `attempt2-aborted/run.log`,
`attempt3-restart-killed/run.log`, `attempt3-gate-timeout/run.log`,
`build.log` (rebuilt binary 893,496 B, sha256 `9599259a...`).
