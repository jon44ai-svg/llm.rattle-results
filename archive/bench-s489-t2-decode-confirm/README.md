# bench-s489-t2-decode-confirm — thread-pool t2 decode confirm (s489)

Confirm/refute s446's surprising t2 decode result in a fresh
session: E = `engine-v19-kvauto-threaded` (s447 candidate, binary
sha256 `7657c30b…f5839`, same bytes as s446, copied to /tmp/s489;
shipped `engine-v19-kvauto` is serial, untouched, no promotion)
vs G = ggml llama-bench b13368. Qwen3-0.6B Q4_K_M, pp128+gen128,
E `--prefill orig-drop --chunk 64 --load-threads 1 --threads {1,2}`
(pool defaults), G `-p 128 -n 128 -r 1 -t {1,2} -ngl 0`
(tg depth-0 vs E decode ctx128-254, E handicapped as fair6/s446).
6 rounds, 4 arms/round, order rotated by round, nested pinning
t1=`taskset -c 3`, t2=`-c 2-3`. Claims are paired per-round
ratios only; absolutes load/steal-affected. VM ~1.5-CPU shared
quota, 4 vCPU visible: t2 partially fits quota, not unquota'd.

## Hypotheses

Written and committed before any s489 run (Jon rule 12). Loadavg
1m was 3.1-3.3 at write time (wave agents running) — "quiet" may
not obtain; H6 gates absolutes on it, paired ratios carry claim.
- H1 identity [VM t1/t2]: E gen_sha `6f9867799d6f` every run,
  128 gen ids, rc=0 all arms. Why: s446 H1 held t1/t2/t4.
- H2 E decode scaling [VM paired] PRIMARY: t2/t1 paired median
  1.15-1.40, every round >1.05 = confirmed. Why: s446 paired
  median 1.2902, rounds 1.1805-1.4428, quiet load 0.63-1.11.
  Contention now may compress it (2 threads vs ~1.5 quota shared
  with wave agents); median <1.05 or mixed signs = not confirmed
  under load, quiet rerun owed, not a refutation of s446.
- H3 E prefill scaling [VM paired]: t2/t1 1.15-1.40. Why: s446
  1.2965, rounds 1.2554-1.3795; pp matmat parallelizes cleanly.
- H4 G scaling [VM paired]: tg t2/t1 0.90-1.10, pp 1.05-1.40.
  Why: s446 tg 1.0095 (bandwidth-bound), pp 1.2450.
- H5 E/G [VM paired]: tg t1 0.70-0.90, tg t2 0.90-1.15 (parity
  confirm), pp t2 0.45-0.65. Why: s446 0.8026 / 1.0401 / 0.5538.
  tg t2 >=0.90 confirms parity-on-this-VM; still quota-shaped,
  not an unquota'd win claim.
- H6 absolutes [VM]: quotable only if loadavg 1m <1.5 through
  runs; then E t1 tg 28-34, t2 tg 35-44 tok/s (s446 31.84/39.49).
  If load stays >1.5, absolutes reported but labelled contended
  and no absolute claim made.
- H7 pool cost [VM t2]: E decode dispatch <10 us/call, wait
  <60 us/call median. Why: s446 t2 dispatch ~3, wait ~20 us/call;
  t4 was 10-21 / 119-162 (oversubscription). Wait >>60 under
  load = quota starvation of worker, explains any H2 compression.

## Amendment before short probe (2026-12-28 ~04:28 IST)

Two full attempts aborted for wave contention, evidence in
`aborted-contended/` (E t1 tg 5.76, dispatch 576 us/call) and
`aborted-contended2/` (E t1 tg 4.22 vs s446 31.84 [VM t1],
load 0.68->5.90 during r1 as next wave started; timeout-killed).
Quiet window does not obtain while wave siblings bench. Fallback
probe, hypotheses stated here before it runs: E only, pp128
gen32, 8 rounds t1/t2 order alternated AB/BA, same pins/config.
- P1 identity: single gen_sha across t1/t2, 32 ids, rc=0.
- P2 decode [VM paired, contended]: t2/t1 median 1.05-1.45,
  >=6/8 rounds >1.0 = direction confirmed under load (weaker
  than H2 quiet confirm; magnitude not quotable vs s446 1.2902).
  Median <=1.0 = inconclusive under contention, quiet rerun owed.
- P3 prefill [VM paired, contended]: t2/t1 median 1.05-1.45.
- H4/H5 (ggml) not run in probe: inconclusive this session.

## Hypotheses checked

2026-12-28 ~04:12-04:32 IST. Three attempts, all wave-contended;
quiet window never obtained (siblings benching throughout;
loadavg 1m 0.47 at one instant, 5.90 within r1 of attempt 2 as
next wave started). Full 6-round run aborted twice
(`aborted-contended*`), short probe timeout-killed after 4/8
rounds (`probe.log`, `probe-summary.txt`). Verdict: INCONCLUSIVE,
quiet rerun owed — row parked blocked, not done.

| # | predicted | measured [VM] | verdict | changes |
|---|---|---|---|---|
| H1/P1 identity | gen_sha 6f9867799d6f (gen128) / single sha (gen32) | 6f9867799d6f both aborts; ff4a1374eb22 all 8 probe runs, rc=0 | held | threaded exactness reconfirmed t1/t2 |
| H2 E dec t2/t1 1.15-1.40 quiet | probe paired median 3.5874, rounds 2.79-4.89, load 1.43-10.67 | inconclusive (failed above, contention-inflated) | t1 pinned to cpu3 starved by siblings, t2 spreads over 2 cpus: ratio measures contention geometry, not pool scaling; s446 1.2902 neither confirmed nor refuted |
| H3/P3 E pp t2/t1 1.05-1.45 | probe paired median 4.1561 | inconclusive, same inflation | as H2 |
| H4/H5 ggml | not run (probe E-only) | inconclusive | E/G tg t2 parity 1.0401 (s446) still unconfirmed |
| H6 absolutes if load<1.5 | load >1.5 nearly throughout; E t1 tg median 2.99, t2 10.55 vs s446 31.84/39.49 | gate correctly withheld | no absolute quoted; ~10x steal |
| H7 pool dispatch<10 wait<60 us | dispatch median 379.74, wait 248.78 us/call | failed (contention) | worker starvation signature; explains inflation, not pool design |

Rerun when no sibling bench procs: `python3 run.py` in this dir
(hypotheses above stand, do not edit Before sections). Until
then s446 remains the only t2 decode evidence: paired 1.2902
[VM t2/t1] quiet, E/G tg t2 1.0401 quota-shaped. No promotion,
shipped engine untouched.
