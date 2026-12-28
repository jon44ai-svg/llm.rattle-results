# bench-s524-t2-fair-ggml-decode2 — t2 fair ggml, decode2/threaded (s524)

Question: at t2 (the VM ceiling per s446), where do the two
unpromoted candidates stand vs ggml in one session, and what
would combining them predict? decode2 is serial (no pool), so
it enters at t1; threaded is the only t2 engine arm. No
combined decode2+threaded engine exists yet — H6 is an
explicit multiplicative estimate, not a measurement.
No promotion (Jon's call), shipped engine untouched, no
downloads/VNNI. Disjoint: only this dir + /tmp/s524 written;
engine.rt files built as committed, transforms not re-run.

Arms, Qwen3-0.6B Q4_K_M, pp128+gen128, 5 rounds order-rotated,
`--prefill orig-drop --chunk 64 --load-threads 1` (engine arms):
- S = `engine-v19-kvauto` shipped serial, taskset -c 3 [VM t1]
- D = `engine-v19-kvauto-decode2` serial, taskset -c 3 [VM t1]
- T = `engine-v19-kvauto-threaded --threads 2` (pool defaults
  spin1000/min1.5M), taskset -c 2-3 [VM t2]
- G = ggml llama-bench b13368 `-p 128 -n 128 -r 1 -t 2 -ngl 0`,
  taskset -c 2-3 [VM t2] (tg depth-0 vs engine ctx128-254,
  engine handicapped as fair6/s446)
VM ~1.5-CPU shared quota, 4 vCPU visible, wave siblings
benching (loadavg 1m ~9 at write time). s489 lesson: under
contention t1-pinned vs t2 ratios measure contention geometry
(probe t2/t1 3.59), so this harness load-gates: wait <=25 min
for loadavg 1m < 1.8 before round 1, <=180 s for < 2.5 before
later rounds. Claims are paired per-round ratios; absolutes
only under H7.

## Hypotheses

Written before any s524 build or run (Jon rule 12):
- H1 identity [VM t1/t2]: S/D/T gen_sha all `6f9867799d6f`,
  128 gen ids, rc=0. Why: decode2 bench + s447/s446 exactness.
- H2 D/S [VM t1 paired]: decode 1.02-1.10, pp 0.95-1.02.
  Why: bench-decode2 paired 1.0639 / 0.9825 quiet.
- H3 T/S [VM paired]: decode 1.15-1.40, pp 1.15-1.40.
  Why: s446 threaded t2/t1 1.2902 dec / 1.2965 pp quiet;
  threaded t1 ~ shipped (pool serial branch <0.1%, s447 H6,
  itself unmeasured — T/S conflates that residual).
- H4 T/G fair t2 [VM t2 paired]: decode 0.90-1.15, pp
  0.45-0.65. Why: s446 E/G t2 1.0401 dec / 0.5538 pp.
  Quota-shaped parity, not an unquota'd win claim.
- H5 D/G [VM paired, D t1 vs G t2]: decode 0.80-0.95, pp
  0.38-0.50. Why: D medians 66.43/33.74 [VM t1] (bench-
  decode2) vs G t2 153.27/38.84 [VM t2] (s446).
- H6 combined estimate: (D/S)x(T/G) decode 0.95-1.20
  (point ~1.11), pp 0.43-0.66 (point ~0.54). Why: kernel
  and pool wins are on disjoint mechanisms (slice-hoist vs
  row partition) so multiplicativity is plausible but
  unproven; a combined build is the real test. Decode
  estimate >1.0 would make that build the north-star lever
  at t2 on this VM; pp stays ~half of ggml either way.
- H7 load/absolutes [VM]: gate obtains (load1 <1.8 start,
  <2.5 before each round) and S pp 55-75 / dec 27-34,
  G pp 130-175 / tg 33-44 tok/s. If gate times out or load
  re-spikes, absolutes are contended-labelled, ratios
  flagged geometry-suspect per s489, verdict may be
  inconclusive rather than a claim.
- H8 pool cost [VM t2]: T decode dispatch <10 us/call,
  wait <80 us/call median. Why: s446 t2 ~3 / ~20 us/call
  quiet; s489 contended 380 / 249. Wait >>80 = worker
  starvation, explains any H3/H4 compression.

## Amendment after aborted attempt 1 (before rerun)

Attempt 1 (05:03 IST) passed the load gate (1.64) then S/D/T
were OOM-killed rc=-9 (`aborted-oom/`): MemAvailable ~1.5 GB
with wave siblings resident; load gate alone is insufficient.
Rerun gate, hypotheses unchanged: before every arm wait for
MemAvailable >= 2400 MB (cap 900 s first arm, 300 s later);
round load gates as before; any gate timeout aborts the bench
as inconclusive instead of running contended/OOM. H7 now
also requires the memory gate to have obtained per arm.

## Amendment 2 after gate timeout (before attempt 3)

Attempt 2 waited the full 1500 s round-1 gate without load
<1.8 and MemAvailable >=2400 MB ever holding jointly
(`aborted-gate/`; ended load 3.53, avail 538 MB). Overnight
window allows a longer wait: attempt 3 gate caps round-1
3600 s, later round/mem gates 900 s. Mem threshold relaxed
2400 -> 2000 MB: engine orig-drop RSS ~873 MiB (s452), so
2000 MB avail + load <1.8 (siblings idle) still leaves >1 GB
headroom; attempt-1 OOM was at ~1.5 GB avail under active
sibling allocation. Hypotheses H1-H8 unchanged.

## Hypotheses checked

2026-12-28 05:03-06:33 IST, three attempts, no timed arm ever
completed. Builds green (one simplify note each, threaded
893,496 B as s447; binary sha256 in `build.log`). Attempt 1
OOM-killed S/D/T rc=-9 (`aborted-oom/`). Attempts 2+3 waited
1500 s + 3603 s at the round-1 gate: 340 checks total, load
<1.8 on 14, MemAvailable >=2000 MB on 67, joint 0 — load and
memory lulls anti-correlate while wave siblings bench
(`aborted-gate/`). Verdict: INCONCLUSIVE, quiet rerun owed;
row parked blocked, not done. No contended numbers quoted
(s489 geometry lesson).

| # | predicted | measured [VM] | verdict | changes |
|---|---|---|---|---|
| H1 identity | gen_sha 6f9867799d6f S/D/T | no arm completed (OOM/gate) | inconclusive | identity still rests on bench-decode2/s446 |
| H2 D/S dec 1.02-1.10 | not run | inconclusive | bench-decode2 1.0639 stands |
| H3 T/S dec/pp 1.15-1.40 | not run | inconclusive | s446 1.2902/1.2965 stands |
| H4 T/G t2 dec 0.90-1.15 pp 0.45-0.65 | not run | inconclusive | s446 1.0401/0.5538 stands, unconfirmed in-session with D |
| H5 D/G dec 0.80-0.95 pp 0.38-0.50 | not run | inconclusive | cross-session estimate only |
| H6 combined est dec 0.95-1.20 | not computable in-session | inconclusive | combined build still untested lever |
| H7 gate obtains | 0/340 joint checks, load to 15.8, avail to 246 MB | failed | joint load+mem gate is the binding constraint under waves; rerun needs sibling-free window, not longer wait alone |
| H8 pool dispatch/wait | not run | inconclusive | s446 ~3/~20 us/call stands |

Rerun when no sibling bench procs: `bash build.sh &&
S524_WAIT_S=3600 python3 run.py` in this dir (hypotheses
above stand; do not edit Before sections). Binaries may
still be in /tmp/s524. No promotion; shipped untouched.
