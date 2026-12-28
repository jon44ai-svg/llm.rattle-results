# bench-quiet attempt 5 — 2026-12-27 (s272) [VM t1]

**Outcome: QUIET RUN COMPLETE, exit 0.** First successful
quiet paired re-bench (attempts 1-4 honest no-runs).
Command: `quiet_bench.py --candidates v17,combinef32,combinef16
--rounds 7 --wait 600`, pp128/gen128 rep, `taskset -c 3`.
An earlier invocation the same evening admitted at loadavg1
1.06 sustained but was killed by a 900 s wrapper timeout in
round 6 (numbers discarded); rerun with cached binaries
completed. Admission loadavg1 0.41/0.15 sustained 60 s;
per-run loadavg1 0.35-0.91. Raw log:
`runs-2026-12-27-attempt5.txt`.

gen_sha single-valued PASS: v17=combinef32=`6f9867799d6f`
(bit-identical), combinef16=`4a9dee8c4031`.

| candidate | pp med | dec med | load_s med | paired pp [min,max] | paired dec [min,max] | paired load |
|---|---:|---:|---:|---|---|---|
| v17 | 47.86 | 23.00 | 1.961 | 1.000 | 1.000 | 1.000 |
| combinef32 | 48.24 | 23.73 | 1.908 | 1.012 [0.918,1.120] | 1.033 [0.954,1.068] | 0.941 |
| combinef16 | 46.52 | 22.98 | 1.572 | 0.971 [0.939,1.061] | 0.991 [0.942,1.024] | 0.881 |

All tok/s [VM t1]. Read: combinef32 (final candidate,
default --kv f32) shows **no quiet regression**; paired
medians pp +1.2% / dec +3.3% but ranges straddle 1.0, so
claim neutrality-to-small-gain, not a settled speedup.
combinef16 short-ctx dec neutrality confirmed within noise
(0.991, range straddles 1.0); pp median 0.971 likewise
unsettled. Load-time paired medians <1.0 with wide ranges.
Absolutes are this VM only; do not compare across machines.
