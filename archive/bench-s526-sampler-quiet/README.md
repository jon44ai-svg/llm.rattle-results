# bench-s526-sampler-quiet — s526 sampler quiet idle [VM t1]

Disjoint row: only this directory is touched. No engine, crate,
spec, CI, or kanban file is edited; nothing is promoted. Shipped
sampler only: fresh unproved build of `engine-v19-kvauto/engine.rt`
(1 simplify note gated, as s450), pp128 (`engine-v17/ids_pp128.txt`)
gen128 seed42, `taskset -c 3`, `--kv f32 --load-threads 1` [VM t1].

Why again after s450: s450 was labelled quiet but loadavg 1m was
1.17-2.07 and greedy r1 decode (25.90) sat 12% below r2/r3
(29.47/30.16), so its absolutes are contended-ish and the idle
absolute + idle A/A spread are still owed. This row adds an
explicit idle gate: rounds start only after loadavg 1m < 1.0
sustained over 3 polls 20s apart (build excluded, build first,
then wait), 5 rounds, config order rotates, loadavg recorded
per run. If the gate never opens within the wait budget, that
is reported as Hload failed and no absolute is quoted as idle.

Configs: greedy (control + shipped gate), t0.7k20, t0.7k40,
t1.0k40, t0.7k0 (full-softmax fallback control). Greedy appears
twice per round under two labels (greedy, greedyAA) as the
in-run A/A control: same binary/config, so its paired ratio
prices idle noise directly.

## Hypotheses
Before any s526 run (written before build/run):
- Hload: idle gate opens (loadavg 1m < 1.0 x3 polls) within
  25 min of waiting after build, and loadavg 1m stays < 1.5
  for all 5 rounds [VM t1]. Why: overnight parallel agents
  drain in waves; s450 already saw 1.17-1.34 late. If failed,
  absolutes are not idle-quotable, paired ratios only.
- Hseed: seeded-identical repeat PASS: gen_sha single-valued
  per config across all rounds, greedy == greedyAA ==
  `6f9867799d6f` (shipped pp128/gen128 gate), temp shas equal
  s450's (t0.7k20 `7c09491c1956`, t0.7k40 `0502eed405a8`,
  t1.0k40 `6b28e4514ae2`, t0.7k0 `ac594ef7738e`) [VM t1].
  Why: same shipped engine/config/seed as s450; any drift is
  a correctness finding, not noise.
- Haa: greedyAA/greedy paired decode median 0.99-1.01 and
  every round ratio within 0.97-1.03 [VM t1 idle]. Why: A/A
  same config; s450 greedy spread was load, not sampler.
- Htemp: temp top-k paired decode vs greedy median
  0.98-1.02 for t0.7k20/t0.7k40/t1.0k40 [VM t1 idle].
  Why: s450 paired medians 0.999-1.004; threshold-select
  over 151936 logits is small vs Q4/Q6 matvec per token.
- Hk0: t0.7k0 paired decode vs greedy median 0.55-0.65
  [VM t1 idle]. Why: s450 0.599; full collect+sort+softmax
  fallback costs ~13ms/token extra at ~30 tok/s.
- Habs: idle absolutes [VM t1]: greedy decode median
  29.5-32.5 tok/s, prefill 58-68 tok/s; temp top-k decode
  within Htemp of greedy; t0.7k0 decode 16.5-19.5 tok/s.
  Why: s450 contended-ish medians dec 29.47-29.94, pp
  58.7-59.5, k0 dec 17.63; idle should be >= those, with
  fair6 ggml dec 39.50 / pp 120.17 as the (different-engine)
  ceiling context, not a prediction.

## Hypotheses checked
Attempt 1 (raw `bench.txt`, build 870496 B 1 simplify note):
idle gate never opened in 25 min — loadavg 1m ranged 0.95-16.67
during the wait (best streak 2 polls <1.0 at t=700-720s, then a
new wave), 2.39-5.34 during rounds on 4 vCPU. Rounds ran flagged
non-idle per pre-registration. Absolutes are NOT idle-quotable.

| # | predicted | measured [VM t1, contended] | verdict |
|---|---|---|---|
| Hload | gate opens <=25min, rounds <1.5 | timeout; rounds load1m 2.39-5.34 | FAILED |
| Hseed | shas = s450, greedy 6f9867799d6f | all 6 configs sha_ok, single-valued, 5/5 rounds | held |
| Haa | AA/greedy median 0.99-1.01, rounds 0.97-1.03 | median 1.4218, rounds 0.6728-1.5265 | FAILED (contention, not sampler: identical config) |
| Htemp | temp/greedy median 0.98-1.02 | k20 0.7822, k40 1.1149, t1.0k40 1.0574 | inconclusive — inside A/A noise envelope |
| Hk0 | k0/greedy median 0.55-0.65 | 0.8092, rounds 0.4153-0.9255 | inconclusive — direction <1 in 5/5 rounds, magnitude swamped |
| Habs | greedy dec 29.5-32.5 idle | median 14.00, best single run 30.22 (t0.7k40 r1) | not tested (no idle window) |

What it changes: (1) seeded sampler exactness re-confirmed on
shipped kvauto under load — Hseed is load-independent and held.
(2) No perf claim from attempt 1: A/A median 1.42 prices the
noise; any temp-vs-greedy delta < ~40% is unmeasurable in this
regime, consistent with s450 paired medians ~1.00 at load ~1.3.
(3) Idle absolutes still owed -> attempt 2 below, longer wait,
no rounds at all if the gate stays shut (do not add load).

## Attempt 2 hypotheses (before run, appended 2026-12-28 ~05:40 IST)
Same binary/configs/rounds as attempt 1, WAIT budget 75 min,
RUN_ON_TIMEOUT=0 (gate shut = no rounds, report only).
- H2load: gate (load1m <1.0 x3 polls) opens within 75 min and
  rounds stay load1m <1.5 [VM t1]. Why: waves drain toward the
  07:30 wrap; attempt 1 twice neared the gate (t=120s 1.18,
  t=700-740s streak 2). Counter-risk: refill waves re-spike
  (attempt 1 peaked 16.67), so this may fail again.
- H2seed/H2aa/H2temp/H2k0/H2abs: identical ranges to
  Hseed/Haa/Htemp/Hk0/Habs above, judged only if H2load holds;
  if H2load fails they are untested, not failed.

## Attempt 2 hypotheses checked
PENDING — filled after attempt 2, sections above unedited.
