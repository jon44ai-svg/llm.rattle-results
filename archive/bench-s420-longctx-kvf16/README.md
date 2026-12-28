# bench-s420-longctx-kvf16 — long-ctx KV-f16 idle bench attempt (s420, 2026-12-28)

Status: **parked, memory-blocked honest no-run.** No engine was
built or run, no bench numbers were produced, and no kanban /
STATUS / shipped-engine files were touched. This directory is
the only write.

Planned experiment (only if admitted): paired `--kv f32` vs
`--kv f16` at ctx4096, short generation, [VM t1] via
`taskset -c 3`, fresh process per run, AB/BA order. Admission
gate, checked first: `MemAvailable >= 1.59 GiB`
(= 1,667,236 kB) before starting, so the ctx4096 f32 arm
(prior RSS 1,386,904 KiB in `perf-longctx-kvf16/README.md`,
s231) cannot OOM sibling work. Prior attempts s273 / s290 /
s328 / s336 were all memory-blocked at this same gate.

## Hypotheses

Written before any bench run (the gate check below is the
admission test, not the bench; no run was started):

- H1 (admission): MemAvailable [VM] is likely still below the
  1.59 GiB gate — four consecutive prior attempts
  (s273/s290/s328/s336) were blocked and sibling waves are
  running overnight — so the honest outcome is a no-run with
  sampled evidence and no numbers. Pass/fail line: any sample
  >= 1,667,236 kB admits the paired run; all samples below
  parks the row.
- H2 (only if admitted): paired f16/f32 at ctx4096 [VM t1,
  taskset -c 3] shows RSS delta about -459 MB (KV formula,
  s231 measured -458,740 KiB) and identical gen_sha; pp/dec
  ratio direction positive but magnitude unclaimed (s231's
  single contended pair, pp 1.221 / dec 1.149, was flattered
  by falling load). A quiet AB/BA magnitude is what this row
  owes; anything contended does not settle it.

## Gate check (2026-12-28, UTC; 02:07-02:09 IST)

MemAvailable samples from `/proc/meminfo`:

| time (UTC) | MemAvailable kB | GiB |
|---|---:|---:|
| 00:07:57 (first check) | 1,121,904 | 1.070 |
| 00:08:06 | 1,091,580 | 1.041 |
| 00:08:07 | 1,100,408 | 1.049 |
| 00:08:12 | 1,088,236 | 1.038 |
| 00:08:22 | 1,009,048 | 0.962 |
| 00:08:32 | 1,112,700 | 1.061 |
| 00:08:42 | 1,106,820 | 1.055 |
| 00:08:52 | 1,084,740 | 1.034 |
| 00:09:02 | 1,032,740 | 0.985 |

Peak 1,121,904 kB is 545,332 kB (~0.52 GiB) below the
1,667,236 kB gate. Loadavg1 over the sampled minute was
0.84-1.43 (CPU not the blocker; memory is). Swap was already
480 MiB used at first check. Bench aborted before any build
or run: starting the f32 arm would have risked OOM-killing
siblings, which the gate exists to prevent.

## Hypotheses checked

- H1: **held.** All 9 samples [VM] below the 1.59 GiB gate
  (0.962-1.070 GiB); row parked, no numbers invented. This is
  the fifth consecutive memory-blocked attempt at ctx4096
  (s273/s290/s328/s336/s420), strengthening s336's conclusion:
  schedule this rerun on an idle VM or another machine, not
  during parallel overnight waves.
- H2: **inconclusive — not admitted.** No paired run, so no
  pp/dec ratio, RSS delta, or gen_sha from s420. The s231
  verdict stands unchanged: memory halving exact, long-ctx
  speed direction positive, magnitude unproven, quiet AB/BA
  ctx4096 (>=2 rounds) still owed.

## Next step to unblock

Re-run admission when MemAvailable >= 1.59 GiB sustained
(idle VM / after sibling waves drain), then the paired
ctx4096 f32/f16 short-gen bench [VM t1, taskset -c 3] as
planned above, with H2 checked against measured ratios.

## Retry hypotheses (2026-12-28 ~02:13 IST, before retry sampling)

Written before the retry gate sampling; the first attempt above
(02:07-02:09 IST, peak 1.070 GiB) is unchanged.

- R1 (admission): MemAvailable [VM] on retry is still below
  the 1.59 GiB (1,667,236 kB) gate — first check this retry
  was 614,700 kB (0.586 GiB), lower than the first attempt's
  peak, with sibling overnight waves still running — so the
  honest outcome is again a no-run: no build, no engine run,
  no bench numbers. Pass/fail line: a sustained sample
  >= 1,667,236 kB admits the paired ctx4096 run; all samples
  below parks the row again.
- R2 (only if admitted): paired `--kv f32` vs `--kv f16`
  ctx4096 short-gen [VM t1, taskset -c 3], AB/BA, shows RSS
  delta about -459 MB and identical gen_sha; pp/dec ratio
  direction positive, magnitude unclaimed until measured
  quiet (s231 contended pair pp 1.221 / dec 1.149).

## Retry gate check (2026-12-28 00:13:11-00:15:11 UTC, 02:13-02:15 IST)

Raw samples: `gate-retry.txt` (13 samples, 10 s apart).
MemAvailable [VM] ranged 433,856-576,544 kB
(0.414-0.550 GiB), peak 576,544 kB — 1,090,692 kB
(~1.04 GiB) below the 1,667,236 kB gate, and trending down
over the window. Loadavg1 was 0.03-0.25 (CPU idle; memory is
the blocker) and swap was already ~440 MiB used. Even the
f16 arm alone (prior RSS ~928 MB = 1,386,904-458,740 KiB,
s231) exceeds peak MemAvailable; the f32 arm (1,386,904 KiB)
exceeds it by ~2.4x. Bench aborted before any build or run,
per the gate: starting either arm would risk OOM-killing
sibling work / swapping the measurement into meaninglessness.

## Retry hypotheses checked

- R1: **held.** All 13 retry samples [VM] below the
  1.59 GiB gate (peak 0.550 GiB, worse than the first
  attempt's 1.070 GiB peak minutes earlier); honest no-run,
  no numbers invented. Sixth consecutive memory-blocked
  attempt at ctx4096 (s273/s290/s328/s336/s420 attempt 1/
  s420 retry). The VM is not getting quieter during parallel
  overnight waves — this row needs an idle VM, Colab, or
  another machine, scheduled as such, not another retry
  inside a wave.
- R2: **inconclusive — not admitted.** No paired run, so no
  pp/dec ratio, RSS delta, or gen_sha from s420. s231 verdict
  stands: KV memory halving exact (-458,740 KiB measured),
  long-ctx speed direction positive, magnitude unproven;
  quiet AB/BA ctx4096 (>=2 rounds) still owed.
