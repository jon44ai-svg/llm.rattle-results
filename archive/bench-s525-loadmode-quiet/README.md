# bench-s525-loadmode-quiet — s525 loadmode quiet idle [VM t1]

Row s525: "Bench loadmode quiet idle". Third attempt at the
quiet absolutes s452/s458 never got: s452 loadavg 1m 2.33-3.98,
s458 quiet gate FAILED (max load_before 3.81, decode paired
1.33 proving differential steal). Both left paired-only
evidence: pp A/B 1.1229/1.1515, load_s A/B 1.854 contended /
1.1605 paired-under-contention, peak RSS diff ~359.5k KiB.
Open item: quotable quiet absolutes + quiet load_s A/B.

Difference vs s458: idle-gated. run.py waits before EVERY run
until loadavg 1m <= 2.0 on 3 consecutive 10 s polls
(sustained, not a dip), up to 720 s wait for the first run (60 s for later runs once
one timeout has already failed the gate — paired+RSS only
then, no 2 h burn); on timeout it runs anyway and marks
that run gate-failed (never silently
relabels contended numbers quiet). At planning loadavg 1m was
9.45-9.70 (parallel wave27 workers), so the wait is the point:
either an idle window opens as the wave drains, or this row
records a third failed quiet gate with wait evidence.

## Method (planned)

Same binary source as s452/s458: `engine-v19-kvauto/engine.rt`
unproved -O3, same crate list as its build.sh, output
/tmp/s525 (transform.py not re-run). Model Qwen3-0.6B Q4_K_M
`~/workspace/models/`, pp128 ids from
`engine-v19-kvauto/ids_pp128.txt`, gen128, default `--kv f32`,
`taskset -c 3` [VM t1], 5 rounds interleaved, order alternating
A,B / B,A / A,B / B,A / A,B:

- A = `--prefill orig-drop --chunk 64`
- B = `--prefill repack --chunk 128`

Per run: idle-wait seconds + polls, loadavg before/after,
/proc/stat steal ticks before/after, wall, weights line
(load_s, repack_s, arena/resident), rss stages (rss_kb +
VmHWM), timing pp/decode, gen_sha. Headline = paired
per-round ratio medians; absolutes [VM t1] quotable only if
quiet gate passes (every run idle-gated, load_before 1m
<= 2.0, no wait timeouts).

## Hypotheses

Written and committed before any s525 build/run [VM t1]:

- H1 identity [VM t1]: all 10 gen128 runs gen_sha
  `6f9867799d6f`, fallback=0, rc=0. Why: s452 15/15 and
  s458 10/10 same sha; modes differ only in originals'
  residence during load/prefill.
- H2 quiet gate [VM t1]: idle gate eventually opens
  (load_before 1m <= 2.0 sustained for all 10 runs, no
  720 s timeout), total idle wait 60-1800 s. Why: wave27
  workers are finite benches; load 9.45 at planning should
  drain between waves. If any run times out, quiet gate
  FAILED a third time and absolutes are not quotable —
  that outcome would say quiet windows do not occur
  spontaneously overnight and must be scheduled/reserved.
- H3 pp128 [VM t1]: if quiet, A 56-72 tok/s, B 48-64 tok/s,
  paired A/B 1.07-1.17, per-round paired spread (max-min)
  < 0.10. Why: fair5 orig/repack 1.124x, fair6 kvauto orig
  65.75, s452/s458 paired 1.1229/1.1515 under contention;
  spread was 0.79-2.42 in s458 purely from steal.
- H4 decode [VM t1]: if quiet, paired A/B 0.97-1.03 and
  absolutes 26-34 tok/s both arms. Why: identical repacked
  store after arena drop; fair6 decode 30.55; s458's 1.33
  paired was differential steal, the canary this gate
  exists to kill. Decode paired outside 0.97-1.03 despite
  load gate passing = loadavg is not a sufficient quiet
  proxy (steal without runnable load).
- H5 peak RSS [VM t1]: VmHWM A 855-890k KiB, B 500-535k
  KiB, paired diff 340-375k KiB, ratio 1.63-1.76. Why:
  s452/s458 872,936 vs ~513.4k KiB, diff ~359.5k,
  load-invariant; should replicate regardless of gate.
- H6 load_s (the open item) [VM t1]: if quiet, paired A/B
  load_s 0.90-1.50 with absolutes A 1.4-2.6 s, B 1.2-2.2 s.
  Why: s458 paired median 1.1605 (upper-biased for A),
  fair5 load_s 1.36-1.76 s both modes; orig-drop zeroes +
  preads a 391 MB arena then repacks from RAM, repack
  streams preads. Quiet A/B >= 1.5 = arena load genuinely
  expensive; <= 1.1 = s452's 1.854 was all contention.
- H7 post-prefill RSS [VM t1]: A end rss_kb within
  0.97-1.03x of B end rss_kb. Why: s452/s458 A end ~513.9k
  = B end ~513.4k KiB; arena drop is peak-only cost.

## Hypotheses checked

Run 2026-12-28 05:02-05:37 IST [VM t1], binary sha256
`637226d8...` (870,416 B, same size as s452/s458, one known
simplify note), git `acdbaf9` (hypotheses). **Quiet gate
FAILED a third time, worse: the idle gate itself is an
invalid proxy.** Total idle wait 1760.2 s; only 2/10 runs
passed the gate (load_before 1m 1.39, 1.32) and both were
in fact severely contended — r1 A was **OOM-killed (rc=-9)**
during load, r1 B ran pp128 4.96 / decode 2.23 tok/s with
308 steal ticks and load_after 1m 7.70. The other 8 runs
timed out (720 s + 7x60 s) at load_before 2.33-4.26.
Completed 9/10; paired rounds are r2-r5 only.
run.py's summary crashed on the OOM run's pp=None;
`summarize.py` regenerated results.json/summary.txt from
results-partial.json (no rerun).

Why the gate lied: loadavg 1m <= 2.0 sustained 30 s occurred
while loadavg 5m was 4.44/5.64 — parallel workers were in
memory/IO phases (not runnable), then ramped mid-run.
Loadavg measures runnable queue, not memory pressure or
steal; orig-drop's +351 MiB peak is exactly what OOM-kills
under that invisible pressure. A valid quiet gate needs
5m load + available-memory + steal-rate checks, or a
reserved window with no parallel wave — waiting for a
loadavg dip does not create one.

Paired medians r2-r5 [VM t1] (contended, NOT quotable as
mode effects): pp A/B 0.853 (0.642/1.161/0.950/0.757),
decode 0.813, load_s 1.428 (spread 2.18), wall 1.291.
Decode paired 0.81 on an identical decode store again
proves differential steal; even paired ratios are biased
this time (A ran second in r2/r4 when contention differed).
Medians (steal-affected, not quotable): A pp 19.50 /
decode 9.37, B pp 20.12 / decode 9.88 tok/s.
Peak VmHWM A 872,938 vs B 513,432 KiB, paired diff
**359,504 KiB**, ratio 1.7002 — replicates s452/s458.

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 | gen_sha 6f9867799d6f all 10, rc=0 | 9/9 completed same sha, fallback=0; r1 A rc=-9 OOM, gen_n=0 | failed (OOM) | identity holds where it ran; orig-drop peak is an OOM liability under parallel memory pressure, repack survived all 5 |
| H2 | gate opens all 10, wait 60-1800 s | wait 1760.2 s, 8/10 timeouts, max load_before 4.26; the 2 gate passes were false-quiet (OOM + pp 4.96) | failed | quiet windows do not occur spontaneously overnight AND loadavg-1m gate is invalid; needs reserved window or 5m+mem+steal gate |
| H3 | quiet A 56-72, B 48-64, paired 1.07-1.17, spread <0.10 | A med 19.50, B med 20.12; paired 0.853, spread 0.52 | failed (not quiet) | no pp conclusion; s452/s458 paired 1.12/1.15 remain the best pp evidence |
| H4 | quiet decode paired 0.97-1.03, absolutes 26-34 | paired 0.813, A med 9.37 / B med 9.88 tok/s | failed | canary fired: differential steal + false-quiet gate; loadavg is not a sufficient quiet proxy (predicted exactly this failure mode) |
| H5 | HWM A 855-890k, B 500-535k KiB, diff 340-375k, ratio 1.63-1.76 | A 872,938, B 513,432 KiB; diff 359,504 KiB, ratio 1.7002 | held | RSS replicates third time to <0.1%; load-invariant, quotable |
| H6 | quiet load_s paired 0.90-1.50, A 1.4-2.6 s, B 1.2-2.2 s | paired 1.428 but spread 0.99-3.17; medians A 5.74 / B 5.19 s (r1 B 17.38 s) | inconclusive | median inside range by luck; absolutes ~3x quiet prediction, load_s quiet truth still open — do not quote 1.43 as quiet |
| H7 | A end rss within 0.97-1.03x B end | 513,900 vs 513,432 KiB = 1.001x | held | arena drop real; peak-only RSS cost, but peak is what OOM-killed r1 A |

## Gate + recommendation

Quiet gate FAILED [VM t1]: absolutes and paired speed
ratios not quotable. Quotable: RSS (diff 359,504 KiB,
ratio 1.7002, third replicate), gen_sha identity 9/9,
and the method finding — **stop attempting quiet benches
by waiting during parallel waves**. Three attempts
(s452, s458, s525) all contended; s525 additionally shows
the loadavg gate passes precisely when memory pressure is
invisible, and orig-drop OOMs there. Either (a) reserve a
window (parent pauses other workers; gate on loadavg 5m
<= 2.0 AND MemAvailable headroom AND steal rate ~0), or
(b) accept paired-only evidence from s452/s458 and close
the quiet-absolutes item. Recommendation unchanged:
`repack` memory-constrained default (513,432 KiB peak,
survived 5/5), `orig-drop` only with ~351 MiB peak
headroom for ~+12-15% prefill [VM t1 paired, s452/s458].

Files: run.py, summarize.py, run.log, build.log,
summary.txt, results.json, results-partial.json,
run_t1_*.txt (raw, command first line; r1p1 is the OOM
truncation).
