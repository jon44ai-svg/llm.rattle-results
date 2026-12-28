# bench-loadmode-quiet — s458 quiet rerun orig-drop vs repack pp128 [VM t1]

Row s458: quiet loadmode pp128 rerun orig vs repack; s452 was
contended (loadavg 1m 2.33-3.98, absolutes ~1/3 of fair6, only
paired ratios + RSS quotable; load_s A/B 1.854 contended, open).
Gate: quiet interleaved pp128 [VM t1], hypotheses first; if
load>2 quote paired only and say quiet gate failed.

## Method (planned)

Same binary source as s452: `engine-v19-kvauto/engine.rt`
unproved -O3, same crate list as its build.sh, output
/tmp/s458 (transform.py not re-run). Model Qwen3-0.6B Q4_K_M
`~/workspace/models/`, pp128 ids from
`engine-v19-kvauto/ids_pp128.txt`, gen128, default `--kv f32`,
`taskset -c 3` [VM t1], 5 rounds interleaved, order alternating
A,B / B,A / A,B / B,A / A,B:

- A = `--prefill orig-drop --chunk 64`
- B = `--prefill repack --chunk 128`

Per run: loadavg before/after, wall, weights line (load_s,
repack_s, arena/resident), rss stages (rss_kb + VmHWM),
timing pp/decode, gen_sha. Headline = paired per-round ratio
medians; absolutes [VM t1] quotable only if quiet gate passes
(load_before 1m <= 2.0 for all 10 runs).

## Hypotheses

Written and committed before any s458 build/run [VM t1]:

- H1 identity [VM t1]: all 10 gen128 runs gen_sha
  `6f9867799d6f`, fallback=0, rc=0. Why: s452 15/15 same sha;
  modes differ only in originals' residence during load/prefill.
- H2 quiet gate [VM t1]: load_before 1m <= 2.0 for all 10 runs
  (loadavg 0.49-0.77 at planning). Why: overnight wave may
  still ramp; if any run >2.0, quiet gate failed, absolutes
  not quotable, paired ratios + RSS only (per row gate).
- H3 pp128 [VM t1]: A 56-72 tok/s, B 48-64 tok/s, paired A/B
  1.07-1.17, per-round spread < 0.10 if quiet. Why: fair5
  orig/repack 1.124x, fair6 kvauto orig 65.75, s452 paired
  1.1229 under contention; orig-layout prefill matmat wins.
- H4 decode [VM t1]: paired A/B 0.97-1.03, A and B absolutes
  within 10% of each other. Why: identical repacked store
  after arena drop; s452 paired 1.0289 (wide spread).
- H5 peak RSS [VM t1]: VmHWM A 855-890k KiB, B 500-535k KiB,
  paired diff 340-375k KiB, ratio 1.63-1.76. Why: s452
  872,936 vs 513,424 KiB, diff 359,516, load-invariant.
- H6 load_s (the s452 open item) [VM t1]: paired A/B load_s
  0.90-1.50 quiet, i.e. below s452's contended 1.854 but
  possibly >1. Why: orig-drop zeroes+preads a 391 MB arena
  then repacks from RAM; repack streams preads; under memory
  pressure arena cost inflated. If quiet A/B still >=1.5,
  orig-drop load genuinely costs ~that much; if <=1.1, s452
  figure was contention artefact.
- H7 post-prefill RSS [VM t1]: A end rss_kb within 0.97-1.03x
  of B end rss_kb (arena freed; only VmHWM remembers peak).
  Why: s452 A end ~513.9k = B end 513,424 KiB.

## Hypotheses checked

Run 2026-12-28 01:33-01:37 IST, binary sha256 `6a36ba28...`
(870,416 B, same size as s452's, one known simplify note),
git `803bd15` (hypotheses commit). **Quiet gate FAILED**:
load_before 1m = [1.35, 1.29, 1.95, 2.03, 1.95, 1.90, 3.09,
3.57, 3.73, 3.81] — contention ramped during the run
(parallel overnight workers; loadavg lagged the steal: round 1
already shows A tg 29.47 vs B tg 15.32 tok/s on an identical
decode store). Per row gate: absolutes are NOT quotable,
paired ratios + RSS only, and even paired ratios carry a
differential-contention warning (decode paired median 1.33 is
mechanistically impossible as a mode effect).

Paired medians [VM t1]: A/B pp128 **1.1515** (rounds
2.4158/1.1515/1.7073/0.7919/1.1270), A/B decode 1.3300
(1.9236/1.3300/1.4810/1.0642/0.9933), A/B load_s **1.1605**
(0.7922/1.3107/1.0470/1.6729/1.1605), A/B wall 0.8822.
Peak VmHWM A 872,936 vs B 513,376 KiB, paired diff
**359,560 KiB**, ratio 1.7004. Medians (steal-affected, not
quotable): A pp128 25.08 / decode 11.33, B pp128 20.13 /
decode 7.94 tok/s; load_s A 6.304 / B 3.821 s.

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 | gen_sha 6f9867799d6f all 10 | single sha 10/10, fallback=0, rc=0 | held | identity gate passes |
| H2 | load_before 1m <=2.0 all runs | max 3.81, 5/10 runs >2.0 (ramp mid-run) | failed | quiet gate FAILED; absolutes not quotable, paired+RSS only; a truly quiet rerun still owed |
| H3 | A 56-72, B 48-64 tok/s; paired A/B pp 1.07-1.17, spread <0.10 | absolutes steal-affected (only r1 A pp 67.28 in range); paired 1.1515, spread 0.79-2.42 | paired median held, spread failed | +15% pp paired consistent with s452 1.1229/fair5 1.124x, but precision claim dead under contention |
| H4 | decode paired A/B 0.97-1.03 | 1.3300, rounds 0.99-1.92 declining as contention saturates | failed | proves differential steal within rounds (identical decode store); paired pp/load ratios inherit this bias, likely flattering A which ran first in 3/5 rounds |
| H5 | HWM A 855-890k, B 500-535k KiB, diff 340-375k, ratio 1.63-1.76 | A 872,936, B 513,376 KiB; diff 359,560 KiB, ratio 1.7004 | held | RSS replicates s452 to <0.1%; load-invariant, quotable |
| H6 | load_s paired A/B 0.90-1.50, below s452 1.854 | 1.1605, rounds 0.79-1.67 | held on median | s452's 1.854 was mostly contention; orig-drop load cost is plausibly ~+16% paired, but H4 bias means even this is soft — quote as paired-under-contention, not quiet truth |
| H7 | A end rss within 0.97-1.03x B end | 513,896 vs 513,376 KiB = 1.001x | held | arena drop real; peak-only RSS cost |

## Gate + recommendation

Quiet gate FAILED [VM t1] (load_before max 3.81 > 2.0):
absolutes not quotable. What this run does add over s452,
paired-only: pp A/B 1.1515 (vs s452 1.1229), load_s A/B
1.1605 (vs s452 contended 1.854 — the arena load penalty is
far smaller than s452 suggested), RSS diff 359,560 KiB /
ratio 1.7004 (exact replicate), gen_sha unchanged.
Decode paired 1.33 flags residual differential steal, so
treat pp/load paired medians as upper-biased for A.

Recommendation unchanged from s452: `repack` memory-
constrained default (513,376 KiB peak), `orig-drop` where
~351 MiB extra peak headroom exists for ~+12-15% prefill
[VM t1 paired]. Parked: a genuinely quiet absolutes rerun
(load_before <=2.0 sustained, ideally start <1.0 with no
parallel wave) — two attempts (s452, s458) both ramped
mid-run, so schedule it in a known-idle window or accept
paired-only evidence.

Files: run.py, run.log, build.log, summary.txt,
results.json, run_t1_*.txt (raw, command first line).
