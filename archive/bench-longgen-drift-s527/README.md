# bench-longgen-drift-s527 — sustained-load drift at fixed ctx (s527)

Question: does decode speed drift over minutes of sustained
generation (thermal/host throttling), separate from the ctx-growth
slowdown measured in s432 (`bench-longgen/`: step-ms 34.0 ->
123.7 ms over ctx 141->4237, attention-bound)?

Design (short): 12 back-to-back fresh-process repeats of the exact
s432 S3 arm — shipped `engine-v19-kvauto` binary
`/tmp/bench6/engine_v19kvauto`, Qwen3-0.6B Q4_K_M, raw enumeration
prompt 1..50 (prompt_len 141), `--gen 128 --kv f16 --prefill
repack --chunk 64`, `taskset -c 3` [VM t1]. Ctx trajectory is
identical every repeat, so any first->last trend is time/sustained-
load drift (or sibling steal), not ctx growth. No thermal sensor
or cpufreq is exposed in this VM (checked: no
`/sys/devices/system/cpu/cpu3/cpufreq/`, only cooling_device
entries), so "thermal" can only be proxied by this fixed-ctx
trend; loadavg + MemAvailable sampled before/after each repeat
are the steal control. Start gate: wait <=240 s for load1 < 3.0
and MemAvailable >= 700 MB, else run anyway and label.

Analysis: per-repeat decode/prefill tok/s; first-3 vs last-3
median ratio; least-squares slope (%/repeat); CV across repeats.

## Hypotheses

Written and committed before any s527 run:

- H1 exactness [VM t1]: all 12 repeats gen_sha ==
  `fdd7fe93de17` (s432 S3 pin), gen_n=128, rc=0. Why: greedy,
  identical inputs/numerics; drift must not change ids.
- H2 drift [VM t1]: last-3/first-3 median decode ratio within
  0.95-1.05, IF sampled load1 range across repeats <= 1.5;
  if load range > 1.5, H2 is inconclusive by predeclare (steal
  swamps a <=5% thermal signal, cf. s432 run-1 H3 failure).
  Why: shared EPYC host, 1 pinned vCPU of 88-core part, ~2 min
  sustained — host thermal throttling of one vCPU is unlikely
  to exceed noise; VM quota/steal is the likelier mover.
- H3 slope [VM t1]: |decode slope| <= 0.5%/repeat under the
  same load-stability condition as H2 (else inconclusive).
- H4 absolute [VM t1]: median decode 18-32 tok/s. Why: s432 S3
  28.74 tok/s at load~1; widened down for sibling contention
  (load1 was 10.02 while writing this, gate waits for <3).
- H5 prefill as steal control [VM t1]: prefill first-3->last-3
  ratio moves in the same direction as decode ratio if steal
  dominates; a decode-only trend with flat prefill would be
  the thermal-like signature. Reported either way, no pass
  line beyond direction agreement being noted.

## Hypotheses checked

Run: gate waited 140.4 s, started load1 2.83, then sibling
contention exploded (load1 sampled 1.73-15.25, range 13.52).
12 repeats took 1026.7 s wall total [VM t1] vs ~110 s expected
quiet. Evidence: results.json, run_00..11.txt.

| # | predicted [VM t1] | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 | all sha fdd7fe93de17, gen128, rc0 | 12/12 exact | held | exactness under contention |
| H2 | ratio 0.95-1.05 if load range <=1.5 | ratio 2.284, load range 13.52 | inconclusive (predeclared) | no thermal claim possible this window |
| H3 | slope <=0.5%/repeat if load stable | +9.86%/repeat, load unstable | inconclusive (predeclared) | trend is contention easing, not speedup |
| H4 | median decode 18-32 tok/s | 3.63 tok/s (1.50->6.77) | failed | steal ~8x worse than s432 S3 28.74; absolutes unquotable |
| H5 | prefill moves with decode if steal | prefill ratio 3.63, slope +10.39%/repeat, same direction/magnitude class as decode | held | confirms steal, not decode-specific thermal effect |

## Verdict (s527)

INCONCLUSIVE on thermal drift [VM t1]: no downward drift was
observed — fixed-ctx decode rose 2.43 -> 5.55 tok/s
(first-3 -> last-3 median) over 17.1 min sustained repeats —
but that is sibling contention easing (prefill control rose
3.63x in parallel, load1 range 13.52), so a <=5% thermal
effect is neither detected nor excluded. What does stand:
(1) exactness 12/12; (2) no thermal-like decode-only slowdown
signature; (3) this VM exposes no thermal/cpufreq sensor, and
at wave-level sibling load (load1 up to 15.25 on 4 vCPUs)
fixed-ctx repeat speed varies CV 37.9% — any future drift
rerun needs a quiet window (load1 < ~1.5 sustained, cf. s432
run2) or it will repeat this inconclusive result. Do not quote
the absolutes; s432 S3 28.74 tok/s remains the short-ctx number.
