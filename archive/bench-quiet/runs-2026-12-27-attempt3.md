# bench-quiet attempt 3 — 2026-12-27 (s250)

**Outcome: no quiet run. No bench numbers produced or quoted.**
Third honest no-run (s190, s227, s250). The s242 sustained
gate + per-run recheck worked as designed: contention
returning mid-round aborted the run and discarded the numbers
instead of admitting a contended round (s227's failure mode).
The quiet paired re-bench is still owed; nothing here changes
any candidate verdict.

## What changed in the harness (s250)

`fullkvf32` / `fullkvf16` candidates added — the
promotion-shaped `engine-v19-full-kvflag` in both `--kv`
modes, `--load-threads 1` so pp/dec stay a clean [VM t1]
claim and `load_s` prices the parload t1 path. Expected
gen_sha `6f9867799d6f` (f32, bit-identical) /
`4a9dee8c4031` (f16, numerics changed), simplify allowance 1
(known s149 note). `--selftest` PASS incl. new pins.

## Attempt log [VM, Asia/Jerusalem]

- 18:03:03 IST start, loadavg1 **9.65** (sibling waves
  active). Command:
  `python3 bench-quiet/quiet_bench.py --candidates
  v17,v19topk,fullkvf32,fullkvf16 --rounds 7 --wait 600`
  (10 min gate wait, sustained 60 s default), wrapped in
  `timeout 1500`.
- Admission gate passed: loadavg1 **1.31 ≤ 1.5 sustained
  60 s**. All 4 candidates built; simplify notes 0/0/1/1
  (v17/v19topk/fullkvf32/fullkvf16) as pinned.
- Round-1 re-admission: one sustain-window reset
  (loadavg1 2.08), then passed at **0.66 sustained 60 s**.
- Round 1, first run (v17): sibling contention returned
  during the run; post-run recheck saw loadavg1 **7.43 >
  1.5** and aborted, exit 3, no summary, numbers discarded
  at 18:17:43 IST. The one completed run's absolutes were
  depressed ~6–11× vs the v17 baseline — diagnostic only,
  not quotable, not recorded here as a result.

## Status

- Quiet paired re-bench **still owed**, now directly
  runnable for the adoption candidate:
  `python3 bench-quiet/quiet_bench.py --candidates
  v17,v19topk,fullkvf32,fullkvf16 --rounds 7 --wait 3600`
  once no sibling workers are active; paste the summary
  table here and into the adopting PR, label [VM t1].
  Built binaries in `bench-quiet/bin/` (gitignored) can be
  reused. A momentary dip is not quiet — attempts 1–3 all
  failed on sibling waves, not on the harness.
