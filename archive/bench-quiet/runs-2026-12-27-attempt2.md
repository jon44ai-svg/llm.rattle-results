# bench-quiet attempt 2 — 2026-12-27 (s227)

**Outcome: no quiet run. No bench numbers produced or quoted.**
The load gate passed transiently, sibling contention returned
during round 1, and the attempt was aborted mid-round-2 at the
25 min cap. Nothing here changes any candidate verdict; the
quiet paired re-bench is still owed.

## Attempt log [VM, Asia/Jerusalem]

- 17:14:58 IST start, loadavg1 **2.17**. Ran the harness as
  documented, all 10 candidates (incl. v19topk/v19kvf16/parload),
  7 rounds, pp128/gen128, `taskset -c 3` [VM t1]:
  `python3 bench-quiet/quiet_bench.py --wait 900`
  (15 min gate wait), wrapped in `timeout 1500`.
- Gate samples: 2.17, 2.25, then **1.49 ≤ 1.5 — passed** after
  ~60 s. All 10 candidates built (~2 min); simplify notes 0
  except v19kvf16's 1 known s149 note, as pinned.
- Round 1 completed all 10 runs but under returned contention:
  absolutes depressed ~4–15× vs the v17 baseline (pp 64.39 /
  dec 28.45 tok/s [VM t1]) — e.g. v17 itself pp 16.47 /
  dec 7.06, later candidates dec ~2 tok/s, `load_s` 5→21 s
  across the round. Diagnostic only, not quotable.
- Round 2 gate eventually passed again; fusedrope/argmax r2
  completed even slower (dec ~2 tok/s), simdquant r2 was
  killed by the 25 min cap at 17:39:58 IST (exit 124),
  loadavg1 5.29 at abort. No summary table was produced.
- Identity gates held on every completed run: `gen_sha`
  `6f9867799d6f` for all bit-identical candidates,
  `4a9dee8c4031` for v19kvf16 (12/12 completed runs).

## Why the gate was not enough

The gate checks loadavg1 only before each round. loadavg1 lags
a sibling wave spawning, and one round of 10 candidates takes
~12 min contended, so a transient dip below 1.5 admits a whole
round that then runs busy. Fixes worth doing before retry:
re-check the gate before every run (not just every round) and
abort the round if it trips; and/or require loadavg1 ≤ 1.5
sustained over several samples. Operationally, retry only when
no sibling workers are active — a momentary dip is not quiet.

## Status

- Quiet paired re-bench **still owed**, same command as s190:
  `python3 bench-quiet/quiet_bench.py --wait 3600` once siblings
  are done; paste the summary table here and into the adopting
  PR, label [VM t1]. Built binaries in `bench-quiet/bin/` and
  partial logs in `bench-quiet/runs/` (gitignored) can be reused.
