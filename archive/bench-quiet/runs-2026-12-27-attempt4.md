# bench-quiet attempt 4 — 2026-12-27 (s259)

**Outcome: no quiet run. No bench numbers produced or quoted.**
Fourth honest no-run (s190, s227, s250, s259). No sibling
workers were active, but background load on the VM stayed at
the gate boundary; the s242 per-run recheck aborted round 1
and discarded the numbers, as designed. The quiet paired
re-bench is still owed; nothing here changes any candidate
verdict.

## Attempt log [VM, Asia/Jerusalem]

- 18:41:08 IST start, loadavg1 **1.37**. Command:
  `python3 bench-quiet/quiet_bench.py --candidates
  v17,v19topk,fullkvf32,fullkvf16 --rounds 7 --wait 600`
  (10 min gate wait, sustained 60 s default), wrapped in
  `timeout 1500`.
- Admission: two sustain-window resets (loadavg1 1.51,
  1.56), then passed at **1.25 sustained 60 s**. All 4
  candidates built.
- Round-1 re-admission: one reset (1.60), then passed at
  **1.18 sustained 60 s**.
- Round 1, first run (v17): post-run recheck saw loadavg1
  **1.56 > 1.5** and aborted, exit 3, no summary, numbers
  discarded, ending 18:51:06 IST (loadavg1 1.56).

## Status

- Quiet paired re-bench **still owed**, same command with
  `--wait 3600` when the VM is genuinely idle (loadavg1
  comfortably below 1.5, not hovering at it — boundary load
  passes admission, then trips the per-run recheck);
  paste the summary table here and into the adopting PR,
  label [VM t1]. Built binaries in `bench-quiet/bin/`
  (gitignored) can be reused.
