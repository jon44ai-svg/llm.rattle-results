Delta vs audit pin `4164e29` (S1 candidate list = 35 unreferenced dirs
excl. `colab-cache-manifest-s557`, ~163,900 lines):

- All 35 audit S1 dirs are still archive-candidates. None dropped.
- One addition: `vnni-prefill` (9 files, 673 lines), created after the
  pin by the still-open s416 VNNI lane. It has no safety-check hits only
  because no open row names it exactly. Exclude it from S1 until the
  s416 owner / Jon calls it landed or rejected; the generator cannot
  know lane ownership.
- Candidate total here: 36 dirs, 715 files, 164,553 lines (newline
  count; audit line counting differs by ~20 lines on the same set).
- Top-level dirs at base: 305 (302 at pin; archive/ itself now counts,
  plus post-pin additions). Verdicts: keep 31, archive-candidate 36,
  blocked 238.
- Mention-scan excludes raw `.kanban/` history by design: historical
  mentions resolve by prepending `archive/` (rule 13); only open kanban
  rows block (check 2). Counting superseded kanban lines would block
  14 of the audit's 35 on history alone.
- `colab-cache-manifest-s557` verdict is keep (keep-list): the audit
  reported `validate_manifest.py` dependents in two loader checks; at
  this base no exact-name reference exists outside the dir, so S5 must
  re-verify before folding it into `tools/`.
- check_links baseline at base: 411 md files, 79 relative links,
  0 broken (before S0 files; re-run in PR verification).
- CodeGraph evidence input not supplied for this dry-run: candidates
  rest on checks 1-3 minus CodeGraph dependents. S1 must supply it
  (CODEGRAPH_TELEMETRY=0) before moving anything.
