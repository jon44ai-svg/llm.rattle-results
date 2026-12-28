# Tools hypotheses checker (s552)

Row s552 "Tools hypotheses checker script" (group Refill 2026-12-28:
tools). Disjoint dir `tools-hypotheses-checker-s552/` only; no
kanban/STATUS/shipped-engine/notebook edits from this worker, no
download, no VNNI, no promotion. Jon go-ahead overnight 2026-12-28.

## Why / scope

CLAUDE rule 12 (Jon 2026-12-27, reinforced 2026-12-28 00:45 IST):
every experiment states `## Hypotheses` before it runs and
`## Hypotheses checked` after; a row is not done until the checked
section is filled in. Until now that gate is human-read only, and
s548 showed a strict `## Hypotheses$` grep undercounts compliance
(headings like `## Hypotheses (written before runs, rule 12)`).
`check_hypotheses.py` (stdlib only, deterministic, no network) is
the mechanical gate a worker/CI can run on a write-up before
marking a row done.

Checks per Markdown file:

- presence of a Before heading (`## Hypotheses`, suffix allowed,
  e.g. `(written before runs, rule 12)`) and a Checked heading
  (`## Hypotheses checked`, suffix allowed); headings inside fenced
  code blocks do not count;
- order (first section Before, last section Checked; multi-round
  write-ups may repeat the pair — addendum/retry/rerun headings
  like `## Addendum hypotheses` count), non-empty sections;
- H-id coverage: `H<n>` ids named in Before must each appear in
  Checked, and Checked must not invent ids Before never named
  (only judged when Before uses H-ids at all);
- Checked carries a verdict word (held / failed / inconclusive /
  half-… / partial / confirmed / refuted).

Severity design: started-but-unchecked (`missing-checked`),
checked-without-before (`missing-before`), out-of-order, duplicate,
empty and H-id mismatches are errors (exit 1). A file with neither
section is legacy/pre-rule-12: a warning by default so a whole-repo
scan stays usable, an error under `--require-both` (the mode for a
new experiment dir / row-done gate). `--strict` also fails on
warnings; `--json` emits machine-readable results.

Usage:

```
python3 check_hypotheses.py <dir-or-file> [...] [--require-both] [--strict] [--json]
python3 check_hypotheses.py ..            # whole repo, legacy = warning
python3 check_hypotheses.py ../bench-fair6 --require-both
python3 -m unittest test_check_hypotheses -v
```

Directory arguments scan `*/README.md` one level down plus a
`README.md` in the directory itself (the repo's dir-per-experiment
layout); file arguments are checked as given.

## Hypotheses

Written and committed before `check_hypotheses.py` ran on the repo
(CLAUDE rule 12). Corpus: the 241 top-level `*/README.md` files in
this repo [repo docs, no machine label — counts, not speeds].

- H1 (started implies finished, repo-wide): 0 files are
  `missing-checked` and 0 are `missing-before`. Why: s548 found
  70/70 speed-claim write-ups with Hypotheses also had Checked;
  the row-done gate should hold outside the speed corpus too.
- H2 (compliance is a minority repo-wide): 40–60% of the 241
  READMEs have both sections. Why: strict-heading grep found 132
  files with each heading, but that grep was recursive (includes
  nested READMEs) and s548's variant-aware rate on speed write-ups
  was 52.2%; the top-level corpus also holds pre-rule-12 dirs.
- H3 (heading variants matter): variant-aware matching finds
  >=10 more Before sections than strict `## Hypotheses$` on the
  same corpus. Why: s548 counted 15 such dirs in the speed corpus
  alone.
- H4 (H-id discipline is the weak spot): >=5 both-section files
  have an H-id coverage error or no verdict word. Why: presence of
  sections is gated by row-done, but per-hypothesis coverage is
  only human-read; some checked sections summarise in prose
  without naming every H-id.
- H5 (no structural breakage): 0 duplicate-heading, 0
  out-of-order and 0 empty-section errors. Why: sections are
  appended in order by the same template every wave; structural
  errors would imply hand-mangled write-ups.
- H6 (checker is exact on fixtures): the unit tests cover
  variant headings, fenced-code headings, order, duplicates,
  empty sections, H-id mismatch both ways, legacy vs
  `--require-both`, and exit codes, and all pass. Why: a gate
  that false-positives on the repo's own heading variants (H3)
  would be ignored within one wave.

## Findings (check_hypotheses.py, run.txt, results.json)

Corpus run: `python3 check_hypotheses.py .. --exclude
tools-hypotheses-checker-s552 --exclude ../README.md` over the 241
pre-existing top-level `*/README.md` files [repo docs]: **127 with
both sections (52.7%), 113 missing-both (legacy warnings), 1 error,
exit 1.** The single error is genuine:
`perf-regime-dispatch-s417/README.md: missing-checked` — its
checked table covers H8-H10, but the amendment/probe `## Hypotheses`
sections defining H8-H10 sit after the checked section with no
second checked section after them, so a reader cannot tell the
amendment was ever checked. Fix is moving those two sections (or
adding a checked section) in that dir; not done here (disjoint).

The checker needed three convention fixes driven by the corpus
before its output was quotable — v1 reported 37 errors, of which
36 were checker false positives: (1) multi-round write-ups repeat
the Hypotheses/Checked pair (13 duplicate-before, 4
duplicate-checked in v1; addendum/retry/rerun/amendment rounds are
legitimate, incl. `## Addendum hypotheses` prefix headings);
(2) `H1024`/`H128` are tensor shapes and `s528 H10` is a
cross-reference, not this file's hypotheses — ids are now H1-H99
named as bullet/table row/line-start or with a verdict word;
(3) coverage is also written as ranges and slash pairs (`H1-H8`,
`H4/H5`). After those fixes: 0 H-id coverage errors, 0
no-verdict-word warnings, 0 empty sections, 0 missing-before in
the whole corpus. 24 unit tests cover the fixtures incl. each
convention above; single-dir gate verified on `../bench-fair6
--require-both` (exit 0).

Recommended use (not applied to CI/CLAUDE from this disjoint
worker): row-done gate = `check_hypotheses.py <dir> --require-both`;
whole-repo audit = default mode (legacy dirs warn, started-but-
unchecked errors). Presence/coverage is mechanical only — it
cannot tell whether Before was really written before the run
(git history can) or whether a verdict is honest.

## Hypotheses checked

| # | predicted | measured [repo docs] | verdict | changes |
|---|---|---|---|---|
| H1 | 0 missing-checked, 0 missing-before | 1 missing-checked (perf-regime-dispatch-s417), 0 missing-before | half-failed | row-done gate nearly perfect; one restructured write-up slipped it — exactly what this checker now catches |
| H2 | both sections 40-60% of 241 | 127/241 = 52.7% | held | rule-12 compliance is majority but legacy dirs are 113/241; whole-repo scans must warn, not fail, on missing-both |
| H3 | variant-aware finds >=10 more Before than strict `## Hypotheses$` | 128 vs 110 strict = +18 | held | strict grep undercounts by 14%; never audit rule 12 with a strict heading grep |
| H4 | >=5 both-section files with H-id/no-verdict problems | 0 | failed | per-hypothesis coverage discipline is strong; v1's apparent violations were checker false positives (shapes, cross-refs, ranges) |
| H5 | 0 duplicate/out-of-order/empty | 13+4 repeated sections (legit multi-round), 0 empty, 1 trailing-unchecked | half-failed | repeats are a convention (addendum/retry), not breakage; checker models pairs, not singletons |
| H6 | fixture tests all pass | 24/24 pass | held | but only after 3 corpus-driven convention fixes; fixtures alone would have shipped a 36-false-positive gate |
