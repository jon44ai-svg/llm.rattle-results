# Tools bench summary parser (s551)

Row s551 "Tools bench summary parser" (group Refill 2026-12-28: tools).
Disjoint dir `tools-bench-summary-s551/` only; no kanban/STATUS/
shipped-engine/notebook edits from this worker, no download, no VNNI,
no promotion. Jon go-ahead overnight 2026-12-28.

## Why / scope

Every bench dir ends in a hand-formatted `summary.txt`, and the dialect
drifts per wave: `[VM t1] A pp: vals=[...] median=...` (fair6),
`[t1] ggml pp: vals_by_round=[...] median=... best=... spread=...%`
(fair5), `[VM t1] shipped pp vals=[...]` with no colon (decode2),
`[VM E_t1] pp: vals=...` with the arm inside the label (s446),
`[VM paired] E/G_t1 pp: paired=[...]` ratio lines, bare
`prebuilt pp: vals=...` with no machine label at all (bench-fair),
and at least one `summary.txt` that is actually JSON (s531).
Quoting a number across waves therefore means re-reading prose and
trusting the stated median. This tool parses the dialects into
structured records (JSON / TSV), recomputes median / paired-median /
best / min from the raw vals, and flags any stated value that does
not recompute within rounding tolerance — so a transcription error
in a summary is caught mechanically instead of quoted. Unparsed
lines are reported, never silently dropped. It produces no new
speed number; it only checks arithmetic already in the repo
[repo files, no machine label — counts/ratios of stated values].

Corpus (pre-registered): all 33 `summary*.txt` files at depth <=2 in
this repo (found by `find . -maxdepth 2 -name 'summary*.txt'`).
Scope was set by eyeballing the fair lineage + decode2/pp512/s446/
longgen/loadmode/s503/s531 heads; the hypotheses below were written
and committed before the parser ran on the corpus (CLAUDE rule 12).

Deliverable: `parse.py` (stdlib only) + `test_parse.py` (unittest,
synthetic dialect fixtures + corpus smoke). CLI:
`python3 parse.py <file|dir>... [--json] [--tsv] [--strict]`;
exit 1 under `--strict` if any recomputation mismatch or unparsed
non-empty line; mismatches always printed to stderr.

## Hypotheses

- H1 (coverage): >=75% of non-empty corpus lines classify as
  arm-metric / ratio / meta (gen_sha, load, steal) / JSON, i.e.
  <=25% unparsed. Why: most summaries are fair-bench descendants
  with the vals/median shape; profile/kernel tables are the
  expected residue.
- H2 (stated medians are honest): zero recomputation mismatches
  beyond rounding tolerance (half a unit of the stated precision,
  min 0.005 abs / 0.1% rel) for median and paired_median across the
  corpus. Why: summaries are script-generated, not hand-typed; a
  mismatch would mean a hand edit or a generator bug — either is a
  finding worth a row.
- H3 (dialect count): >=5 distinct surface dialects are needed
  (label+colon, label no-colon, vals_by_round+best/min/spread,
  arm-in-label, bare no-label, JSON). Why: each wave copied the
  previous summary printer and tweaked it; no single regex covers
  the corpus.
- H4 (ratio lines recompute too): every ratio line carrying both
  `paired=[...]` and `paired_median=` recomputes within tolerance,
  and >=80% of ratio lines carry the paired array (not just a
  median_ratio). Why: paired-by-round is the fair method since
  fair5; a bare median_ratio is the older, weaker form.
- H5 (unparsed is concentrated): the top-3 files by unparsed-line
  count hold >=50% of all unparsed lines. Why: residue should be
  whole alien formats (profile tables, JSON-in-txt, longgen
  key=value), not a uniform sprinkle — if uniform, the grammar is
  wrong, not the corpus.
- H6 (labels mostly present): >=80% of arm-metric records carry a
  bracketed machine/thread label. Why: bench hygiene (rule 8/11)
  made `[VM t1]`-style labels standard; only the earliest fair
  bench should be bare.

## Findings (parse.py, run.txt, results.json)

Corpus: 33 files, 960 non-empty lines, 695 records (the JSON summary
collapses to 1 record; ctx lines yield 2). 465 recomputation checks
(median / paired-median / mean / best / min / spread / ratio-vs-arm-
medians / paired-elementwise), **0 failures**. Fair lineage +
decode2 (7 files, 106 records): 0 unparsed. Two parser bugs were
found and fixed against the corpus, each now a regression test:
cross-check arm lookup must be label-aware (bench-fair4 repeats arm
names under `[t1]` and `[t2]`), and ratio `median=` means the paired
median when no `paired_median=` is present (bench-s496) but the
median-ratio when both appear (bench-fair6) — the same key, two
meanings, disambiguated only by context. One more dialect surfaced
in the residue and was added: `paired A/B metric=[...] median=`
(s470, and `ctx=N paired f16/f32 tg=[...]` in s503).

Usage for future waves: `python3 tools-bench-summary-s551/parse.py
<bench-dir> --strict` as a post-bench gate (exit 1 on mismatch or
unparsed), `--json`/`--tsv` to quote numbers without re-reading
prose. Profile/kernel table summaries (profile, profile2,
perf-logits, kernel-q4-roofline) remain unparsed by design — they
are tables, not vals/median lines; parsing them is a separate row
if ever needed.

## Hypotheses checked

- H1 coverage >=75%: **failed** — 69.7% of non-empty lines
  classified (291/960 unparsed). The fair-bench core is fully
  covered (0 unparsed in fair..fair6+decode2); the miss is whole
  alien formats (profile tables alone = 165 lines), so the grammar
  is right for its target and the corpus is broader than predicted.
  Belief updated: "summary.txt" in this repo means at least three
  genres (fair-bench, profile table, prose/ppl), not one.
- H2 zero median mismatches: **held** — 465 checks, 0 failures
  beyond rounding tolerance. Summaries are script-generated and
  internally consistent; the tool's value is quoting/gating, not
  catching existing errors. (The 8 initial "mismatches" were the
  two parser bugs above, not corpus errors.)
- H3 >=5 dialects: **held** — 12 dialect tags needed
  (label-colon, vals_by_round, no-colon, arm-in-label, bare,
  ctx-kv, kv-run, series, ratio-paired, ratio-median-only, meta,
  json).
- H4 ratio recompute + >=80% paired: **held** — 108/118 ratio
  records (91.5%) carry the paired array; all paired-medians and
  cross-checked median-ratios recompute. The 10 median-only ratios
  are the older fair4/fair5 `v12orig/v12rep`-style secondary lines.
- H5 unparsed concentrated: **held** — top-3 files
  (profile2 125, profile 40, perf-logits 38) hold 69.8% of
  unparsed lines.
- H6 >=80% labelled: **held** — 163/183 arm-metric records (89.1%)
  carry a bracketed label; the 20 bare ones are bench-fair (the
  first fair bench) and kin.
