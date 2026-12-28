# Docs bench method audit (s548)

Row s548 "Docs bench method audit" (group Refill 2026-12-28: docs).
Disjoint dir `docs-bench-method-audit-s548/` only; no kanban/STATUS/
shipped-engine/notebook edits from this worker, no download, no VNNI,
no promotion. Jon go-ahead overnight 2026-12-28.

## Why / scope

CLAUDE rules 8/11/12 + Jon's bench-hygiene corrections (2026-12-27,
s164-s166: same-machine only, one pinned reference, gates from the
reference's own measured spread, procedures actually runnable) are
the method. This audit measures how often the repo's own experiment
write-ups actually carry that method, so the gaps become a checklist
instead of re-learned lessons. It is a docs audit, not a new bench:
no speed number is produced or re-quoted as current here.

Corpus (pre-registered): every top-level directory in this repo with
a `README.md` whose text mentions a speed unit (`tok/s`, `Gelem/s`,
`GB/s`, `ms/token`, `ns/elem`) — i.e. write-ups that make a speed
claim. `audit.py` scans them (stdlib only, deterministic, no network)
and reports presence rates for method markers. Presence in text is a
proxy: a marker can be present but wrong, and absent-but-done in a
script; the audit therefore also spot-reads the fair-bench lineage
(bench-fair..bench-fair6) and the newest write-ups qualitatively.

Markers: `## Hypotheses`, `## Hypotheses checked`, machine+thread
label (`[VM t1]`-style bracket), `loadavg`/load note, paired/
interleaved rounds, median, A/A (same-arm repeat/spread gate),
exactness gate (`bit-identical`/`gen_sha`/`exact`), pinned reference
(ggml build id / sha), warmup mention, reps/rounds count, runnable
artifact in dir (`*.py`/`*.sh`/`*.rattle` script), raw results in dir
(`results*`/`run*.txt`/`summary*`).

## Hypotheses

Written and committed before `audit.py` ran (CLAUDE rule 12). Rates
are over the corpus defined above; [repo docs, no machine label —
counts, not speeds].

- H1 (rule-12 compliance is late): <50% of corpus READMEs have both
  `## Hypotheses` and `## Hypotheses checked`. Why: rule 12 dates
  to 2026-12-27 and most bench/perf dirs predate it; compliance
  should be a recent-wave property, not a repo property.
- H2 (started implies finished): of READMEs with `## Hypotheses`,
  >=80% also have `## Hypotheses checked`. Why: waves since rule 12
  gate row-done on the checked section; an unchecked Before section
  should be rare (in-flight rows only).
- H3 (labels strong, load weak): >=70% carry a bracketed
  machine+thread label, but <40% mention loadavg/load. Why: labels
  were enforced from the first fair bench; load/steal only became a
  quoted caveat after the 2026-12-27 "we were not ahead" correction.
- H4 (paired/median partial): paired-or-interleaved mentioned in
  <60% and median in <60%. Why: early benches quoted single/best
  runs; paired interleaved medians are the fair5/fair6-era method.
- H5 (exactness is the strong gate): >=50% mention an exactness
  gate (bit-identical/gen_sha/exact). Why: gen_sha/Paris identity
  gates predate rule 12 and were the promotion currency all along.
- H6 (A/A spread is the missing gate): <15% mention A/A or a
  same-arm spread/noise gate. Why: s164-s166's "gates from the
  reference's own measured spread" was a correction, implying it
  was not standard practice before; few dirs will have adopted it.
- H7 (artifacts beat prose): >=60% of corpus dirs contain a runnable
  script and >=50% contain raw results/summary files. Why: this
  repo's convention is dir-per-experiment with run.py + results;
  reproducibility should be stronger than prose method markers.
- H8 (fair lineage converges): bench-fair6 (newest fair bench)
  carries every marker except possibly A/A, and marker count is
  non-decreasing bench-fair -> bench-fair6. Why: each fair round
  was a method correction (Latin-square, paired ratios, load caveat
  in fair6); if the lineage does not converge, the method is not
  actually accumulating.

## Findings (audit.py, run.txt, results.json)

Corpus n=134 speed-claim READMEs. Presence rates: hypotheses 52.2%,
hypotheses-checked 52.2%, machine+thread label 95.5%, load note
89.6%, paired/interleaved 88.8%, median 81.3%, A/A spread 22.4%,
exactness gate 95.5%, pinned reference 77.6%, warmup 15.7%,
reps/rounds 67.2%, runnable script in dir 98.5%, raw results 82.8%.
Post-rule-12 subset (has Hypotheses, n=70): label 98.6%, paired
95.7%, median 91.4%, exactness 98.6%, load 91.4%, A/A 35.7%,
pinned 77.1%, reps 67.1%, warmup 10.0%.

Method gaps, ranked: (1) warmup is almost never stated (15.7%
overall, 10.0% post-rule-12; absent even in bench-fair6 — a reader
cannot tell whether first-touch/page-in is inside the timed region
or handled by the harness); (2) A/A same-arm spread gate is still a
minority (22.4% / 35.7% post) despite s164-s166 — most gates are
still not derived from the reference's own measured spread;
(3) reps/rounds unstated in a third of write-ups (67.2%);
(4) pinned reference absent in 22.4%; (5) raw results absent in
17.2%. Six dirs lack a machine+thread label (engine-real,
moe-cache-sim-s538, perf-intdot, perf-prefill, qa-bench,
transformer-s1) and six lack an exactness mention (perf-dispatch,
perf-madvise, perf-prefetch, perf-thread-overhead, profile,
qa-qwen35-s108) — old dirs, but their numbers are still quotable
by accident; treat unlabelled numbers as non-quotable.

Fair lineage marker count (of 11): bench-fair..fair5 = 8 each
(missing hypotheses, hypotheses-checked, A/A), bench-fair6 = 9
(missing A/A, warmup). The lineage was method-strong from fair1
(loadavg/steal caveat already there) and only rule-12 sections
were added; A/A and warmup never entered the fair method.

Caveats: presence-in-README is a proxy, not correctness; READMEs
are edited retrospectively, so rates overstate method-at-run-time
for old dirs; load/paired regexes are broad (`quiet|contended`,
`paired`) and count mentions, not interleaved design; corpus only
covers READMEs with a speed unit. One audit bug was caught and
fixed before quoting: strict `## Hypotheses$` missed
`## Hypotheses (written before runs, rule 12)` headings (15 dirs),
undercounting compliance 41.0% -> 52.2%.

Recommended checklist addition for future bench rows (not applied
to CLAUDE.md from this disjoint worker): state warmup handling,
A/A spread + gate derived from it, reps/rounds, pinned reference
id — the four markers below 80% post-rule-12.

## Hypotheses checked

| # | predicted | measured [repo docs] | verdict | changes |
|---|---|---|---|---|
| H1 | both sections <50% | 70/134 = 52.2% | failed | rule-12 adoption outran the guess; corpus is recent-wave-heavy, compliance is now majority |
| H2 | checked given hypotheses >=80% | 70/70 = 100% | held | no unchecked Before sections; row-done gate works |
| H3 | label >=70%, load <40% | label 95.5%, load 89.6% | half-failed | load/steal caveat was standard since bench-fair1, not a Dec-27 invention; drop that belief |
| H4 | paired <60%, median <60% | paired 88.8%, median 81.3% | failed | paired-median method is repo-standard, not fair-era novelty |
| H5 | exactness >=50% | 95.5% | held | identity/exactness gate is the strongest prose marker with labels |
| H6 | A/A <15% | 22.4% (35.7% post-rule-12) | failed | A/A adopted faster than expected but remains minority — still the main gate gap with warmup |
| H7 | script >=60%, raw >=50% | script 98.5%, raw 82.8% | held | reproducibility artifacts are near-universal; prose gaps, not artifact gaps |
| H8 | fair6 all-but-A/A; non-decreasing | fair6 9/11 missing A/A+warmup; 8,8,8,8,8,9 | half-failed | lineage flat-strong, not converging; warmup/A/A never entered fair method |

Net: bench method is much stronger than hypothesised on labels,
load, pairing, median and exactness (>=81% each); the real gaps
are warmup statement, A/A-derived gates, reps and pinning.
