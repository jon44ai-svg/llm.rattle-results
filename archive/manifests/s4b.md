# Archive S4b manifest — engine-v18 variants + pre-v2 (kanban s666)

Base commit: `cd5cb7f`. Scope: 14 `engine-v18-*` + 7 non-versioned
`engine-*` minus keep-list/archived. v15/v17/v19/v20 untouched.

Moved to `archive/<dir>` (flat mirror, byte-identical):
**20 dirs, 426 files, 163,171 lines**.

Dropped: `engine-synth` — CI-live f64 oracle (ci.yml builds
`engine-synth/engine.rt`, runs `engine-synth/check.py`).
Keep-listed in `tools/archive_keep.json` in this PR.

Live readers pointer-updated (mechanical, tests pass): v19
transform STAGES/path joins -> `archive/engine-v18-*`
(check_transforms mirrors `archive/`), notebook candidate spec
dirs, bench-perplexity corpus_gate/run.sh, profile bench/transform,
tools/check_threadpool_audit.py, live docs path strings.
Provenance comments, kanban history, archived content untouched;
historical mentions resolve by prepending `archive/`. Archived
v18 transforms' standalone `../engine-v17` path no longer resolves
in place; they still run as v19 stages (paths overridden).

Blockers: CI refs engine-synth only (dropped), open kanban rows 0,
sys.path live readers 0. CodeGraph (telemetry off, rattle plugin):
48 .py in moved dirs, 0 external dependents; dynamic exec
stage-loading is graph-invisible, covered by grep+check_transforms.

| dir | files | lines | verdict |
|---|---:|---:|---|
| engine-intdot | 21 | 3420 | moved |
| engine-prefill | 20 | 3931 | moved |
| engine-real | 39 | 9793 | moved |
| engine-repack | 22 | 5396 | moved |
| engine-threaded | 37 | 7429 | moved |
| engine-threaded2 | 76 | 18981 | moved |
| engine-v18-argmax | 23 | 10362 | moved |
| engine-v18-fusedgateup | 19 | 9703 | moved |
| engine-v18-fusedrope | 27 | 10037 | moved |
| engine-v18-fusedswiglu | 22 | 8455 | moved |
| engine-v18-ggufstrict | 8 | 6832 | moved |
| engine-v18-guards | 10 | 7162 | moved |
| engine-v18-i16fix | 11 | 6970 | moved |
| engine-v18-kvf16 | 15 | 7993 | moved |
| engine-v18-kvflag | 8 | 7892 | moved |
| engine-v18-parload | 9 | 7197 | moved |
| engine-v18-parload2 | 9 | 7556 | moved |
| engine-v18-ppl | 6 | 6653 | moved |
| engine-v18-simdquant | 22 | 8652 | moved |
| engine-v18-topk | 22 | 8757 | moved |
| engine-synth | 6 | 0 | dropped |
