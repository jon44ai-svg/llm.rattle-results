# Archive S4a manifest — engine v2–v16 history (kanban s665)

Base commit: `4143903`. Scope: top-level `engine-v{2..16}` = 15 dirs
(no variants in range), minus keep-list, minus already-archived.
v17/v18/v19/v20 and pre-v2 `engine-*` untouched (S4b/c).

Moved to `archive/<dir>` (flat mirror, byte-identical):
**14 dirs, 680 files, 171,677 lines**.

Dropped: `engine-v15` — live input to keep-listed engine-v17
(transform.py builds from `../engine-v15/engine.rt`, check.py reads
v15 logs, bench.py reads v15 binary). Keep-listed in
`tools/archive_keep.json` in this PR; archive only with v17 reader
updates.

Blocker classification (doc mentions do not block): CI/tools/
notebooks refs 0, open kanban rows 0 (excl. s665 claim), sys.path
live readers 0. CodeGraph v1.6.7 (local build incl. rattle .rt
plugin, CODEGRAPH_TELEMETRY=0, 772 files indexed): 63 indexed files
in moved dirs, 0 external live dependents. Other references are
engine provenance comments (v17–v20/threaded2/qa/tokenizer-fix,
untouched; resolve by prepending `archive/`) and future-slice
experiment dirs (profile2/qa-*/engine-threaded2) — historical.

Pointer edits: 5 live files, 18 path strings (README.md, docs/)
-> `archive/engine-v*/`. Kanban history and archived content
untouched.

| dir | files | lines | verdict |
|---|---:|---:|---|
| engine-v2 | 27 | 8435 | moved |
| engine-v3 | 23 | 6288 | moved |
| engine-v4 | 30 | 9877 | moved |
| engine-v5 | 36 | 13746 | moved |
| engine-v6 | 29 | 11448 | moved |
| engine-v7 | 32 | 11511 | moved |
| engine-v8 | 130 | 12032 | moved |
| engine-v9 | 29 | 10661 | moved |
| engine-v10 | 40 | 13901 | moved |
| engine-v11 | 37 | 13422 | moved |
| engine-v12 | 30 | 8855 | moved |
| engine-v13 | 66 | 16014 | moved |
| engine-v14 | 157 | 27590 | moved |
| engine-v16 | 14 | 7897 | moved |
| engine-v15 | 97 | 16110 | dropped (live v17 input) |
