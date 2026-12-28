# Archive S4c manifest — engine-v19 non-keep variants (kanban s667)

Base commit: `b0271f9`. Scope: 18 `engine-v19*` dirs minus keep
`engine-v19-kvauto` + `engine-v19-kvauto-decode2` minus archived.
v20 shipped / v17 / v15 / engine-synth untouched.

Moved to `archive/<dir>` (flat mirror, byte-identical):
**18 dirs, 209 files, 158,966 lines**. Dropped: none.

Live readers pointer-updated (mechanical, tests pass): bench.yml
dispatch v19 arm -> `archive/engine-v19/engine.rt`; kvauto
transform SRC -> `archive/engine-v19-shapepolicy/engine.rt`
(check_transforms 2/2 live: kvauto+decode2); notebook 35
candidate specs dir -> `archive/` (kvauto trio stays live,
check_notebook OK); tools/check_threadpool_audit.py,
audit-false-sharing-s491/audit.py, audit-i16-s488/audit.py;
live docs path strings. Provenance comments, kanban history,
archived content untouched; historical mentions resolve by
prepending `archive/`. Archived v19 transforms' standalone
sibling/`../engine-v17` paths no longer all resolve in place
(same as v18 S4b); lineage inputs remain readable under archive/.

Blockers: ci.yml refs in scope 0 (bench.yml dispatch only,
pointer-updated), open kanban rows 0, sys.path live readers 0.
CodeGraph (telemetry off, rattle plugin): 772 indexed, 69 files
in scope (45 py + 24 rt), 0 external dependent edges; dynamic
stage-loading is graph-invisible, covered by grep+check_transforms.

| dir | files | lines | verdict |
|---|---:|---:|---|
| engine-v19 | 32 | 9393 | moved |
| engine-v19-full | 10 | 7618 | moved |
| engine-v19-full-combine | 10 | 8586 | moved |
| engine-v19-full-combine-strict | 10 | 8830 | moved |
| engine-v19-full-kvflag | 10 | 8704 | moved |
| engine-v19-full-kvflag-parload2 | 10 | 8709 | moved |
| engine-v19-full-kvflag-parload2-strict | 7 | 8446 | moved |
| engine-v19-full-kvflag-score | 5 | 8014 | moved |
| engine-v19-guards | 10 | 7669 | moved |
| engine-v19-kvauto-q8transpose-s565 | 6 | 8366 | moved |
| engine-v19-kvauto-threaded | 44 | 19081 | moved |
| engine-v19-kvf16 | 7 | 7253 | moved |
| engine-v19-kvq8perdim | 10 | 9915 | moved |
| engine-v19-optstrict-kvguard | 7 | 8473 | moved |
| engine-v19-parload | 9 | 7293 | moved |
| engine-v19-ppl | 5 | 6975 | moved |
| engine-v19-shapepolicy | 7 | 8440 | moved |
| engine-v19-topk | 10 | 7201 | moved |
