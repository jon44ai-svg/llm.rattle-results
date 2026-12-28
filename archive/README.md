# archive/

Landed or rejected experiment directories, moved here byte-identical with
`git mv <dir> archive/<dir>` (flat mirror, same name). Archive is not
delete: bench records, evidence files, and hash-pinned artifacts inside an
archived dir are the record backing past claims and are never stripped.

Why: the live tree had 302 top-level dirs at the 2026-12-28 audit pin,
~87% of lines archivable. A slim live tree cuts agent context, restores
CodeGraph reference resolution (duplicate names across engine forks timed
it out), and makes PRs reviewable. North star unchanged: Qwen faster than
ggml on comparable hardware, proofs never weakened.

## Find / resurrect

- Find: prepend `archive/` to the old path. Kanban history is not
  rewritten; old notes resolve by that one prepend.
- Resurrect: `git mv archive/<dir> <dir>` in a PR, with the reason in the
  kanban row that needs it live again.

## What never archives

The keep-list is a single reviewed source:
[tools/archive_keep.json](../tools/archive_keep.json) — shipped engine,
rollback, v17 anchor, CI-live bench/perf lanes, proof/proved surface,
shared loader/sampler/tokenizer/kernels/tools, notebooks, kanban, CI,
live docs. `colab-cache-manifest-s557` stays live until its
`validate_manifest.py` is folded into `tools/` and the audit-reported
loader dependency is re-verified (slice S5).

## How a slice moves dirs

One PR per slice (kanban rows s662–s669). Before moving anything, the
slice regenerates its manifest on current main with
[tools/archive_manifest.py](../tools/archive_manifest.py) and commits it
under `archive/manifests/`. The manifest is the review surface: per-dir
verdict (keep / archive-candidate / blocked), file/line counts, content
hash, and safety-check hits.

Safety check per dir (CLAUDE rule 13), all three:

1. Mention-scan: text files outside the dir (docs, CI, STATUS,
   notebooks, proof docs, code) naming the dir.
2. Kanban lookup: open rows naming the dir block the move.
3. `sys.path` grep plus CodeGraph dependents evidence
   (`CODEGRAPH_TELEMETRY=0` always). CodeGraph alone never suffices:
   it cannot see `.rt`, `.sh`, `.md`, kanban, or `sys.path` imports.

`blocked` means a check hit, not "never archive": a slice may move a
blocked dir after updating the pointers that mention it, naming every
such dir and every dropped dir in the PR body. Verification per slice:
content-hash multiset identical except paths, ≥99% git rename detection,
CI green, `tools/check_links.py` 0 broken, shipped engine diff empty.

Slices: S1 unreferenced set, S2 bench remainder, S3 perf remainder,
S4a–c engine generations, S5 long tail, S6 superseded docs families to
`docs/archive/`. Exact-dupe deletion, shipped-header trim, flag
demotion, and a shared harness are separate decisions, not archive work.
