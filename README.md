# llm.rattle-results

Bench/perf evidence archive for [llm.rattle](https://github.com/jon44ai-svg/llm.rattle),
extracted 2026-12-31 (phase 5 of the hybrid bench-harness plan).

## Why this repo exists

`archive/` had grown to 277 dirs / 4,328 files / 54.8 MB — 82% of llm.rattle's
tracked files. Clone bytes weren't the pain; checkout, search, and agent context
were (e.g. `grep -r -l gen_sha`: 928 files / 3.23 s before the move, 357 / 0.97 s
after; tracked files 5,421 → 1,546). Evidence stays reachable here at identical
paths, so every old `archive/<dir>` reference resolves by swapping the repo.

Move map and keep-set reasons:
[llm.rattle `archive/INDEX.md`](https://github.com/jon44ai-svg/llm.rattle/blob/main/archive/INDEX.md)
and
[`docs/BENCH-ARCHIVE-MOVE-PHASE5.md`](https://github.com/jon44ai-svg/llm.rattle/blob/main/docs/BENCH-ARCHIVE-MOVE-PHASE5.md).

## Layout

- `archive/<dir>` — identical paths to llm.rattle before the move.
- This repo holds the full 277-dir archive snapshot as moved. 257 dirs live
  only here; 20 keep dirs also remain in llm.rattle because CI/manifests/tests
  read them live (e.g. `archive/engine-v19`, the fair6 B arm).

## Using it

One dir, without cloning everything:

```sh
git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/jon44ai-svg/llm.rattle-results.git
cd llm.rattle-results
git sparse-checkout set archive/<dir>
```

llm.rattle's notebook resolves moved candidate/micro-bench dirs via a lazy
clone of this repo (`archive_path`, candidates off by default). To resurrect a
dir in llm.rattle: copy `archive/<dir>` back in a PR naming the kanban row
that needs it live. Cite evidence by path + commit SHA.

## Provenance and integrity

21-commit filtered history preserving original authors and messages. Before
anything was removed from llm.rattle, the remote tree was verified against
the local manifest: **4,328/4,328 files path+mode+size+blob-sha equal, 0
missing/extra/diff**, with content sha256 spot-checks including the 3 largest
files. Removal landed in
[llm.rattle PR #448](https://github.com/jon44ai-svg/llm.rattle/pull/448).

## Rules

- **Evidence is append-only/immutable.** Don't edit historical results; a
  corrected number gets a new record that retires the old claim explicitly.
- New bench evidence is produced in llm.rattle via `bench/harness/`
  (`bench-result/1`); bulk archival moves land here periodically.
- Every number is labelled machine + host CPU + threads (e.g.
  `[VM EPYC-9D64 t1]`). Ratios across a host change are cross-machine ratios —
  never compare them. Harness docs:
  [llm.rattle `bench/harness/`](https://github.com/jon44ai-svg/llm.rattle/tree/main/bench/harness),
  published as bench-harness 1.0.0 in
  [agent-tools](https://github.com/jon44ai-svg/agent-tools).

## Licence

llm.rattle has no licence file; neither does this repo. All rights reserved
by default — ask before reusing.
