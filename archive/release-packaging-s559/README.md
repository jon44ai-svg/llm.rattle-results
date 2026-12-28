# s559 — Release candidate packaging audit

Scope (disjoint, audit-only, own dir): can the shipped engine
(`engine-v19-kvauto`, s428) and the unpromoted candidate
(`engine-v19-kvauto-decode2`, s457) be packaged as a release a
third party can build, verify, and identify — pointers, version
identity, checksums, build reproducibility, licence, CI/release
automation, artifact hygiene. No promotion, no code/doc changes
outside this dir; fixes proposed, not applied.

## Hypotheses

Written 2026-12-28 before scanning (CLAUDE rule 12).

- H1: Every shipped-engine pointer (README, STATUS, notebook
  ENGINE_DIR, CI) names the same dir `engine-v19-kvauto` and the
  same default gen_sha `6f9867799d6f`. Why: s428 promotion + rule
  11; but many docs, overnight edits — expect at most stale
  candidate-era pointers in historical docs, none in live ones.
- H2: No automated release packaging exists: no release workflow,
  no tag convention in repo, no checksum manifest for a tarball/
  binary. Why: releases so far were GitHub-release assets made by
  hand (compiler+GGUF for Claude); CI is build/test only.
- H3: The shipped dir is self-contained for rebuild except two
  external pins (rattle compiler, GGUF model), both sha256-pinned
  somewhere in-repo. Why: transform-stack dirs anchor-assert
  inputs; compiler pin is in CI, model pin in notebook/docs.
- H4: >=1 packaging blocker of the "works on this VM" class:
  absolute ~/workspace paths, /tmp outputs, or unpinned tool
  versions in the shipped dir's build/check scripts. Why: build.sh
  files were written for the VM bench loop, not distribution.
- H5: Licence/attribution for a public package is missing or
  ambiguous in-repo (no LICENSE at root). Why: research repo;
  ggml/llama.cpp/Qwen attributions live in docs, if anywhere.
- H6: Artifact hygiene is clean: no binaries/models/caches tracked
  in git, .gitignore covers build outputs. Why: .gitignore exists
  and prior audits (s558) found pinning culture strong.

Pass/fail per hypothesis is the count/consistency above; method:
grep pointers + read build/check scripts + git ls-files audit.

## Findings (2026-12-28, branch quill/s559 @ ac6814f hypotheses)

Verdict: **identifiable and rebuildable by an insider; not yet a
third-party release package.** Identity/pinning layer is strong;
distribution layer (licence, standalone build, release automation,
version surface) is absent. Nothing promoted.

### Clean / strong
- Pointers consistent: README (shipped line, run section, layout),
  STATUS.md, notebook `ENGINE_DIR = "engine-v19-kvauto"`,
  notebooks/README, CI unproved job all name `engine-v19-kvauto`;
  gen_sha `6f9867799d6f` in STATUS/notebook/notebooks-README/
  RELEASE doc. No live pointer to v17/combine-strict as shipped
  (those survive only as labelled history/rollback).
- External pins both sha256'd in-repo: compiler commit
  `01736db1…` + `COMPILER_SHA256 42eebc14…` verified in CI before
  use; model `Qwen3-0.6B-Q4_K_M.gguf` 396,705,472 B sha256
  `ac2d9771…d524a` in README run section.
- Shipped `engine.rt` sha256 `544fb7df…13e4` is cited as the base
  pin across bench READMEs (bench-pp512, s464, s473, s497, s501),
  so the shipped source identity is checkable today.
- Artifact hygiene: 3,962 tracked files, zero tracked
  `.gguf/.bin/.so/.a/.o/.zip/.tar/.gz/.pyc`; largest tracked files
  are results JSON/raw text (~1.5 MB), then `engine.rt` sources.
- Honesty surface package-ready: README states unproved build,
  proved crates separate, flags/defaults, guard behaviour,
  RSS tradeoffs (orig-drop ~873 MiB vs repack ~514 MiB).

### F1 (blocker for public package) No licence
No `LICENSE`/`COPYING`/`NOTICE` at root; README has no licence or
attribution section (only "pinned" false-positive grep hit).
Qwen model (Apache-2.0 upstream), unsloth GGUF, ggml/llama.cpp
reference comparisons, and Open Rattle compiler each need their
attribution line before any public tarball/binary. Jon's call
which licence; audit does not pick one.

### F2 (blocker for standalone) Shipped dir is not self-contained
- `build.sh` re-runs `transform.py`, whose input is the sibling
  `../engine-v19-shapepolicy/engine.rt` — packaging
  `engine-v19-kvauto/` alone breaks the build; packaging must
  either ship the transform chain or ship `engine.rt` as final
  source with transform as provenance (recommended: latter +
  sha256 manifest; transform base hash is printed, not asserted —
  `base` computed, never compared to a pin, so a drifted sibling
  would silently produce a different engine.rt).
- `check.py` needs `../engine-v17/ids_pp128.txt` and
  `../fuzz-gguf/metadata_probes.py` plus the model at a hardcoded
  `~/workspace/models/…` (no env override for MODEL; BIN has
  `V19=`). `ids_pp128.txt` already copied into the shipped dir
  for the notebook but check.py still reads v17's copy.
- Defaults are VM-layout: `OPENRATTLE_ROOT` defaults to
  `~/workspace/openrattle-01736db1/rattle`, OUT to `/tmp/s314`
  (candidate: `/tmp/lean51`), `taskset -c 3` in check.py assumes
  >=4 CPUs + util-linux (Linux-only, unstated). README does warn
  "hardcodes the VM layout; adjust ROOT/HERE" — honest, but a
  package needs env-first defaults + a stated platform floor
  (Linux x86-64, Python 3.12 per CI pin, taskset optional).

### F3 (gap) No release automation or version surface
- Workflows are ci.yml + runpod-bench.yml only; no release
  workflow, no checksum manifest, one git tag total
  (`rattle-compiler-qwen3-2026-12-27`, a compiler asset tag, not
  an engine version). A release today = manual GitHub asset
  upload, as done for compiler+GGUF.
- Engine has no `--version`; identity is banner prefix
  `v19-kvauto` + gen_sha pins. Package should add version string
  (dir name + engine.rt sha256 short + compiler commit) to
  banner/`--version` at packaging time — candidate decode2
  inherits the same banner class, so shipped-vs-candidate
  binaries are indistinguishable by banner alone (decode2
  engine.rt `09b60057…6fa2` vs shipped `544fb7df…13e4`).
- `.gitignore` is 3 lines (`__pycache__/`, `*.pyc`, `bazel-*/`):
  build outputs land in /tmp by convention, so nothing leaks
  today, but a package build in-tree would not be ignored
  (binaries, `build.log` is tracked and rewritten by build.sh —
  dirty-tree after every build).

### Proposed package shape (for Jon, not applied)
1. `LICENSE` + NOTICE attributions (F1) — Jon picks licence.
2. Tarball = shipped dir with `engine.rt` as source of truth +
   `SHA256SUMS` (engine.rt, ids, check.py) + transform chain
   listed as provenance; assert transform base pin if chain ships.
3. `build.sh` env-first (`OPENRATTLE_ROOT`, `MODEL`, `OUT`),
   platform floor stated, taskset optional in check.py.
4. `--version`/banner identity incl. engine.rt sha short.
5. Tag convention `engine-v19-kvauto-YYYY-MM-DD` + release
   workflow uploading tarball+SHA256SUMS; decode2 packaged the
   same way only if/when Jon promotes it (s457 gate unchanged).

## Hypotheses checked

- H1 held: all live pointers agree (README/STATUS/notebook/CI =
  engine-v19-kvauto, gen_sha 6f9867799d6f); stale names only as
  labelled history/rollback.
- H2 held: no release workflow/manifest; single compiler-asset
  tag; packaging is manual today.
- H3 failed (instructive): compiler+model pins exist as expected,
  but the dir is NOT self-contained — transform sibling input +
  check.py v17/fuzz-gguf deps (F2). Pinning ≠ standalone.
- H4 held, worse than expected: VM paths in build.sh AND
  check.py (MODEL hardcoded, no override), /tmp OUT, taskset
  CPU assumption; README warns about build.sh only.
- H5 held: no LICENSE/NOTICE, no attribution section (F1).
- H6 held: zero tracked binaries/models; caveat tracked
  `build.log` rewritten per build + thin .gitignore (F3).

What it changes: packaging is a small, well-defined PR set
(F1–F3 proposals) gated on Jon's licence choice; no engine
change, no promotion implication for decode2. Next row if Jon
wants it: licence+NOTICE, then standalone-build PR.
