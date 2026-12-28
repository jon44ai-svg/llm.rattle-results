# s558 — Security execution-risk audit (docs)

Scope (disjoint, docs-only): audit instructions a reader/agent is told to
execute — `docs/*.md`, `README.md`, `CLAUDE.md`, `notebooks/`,
`.github/workflows/` — for execution risk: download-and-run without
integrity pinning, pipe-to-shell, unpinned actions/deps, credential
handling, destructive commands, untrusted-model (GGUF) loading claims.
No code changes, no downloads, no promotion. Findings are doc fixes
proposed, not applied outside this directory (disjoint wave rule).

## Hypotheses

Written 2026-12-28 before scanning (CLAUDE rule 12).

- H1: Zero `curl|wget ... | sh|bash` pipe-to-shell instructions in
  docs/notebooks/workflows. Why: repo culture is sha-pinned caches and
  prebuilt-with-checksum; expect this class already clean.
- H2: >=1 download-and-execute path lacks a checksum/signature pin in
  the same doc (e.g. release asset, compiler, GGUF, Colab cache).
  Why: many docs written overnight under time pressure; pins live in
  one doc and are referenced loosely from others.
- H3: >=1 GitHub Action is referenced by mutable tag/branch rather
  than full commit SHA. Why: typical workflow authoring; SHA-pinning
  is rarely done unless audited (prior CI audits focused on speed).
- H4: No credential material or instruction to paste tokens in chat /
  plaintext files in docs; credential handling defers to vault/OAuth.
  Why: Jon's standing rule (2026-12-26) is explicit and repeated.
- H5: >=1 destructive command (`rm -rf`, force-push, delete-after-
  restore) is documented without a dry-run/confirm/verify step in the
  same doc. Why: restore/cleanup docs (gofile, cache) are exactly
  where delete steps accumulate.
- H6: Docs do not claim untrusted GGUFs are safe to load; loader
  strictness limits are stated or at least not contradicted.
  Why: ggufstrict/guards work exists; expect docs to be honest, but
  README-level claims may overstate.

Pass/fail line per hypothesis is the count above; method: ripgrep
patterns + manual read of every hit in context, counts reported.

## Findings (2026-12-28, main-line tree at branch point 6e8c383)

Overall: execution-risk posture is strong — this audit mostly
confirms prior hardening. 3 low findings, 0 high/medium.

### Clean (verified by scan + reading hits in context)
- Pipe-to-shell: 0 hits (`curl|wget ... | sh`) across docs/, README,
  CLAUDE.md, notebooks/, .github/. Plain `http://`: 0 hits.
- Actions: all 21 `uses:` (ci.yml 18, runpod-bench.yml 3) pinned to
  full 40-hex commit SHA with version comment. No
  `pull_request_target`. Top-level `permissions: contents: read`
  (jobs add only `actions: read`); all 8 checkouts
  `persist-credentials: false`.
- Script injection: runpod-bench passes every `inputs.*` via `env:`
  (IN_*), never interpolated into `run:`; choice inputs for
  cpu/vcpu/noisy_host. Dispatch-only, secret only as env.
- Compiler execution: CI verifies `COMPILER_SHA256` with
  `sha256sum -c` before `chmod +x` (both jobs), cache key includes
  commit+sha256. Notebook asserts zip namelist == ["rattle"],
  sha256 of zip+binary+model before running, mismatch = STOP.
- llama.cpp restore doc: tarball sha256 verified in the same block
  before untar/execute; tag commit cross-checked via ls-remote.
- Credentials: no token material in docs; COLAB-TOKEN-REFRESH.md
  explicitly forbids pasting tokens in chat/commit/notebook/log.
- Destructive: no `rm -rf`/force-push instructions; gofile delete
  docs are dry-run-by-construction, deletion gated on Jon approval
  + restore verified (s99/s178).
- sha256 appears in 21 of 56 docs/*.md — pinning is the norm.

### F1 (low) Notebook executes engine source from mutable `main`
`notebooks/llm-rattle-bench-colab.ipynb`: `LLMRATTLE_REF = "main"`,
cloned/fetched and built+run, while compiler and model are
sha256-pinned and openrattle is commit-pinned. The Colab badge also
opens `main`. Risk is reproducibility/supply-chain asymmetry: a bad
or half-merged main is what a reader executes, and results cite no
source commit. Fix (doc/notebook PR, CLAUDE rule 11 surface): pin
`LLMRATTLE_REF` to the commit the reference numbers came from, bump
it with ENGINE_DIR/gen_sha; or state in the header that main-tracking
is intentional and print HEAD (already rev-parse'd) in results.

### F2 (low) pip deps version-pinned, not hash-pinned; transitives free
`.github/requirements-python.txt` (numpy==1.26.4, gguf==0.19.0) and
requirements-unproved.txt (numpy) install without `--require-hashes`;
transitive deps of gguf resolve unpinned at CI time and execute in
the python job. Already noted in docs/CI-AUDIT-2026-12-27.md:89, not
yet closed. Fix: `pip-compile --generate-hashes` lockfile +
`--require-hashes`, or accept explicitly in GITHUB-ACTIONS.md with
the contents:read/no-secret blast radius stated.

### F3 (low, docs silence) No untrusted-GGUF statement
No doc claims untrusted GGUFs are safe (good), but none states the
converse either: loader strictness (ggufstrict/guards) is
correctness hardening, not a sandbox; only load models from sources
you trust / sha256-verified (as the notebook and LLAMA-RESTORE do).
Fix: one line in README near the model pin (README:113,141 already
carry sha256/pin language to attach it to).

## Hypotheses checked

| # | predicted | measured | verdict | what it changes |
|---|---|---|---|---|
| H1 | 0 pipe-to-shell | 0 hits | held | none; keep as CI grep candidate |
| H2 | >=1 download-execute w/o pin in same doc | pip transitives unpinned (F2); notebook source @main (F1); all binary/model downloads sha-pinned | held (weaker form) | F1/F2 fixes above; binary path is clean |
| H3 | >=1 action on mutable tag | 21/21 full-SHA pinned | failed (good) | belief updated: SHA-pinning already enforced by practice; add check_links-style grep to keep it |
| H4 | no credential material/paste instructions | 0; explicit anti-paste doc | held | none |
| H5 | >=1 destructive cmd w/o dry-run | 0; delete paths dry-run + Jon-gated | failed (good) | none |
| H6 | no "untrusted GGUF safe" claim | no such claim; also no warning (F3) | held, with silence gap | F3 one-liner |

Suggested follow-ups (not done here, disjoint): F1 notebook pin,
F2 hash lockfile or explicit acceptance, F3 README line, and a
cheap CI grep gate for pipe-to-shell + non-SHA `uses:` so H1/H3
stay true. No downloads, no code changes, no promotion in s558.
