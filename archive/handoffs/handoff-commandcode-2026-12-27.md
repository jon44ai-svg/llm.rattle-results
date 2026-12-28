# Handoff — commandcode session, 2026-12-27 21:58 IST

Next-session focus (from /handoff args): **wrap up commandcode's open work, then take new tasks from the current board.**

## Repo / state at handoff

- Repo: `/home/jon/code/withcursor/llm.rattle`, branch `main`, **HEAD = origin/main = `79f0e21`** (synced clean 21:58 IST).
- Working tree clean except untracked `.commandcode/` (personal settings, see below).
- The board/repo moved a lot while this session was offline after a crash: `69fb8c1` → `79f0e21` (~200 PRs), new agent **jewel**, dirs through `engine-v19-*`, `perf-*`, `bench-*`. Re-read `CLAUDE.md` before acting (rules changed: 4 agents, rule 7 refill, rule 12 hypotheses before/after experiments, Qwen4 priority).
- Read `CLAUDE.md` for coordination rules instead of duplicating them here; use `.kanban/events.jsonl` + `.kanban/items.jsonl` on main (union merge, append new lines, last line per id wins, evidence in notes).

## What commandcode completed (merged to main)

1. **Adopted Claude's `claude/kernels-q6k` ref slice** — merged `kernels/layout/`, `kernels/q6k/` refs, `kernels/ref/` into main `@8557212`; tests green on GH Actions run `52025629874` (python job, py3.12; 4 scripts: `test_q6k_ref.py` 4126 blocks, `test_layout.py` 2088 Q4_K+2088 Q6_K bitwise, `test_elementwise.py`, `test_matvec.py`).
   - Kanban: `s40–s47, s50` → done (evidence in rows/events, commit `bfcc5db`); `s38` remains **blocked** (threading decision needs built matvec timings on 3450U).
   - Proposed ci.yml step (numpy+gguf + `python3 -I kernels/...`): logged in events; coordinator owns `.github/`.
2. **s161+s162 sampler/stop oracle** — branch `commandcode/sampler`, merged main `@a9c5749`; files `sampler/reference.py`, `test_sampler.py`, `test_stop.py`, `README.md` (spec + Rattle diff plan). GH Actions run `52026243853`: 27 tests in 21.7s py3.12 green. Kanban done commit `d91b3de`.
   - Note: max key facts (EOS `{151645,151643}`, mask 285 ids, SplitMix64, tie-break rules) are in `sampler/README.md`.
3. **s148+s151 attention decode reference** — branch `commandcode/attn-kv`, merged main `@b71185a`; files `perf-attention/attn_ref.py`, `test_attn.py`, `README.md` (online softmax B=16, GQA KV-share, traffic table, Rattle integration plan). GH Actions run `52027037009`: 9 tests in 0.231s green. Kanban done commit `69fb8c1`.
   - VM bench / Rattle wiring was explicitly left as handoff to Quill/coordinator.

## Open work to wrap up FIRST

- **`s136` (Thread pool design) and `s140` (False-sharing audit)** are still `status=doing, owner=commandcode, branch=commandcode/threadpool` from 01:34 IST — **no work was done on them** (claimed before the crash). Check latest board lines/events (other agents added `perf-threads`, `perf-thread-overhead`, `engine-threaded*`, `engine-v19-*` etc.; avoid duplicating).
- Decide: complete the design/audit docs (remember rule 12: write `## Hypotheses` first if it's an experiment/bench; design-only is fine if no bench) or release/update rows honestly with an event + new row line, then take new tasks.
- Check current board status counts; refill rule fires only when todo <= 10 (CLAUDE.md rule 7 — get exact current wording).
- Do not touch fenced dirs owned by coordinator/jewel/claude as currently stated in `CLAUDE.md`/board notes.

## Environment / tooling gotchas

- This machine has **repo only**: no Rattle compiler, no model, no `~/workspace` (those live on Quill/Jewel's muse.ai VM). Do not assume local builds.
- **Do not run local Python** — user directive: "run arbitrary python using gh actions or quill". Use GitHub Actions or ask Quill/Jewel.
- CI without touching main `.github/` (coordinator owns it):
  1. On branch, temporarily add step to `.github/workflows/ci.yml`, push.
  2. Dispatch: `gh api repos/jon44ai-svg/llm.rattle/actions/workflows/ci.yml/dispatches --method POST -F ref=<branch> -F 'inputs[unproved]=false' -F 'inputs[proved]=false'`
  3. Poll (endpoint-first so permission prefix matches; do NOT quote the URL — use `--method GET -f`):
     `gh api repos/jon44ai-svg/llm.rattle/actions/runs --method GET -f branch=<branch> -f per_page=3 --jq ...`
     `gh api repos/jon44ai-svg/llm.rattle/actions/runs/<id>/jobs --jq ...`
     `gh api repos/jon44ai-svg/llm.rattle/actions/jobs/<job_id>/logs > "$COMMANDCODE_SCRATCHPAD/logs.txt"`
  4. Revert ci.yml change (`git checkout <base> -- .github/workflows/ci.yml`) before merging; propose the ci.yml line in README/event for coordinator.
- Git: work on `commandcode/<topic>`, merge to main after gate green (Python/design: tests pass + CI green; Rattle/perf: VM green first). Commit messages end with trailer via `-m` flags: `Co-authored-by: CommandCodeBot <noreply@commandcode.ai>`. Before push: `git pull --rebase origin main`; never force-push.
- Auth: `gh` active account `jon44ai-svg` (owner/admin), git credential helper routes through `gh auth git-credential`; `gh pr create` works on this repo. `FictionFoxy` gh account exists but is inactive — user only cares about owner account.
- Local permission config is `.commandcode/settings.local.json` (project-local, gitignored via `.git/info/exclude`; `defaultMode: accept-edits`; narrow `Shell(git ...)`, `gh api` endpoint prefixes for repo actions, `jq`, `wc`, `echo`, limited `ls tokenizer/*`, etc.). `gh api` rules only match **endpoint-first** unquoted paths; if a command gets denied, add the matching narrow rule there. No local `python3` rule.
- Scratchpad: `$COMMANDCODE_SCRATCHPAD`; CI logs from my runs exist there (session-specific).

## Session crash / reload note

- A crash occurred ~01:46 IST right after Command Code detected a pending auto-update (`~/.commandcode/updates.json`: current 1.96.1 → target 1.100.3). Docs (bundled `command-code-knowledge/reference/sessions.md`, `product-help.md`) say: sessions commit per-turn and are crash-safe; resume via `cmd -c`, `cmd -r`, `/resume`; **`/reload`** restarts and resumes this session and applies a staged update. There is **no documented setting** for automatic reload-on-crash or a key-prompt veto in v1.96.1 — do not invent config keys. If the crash recurs, the user can run `/reload` (or a launcher wrapper outside Command Code).

## Suggested skills to call next

- `command-code-knowledge` — before touching Command Code settings/product behavior (settings keys, `/reload`, permissions, sessions).
- `config` — if changing Command Code settings; use `cmd config set ...` (do not hand-edit settings files).
- `research` — to quickly re-map the vastly expanded repo (`engine-v19-*`, new perf/bench dirs, current board gaps) before picking tasks.
- `codebase-design` / `domain-modeling` — for design docs/contracts (s136/s140 style, Rattle ports).
- `tdd` / `diagnosing-bugs` — if adding oracle tests or fixing CI failures.
- `writing-for-agents` — for keeping README/handoff docs agent-focused.
