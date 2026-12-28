# Tools PR CI watcher script (s550)

Row s550 "Tools PR CI watcher script" (group Refill 2026-12-28:
tools). Disjoint dir `tools-pr-ci-watcher-s550/` only; no
kanban/STATUS/shipped-engine/notebook/CI-workflow edits from this
worker, no download, no VNNI, no promotion. Jon go-ahead overnight
2026-12-28.

## Why / scope

Overnight waves land as PRs whose merge decision is "are the CI
gates green on the head SHA?" Answering that by hand (or by an
agent re-reading a PR page) is slow and error-prone: a green check
on a stale head, a still-queued job read as passed, or a cancelled
run read as failure all flip merge decisions. `watch_pr_ci.py` is a
stdlib-only watcher: given a PR number (or a bare ref/SHA), it
polls the GitHub REST check-runs for the current head SHA and
exits with a machine-readable verdict.

Contract (pre-registered):

- Exit 0: every expected check present and completed with
  success/skipped/neutral, and no other check failed.
- Exit 1: at least one check completed with failure / timed_out /
  cancelled / action_required / startup_failure / stale.
- Exit 2: still pending (queued/in_progress, expected check not
  yet created, or no checks yet) at `--once` or after `--timeout`.
- Exit 3: watcher error (bad args, HTTP error, rate limit,
  malformed payload) — never silently reported as green/red.
- Head SHA is re-read every poll for a PR, so a new push mid-watch
  resets the verdict to the new head instead of blessing the old.
- Default expected PR jobs from `.github/workflows/ci.yml`:
  `python`, `proof-suites`, `unproved` (job display names contain
  these; matching is substring, case-insensitive). `proved` is
  dispatch/schedule-only, so it is not expected on a PR.
  `--expect` overrides; `--expect ''` means "whatever checks
  exist, but at least one".
- Auth: `GITHUB_TOKEN`/`GH_TOKEN` env if present (sent as Bearer,
  never printed); unauthenticated works for this public repo at
  lower rate limit. A 403/429 rate-limit response is a hard stop
  (exit 3, no retry loop) — polling must not hammer the API.
- `--json` emits one JSON object per poll (ts, pr, head_sha,
  state, checks[{name,status,conclusion,url}], verdict) so a
  parent agent / cron can consume it without scraping prose.
- Offline testability: the HTTP layer is one injectable function;
  `test_watch_pr_ci.py` drives verdict logic, pagination, head-SHA
  change, rate-limit stop, and exit codes from fixtures, no
  network. A live `--once` smoke against a real merged PR is run
  once and quoted in run.txt; it is evidence, not a gate the
  tests depend on.

## Hypotheses

Written and committed before `watch_pr_ci.py` existed (CLAUDE
rule 12). This is a tools row: no speed claim, no [VM t1] bench;
metrics are verdict correctness on fixtures + one live smoke.

- H1 (verdict table is total): every combination of check
  status/conclusion in fixtures maps to exactly one of
  green/red/pending per the contract above, including the easy
  mistakes: cancelled != green, skipped == green, missing
  expected job == pending (not green), zero checks == pending.
  Why: those four are the historically misread states.
- H2 (stale-head guard): if the PR head SHA changes between
  polls, the watcher reports the new SHA and does not exit 0 on
  the old head's green checks. Why: waves push fixups while CI
  runs; blessing a stale head is the worst failure mode.
- H3 (rate limit is a hard stop): a 403 with
  `x-ratelimit-remaining: 0` (or 429) exits 3 immediately with
  the reset time if provided, and makes no further requests.
  Why: unauthenticated polling at 60 req/hr can exhaust quota
  mid-night; retrying makes it worse and can lock the token.
- H4 (pagination): >100 check-runs (per_page cap) are all read
  via `total_count`/page walking; a failure on page 2 still
  turns the verdict red. Why: matrix/parallel jobs can exceed
  one page as CI grows; page-1-only green is a silent hole.
- H5 (live smoke): `--once --json` against a real recent merged
  PR of jon44ai-svg/llm.rattle returns exit 0 or 1 matching its
  actual final checks (not 3), with the head SHA matching the
  PR. Why: fixtures prove logic, only the live API proves the
  endpoint/field names are right. If unauthenticated quota is
  exhausted, H5 is inconclusive, not failed, and the fixture
  suite remains the gate.
- H6 (no secret leakage): `--json` output and error messages
  never contain the token value, even on HTTP errors. Why: the
  watcher is meant to run under agents/cron whose logs get
  quoted into kanban notes.

## Findings

`watch_pr_ci.py` (stdlib only) + `test_watch_pr_ci.py` (22 tests,
all offline fixtures) + `run.txt` (test run + live smoke).

- Verdict/exit contract as pre-registered: 0 green, 1 red
  (red wins over pending), 2 pending, 3 watcher error. One hole
  found while wiring the CLI: argparse errors default to exit 2,
  which collides with "pending" — a mistyped invocation would
  have read as "CI still running" forever. Fixed (`_Parser.error`
  exits 3) and pinned by a test.
- Expected-check matching normalizes `-`/`_` to spaces, so the
  default `--expect python,proof-suites,unproved` (job ids)
  matches ci.yml display names ("proof suites (tested, not
  proved)"). Pinned by test and by the live smoke.
- Live smoke (run.txt): `--pr 274 --once --json` (wave30 merge
  PR) -> exit 0, verdict green, head `4571a68a...`, 4 checks:
  python/proof-suites/unproved success, proved skipped (correctly
  not blocking: dispatch/schedule-only job on a PR).
- Usage for a wave PR: `python3 tools-pr-ci-watcher-s550/watch_pr_ci.py
  --pr N --json` polls every 30s up to 30min; parent/cron reads
  exit code, last JSON line carries head_sha + per-check state.
  Unauthenticated polling costs 2 req/poll (PR + check-runs);
  at 30s that exhausts the 60/hr unauthenticated quota in ~15min,
  so for long watches set `GITHUB_TOKEN` or `--interval 120`.
  The rate-limit hard stop (exit 3 + reset time) makes exhaustion
  loud instead of a silent hang.
- Not wired into CI/kanban/STATUS from this disjoint worker;
  adoption (e.g. parent merge loop calling it) is a parent call.

## Hypotheses checked

| # | Predicted | Measured | Verdict |
|---|-----------|----------|---------|
| H1 | verdict table total; cancelled!=green, skipped==green, missing-expected==pending, zero==pending | 10 VerdictTable tests incl. every FAIL conclusion, unknown conclusion -> red, red-over-pending | held |
| H2 | head SHA change mid-watch resets verdict, no exit 0 on old head | fixture: old head pending -> new head green; records show both SHAs, head_changed=true, exit 0 only on new | held |
| H3 | 403 quota-exhausted / 429 exits 3 immediately, no further requests | fixture: exactly 1 request, WatcherError with reset time + "hard stop"; 429 same | held |
| H4 | >100 check-runs paginated; page-2 failure turns red | fixture total=101, failure on page 2 -> exit 1, 101 checks read | held |
| H5 | live `--once --json` on a real merged PR matches its final checks, head SHA matches | PR #274: exit 0 green, head 4571a68a..., python/proof/unproved success, proved skipped | held |
| H6 | token never in JSON output or error messages | fixture: API echoes token in 500 message -> scrubbed to ***; green JSON contains no token | held |

No hypothesis failed. Extra finding beyond the pre-registration:
argparse exit-2 collision (above) — the exit-code contract is
only as good as its least-tested path; CLI misuse is now exit 3
and test-pinned.
