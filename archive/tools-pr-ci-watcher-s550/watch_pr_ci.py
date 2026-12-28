#!/usr/bin/env python3
"""s550: PR CI watcher for llm.rattle (stdlib only, no network in tests).

Polls GitHub REST check-runs for a PR's *current* head SHA (re-read
every poll, so a fixup push mid-watch resets the verdict) or a bare
ref/SHA, and exits with a machine-readable verdict:

  0  green   every expected check present, completed
             success/skipped/neutral, and no check failed
  1  red     >=1 check completed failure/timed_out/cancelled/
             action_required/startup_failure/stale (red wins over
             pending: the PR cannot go green without a new push
             or a re-run, so waiting longer only wastes the night)
  2  pending queued/in_progress, expected check not created yet,
             or no checks yet -- at --once or after --timeout
  3  watcher error (bad args, HTTP error, rate limit, malformed
             payload); never reported as green/red

Auth: GITHUB_TOKEN/GH_TOKEN env if set (Bearer, never printed);
unauthenticated works for a public repo at a lower rate limit.
403-with-quota-exhausted / 429 is a hard stop: exit 3, no retries.

Usage:
  watch_pr_ci.py --pr 274 [--once] [--json] [--interval 30]
                 [--timeout 1800] [--repo owner/name]
                 [--expect python,proof-suites,unproved]
  watch_pr_ci.py --ref <sha-or-branch> --once
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

OK_CONCLUSIONS = {"success", "skipped", "neutral"}
FAIL_CONCLUSIONS = {
    "failure", "timed_out", "cancelled", "action_required",
    "startup_failure", "stale",
}
DEFAULT_EXPECT = "python,proof-suites,unproved"


class WatcherError(Exception):
    """Exit-3 error: the watcher could not establish a verdict."""


def scrub(text: str, token: str | None) -> str:
    if token and token in text:
        return text.replace(token, "***")
    return text


def _norm(name: str) -> str:
    # "proof-suites" (job id) must match "proof suites (tested, ...)"
    # (display name in ci.yml); same for underscores.
    return name.lower().replace("-", " ").replace("_", " ")


def verdict(checks: list[dict], expect: list[str]) -> tuple[str, list[str]]:
    """Pure verdict over normalized check dicts. Total: see README H1."""
    reasons: list[str] = []
    failed = [c for c in checks
              if c["status"] == "completed"
              and c["conclusion"] in FAIL_CONCLUSIONS]
    if failed:
        return "red", [f"failed: {c['name']} ({c['conclusion']})"
                       for c in failed]
    unknown = [c for c in checks
               if c["status"] == "completed"
               and c["conclusion"] not in OK_CONCLUSIONS]
    if unknown:  # a conclusion GitHub adds later must not read green
        return "red", [f"unknown conclusion: {c['name']} "
                       f"({c['conclusion']})" for c in unknown]
    if not checks:
        reasons.append("no check-runs yet")
    pending = [c for c in checks if c["status"] != "completed"]
    reasons += [f"pending: {c['name']} ({c['status']})" for c in pending]
    names = [_norm(c["name"]) for c in checks]
    for want in expect:
        if not any(_norm(want) in n for n in names):
            reasons.append(f"expected check not created yet: {want}")
    if reasons:
        return "pending", reasons
    return "green", [f"all {len(checks)} check(s) ok"]


# --- HTTP layer: one injectable function -------------------------------
# fetch(url) -> (status:int, headers:dict[str,str] lower-cased, payload)
# payload is parsed JSON or None. Tests inject a fixture fetch.

def make_fetch(token: str | None):
    def fetch(url: str):
        req = urllib.request.Request(url, headers={
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "llm-rattle-pr-ci-watcher-s550",
            **({"Authorization": f"Bearer {token}"} if token else {}),
        })
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = resp.read().decode("utf-8", "replace")
                headers = {k.lower(): v for k, v in resp.headers.items()}
                return resp.status, headers, json.loads(body) if body else None
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            headers = {k.lower(): v for k, v in e.headers.items()}
            try:
                payload = json.loads(body) if body else None
            except json.JSONDecodeError:
                payload = None
            return e.code, headers, payload
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise WatcherError(f"network error for {url}: {e}") from e
    return fetch


def api_get(fetch, url: str, token: str | None):
    status, headers, payload = fetch(url)
    if status == 200:
        if payload is None:
            raise WatcherError(f"empty payload from {url}")
        return payload
    msg = ""
    if isinstance(payload, dict):
        msg = str(payload.get("message", ""))
    rate_limited = status == 429 or (
        status == 403 and (headers.get("x-ratelimit-remaining") == "0"
                           or "rate limit" in msg.lower()))
    if rate_limited:
        reset = headers.get("x-ratelimit-reset", "")
        when = ""
        if reset.isdigit():
            when = " resets " + datetime.fromtimestamp(
                int(reset), timezone.utc).isoformat()
        raise WatcherError(scrub(
            f"GitHub rate limit (HTTP {status}){when}; hard stop, "
            f"not retrying. {msg}", token))
    raise WatcherError(scrub(f"HTTP {status} from {url}: {msg}", token))


def get_pr_head(fetch, api_base: str, repo: str, pr: int,
                token: str | None) -> tuple[str, str]:
    """Returns (head_sha, pr_state). Re-read every poll (H2)."""
    data = api_get(fetch, f"{api_base}/repos/{repo}/pulls/{pr}", token)
    try:
        return data["head"]["sha"], data.get("state", "?")
    except (KeyError, TypeError, AttributeError) as e:
        raise WatcherError(f"malformed PR payload for #{pr}") from e


def get_check_runs(fetch, api_base: str, repo: str, ref: str,
                   token: str | None) -> list[dict]:
    """All check-runs for ref, walking pages of 100 (H4)."""
    checks: list[dict] = []
    page = 1
    while True:
        q = urllib.parse.urlencode({"per_page": 100, "page": page})
        url = (f"{api_base}/repos/{repo}/commits/"
               f"{urllib.parse.quote(ref, safe='')}/check-runs?{q}")
        data = api_get(fetch, url, token)
        if not isinstance(data, dict) or "check_runs" not in data:
            raise WatcherError(f"malformed check-runs payload for {ref}")
        for run in data["check_runs"]:
            checks.append({
                "name": run.get("name", "?"),
                "status": run.get("status", "?"),
                "conclusion": run.get("conclusion"),
                "url": run.get("html_url", ""),
            })
        total = data.get("total_count", len(checks))
        if len(checks) >= total or not data["check_runs"]:
            return checks
        page += 1


def watch(fetch, *, api_base: str, repo: str, pr: int | None,
          ref: str | None, expect: list[str], interval: float,
          timeout: float, once: bool, token: str | None,
          emit, sleep=time.sleep, clock=time.monotonic) -> int:
    """Poll loop. emit(record:dict) per poll. Returns exit code."""
    start = clock()
    prev_sha: str | None = None
    while True:
        if pr is not None:
            sha, state = get_pr_head(fetch, api_base, repo, pr, token)
        else:
            sha, state = ref, None
        checks = get_check_runs(fetch, api_base, repo, sha, token)
        v, reasons = verdict(checks, expect)
        emit({
            "ts": datetime.now(timezone.utc).isoformat(),
            "repo": repo, "pr": pr, "pr_state": state,
            "head_sha": sha, "head_changed": prev_sha not in (None, sha),
            "checks": checks, "verdict": v, "reasons": reasons,
        })
        prev_sha = sha
        if v == "green":
            return 0
        if v == "red":
            return 1
        if once:
            return 2
        elapsed = clock() - start
        if elapsed >= timeout:
            return 2
        sleep(min(interval, timeout - elapsed))


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # argparse defaults to exit 2 == pending
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        raise SystemExit(3)


def main(argv: list[str] | None = None) -> int:
    p = _Parser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", default="jon44ai-svg/llm.rattle")
    p.add_argument("--pr", type=int, help="PR number to watch")
    p.add_argument("--ref", help="bare SHA/branch instead of --pr")
    p.add_argument("--expect", default=DEFAULT_EXPECT,
                   help="comma list of expected check-name substrings; "
                        "'' = any checks, at least one")
    p.add_argument("--interval", type=float, default=30.0)
    p.add_argument("--timeout", type=float, default=1800.0)
    p.add_argument("--once", action="store_true",
                   help="single poll; pending exits 2")
    p.add_argument("--json", action="store_true",
                   help="one JSON object per poll")
    p.add_argument("--api-base", default="https://api.github.com")
    args = p.parse_args(argv)
    if (args.pr is None) == (args.ref is None):
        p.error("exactly one of --pr / --ref is required")
    if args.interval <= 0 or args.timeout < 0:
        p.error("--interval must be > 0 and --timeout >= 0")
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    expect = [s.strip() for s in args.expect.split(",") if s.strip()]

    def emit(rec: dict) -> None:
        if args.json:
            print(json.dumps(rec), flush=True)
        else:
            where = f"PR #{rec['pr']}" if rec["pr"] else rec["head_sha"]
            print(f"[{rec['ts']}] {where} head={rec['head_sha'][:12]} "
                  f"verdict={rec['verdict']}"
                  f"{' (head changed)' if rec['head_changed'] else ''}",
                  flush=True)
            for c in rec["checks"]:
                print(f"  {c['name']}: {c['status']}"
                      f"{'/' + c['conclusion'] if c['conclusion'] else ''}",
                      flush=True)
            for r in rec["reasons"]:
                print(f"  {r}", flush=True)

    try:
        return watch(make_fetch(token), api_base=args.api_base.rstrip("/"),
                     repo=args.repo, pr=args.pr, ref=args.ref,
                     expect=expect, interval=args.interval,
                     timeout=args.timeout, once=args.once,
                     token=token, emit=emit)
    except WatcherError as e:
        print(f"watcher error: {scrub(str(e), token)}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
