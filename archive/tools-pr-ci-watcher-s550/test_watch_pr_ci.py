#!/usr/bin/env python3
"""Offline fixture tests for watch_pr_ci.py (s550). No network.

Run: python3 -m unittest test_watch_pr_ci -v   (from this dir)
"""
import json
import unittest

import watch_pr_ci as w

EXPECT = ["python", "proof-suites", "unproved"]


def check(name, status="completed", conclusion="success"):
    return {"name": name, "status": status, "conclusion": conclusion,
            "url": "https://example.invalid/run"}


GREEN = [check("python tests (no model, no compiler)"),
         check("proof suites (tested, not proved)"),
         check("unproved Rattle builds + diffs")]


class VerdictTable(unittest.TestCase):
    def test_green_including_skipped_and_neutral(self):
        checks = GREEN + [check("proved", conclusion="skipped"),
                          check("extra", conclusion="neutral")]
        self.assertEqual(w.verdict(checks, EXPECT)[0], "green")

    def test_proof_suites_hyphen_matches_display_name(self):
        # job id proof-suites vs ci.yml display "proof suites (...)"
        self.assertEqual(w.verdict(GREEN, EXPECT)[0], "green")

    def test_every_fail_conclusion_is_red(self):
        for concl in sorted(w.FAIL_CONCLUSIONS):
            checks = GREEN + [check("x", conclusion=concl)]
            self.assertEqual(w.verdict(checks, EXPECT)[0], "red", concl)

    def test_cancelled_is_not_green(self):
        checks = [dict(c) for c in GREEN]
        checks[0]["conclusion"] = "cancelled"
        self.assertEqual(w.verdict(checks, EXPECT)[0], "red")

    def test_unknown_conclusion_is_red_not_green(self):
        checks = GREEN + [check("future", conclusion="some_new_thing")]
        self.assertEqual(w.verdict(checks, EXPECT)[0], "red")

    def test_red_wins_over_pending(self):
        checks = GREEN + [check("slow", "in_progress", None),
                          check("bad", conclusion="failure")]
        self.assertEqual(w.verdict(checks, EXPECT)[0], "red")

    def test_pending_states(self):
        for status in ("queued", "in_progress", "waiting", "requested"):
            checks = GREEN + [check("slow", status, None)]
            self.assertEqual(w.verdict(checks, EXPECT)[0], "pending", status)

    def test_missing_expected_is_pending_not_green(self):
        self.assertEqual(w.verdict(GREEN[:2], EXPECT)[0], "pending")

    def test_zero_checks_is_pending(self):
        self.assertEqual(w.verdict([], EXPECT)[0], "pending")
        self.assertEqual(w.verdict([], [])[0], "pending")

    def test_no_expect_green_with_any_checks(self):
        self.assertEqual(w.verdict([check("anything")], [])[0], "green")


class FakeFetch:
    """Routes by URL substring; records every call."""

    def __init__(self, routes):
        self.routes = routes  # list of (substring, fn(url)->tuple)
        self.calls = []

    def __call__(self, url):
        self.calls.append(url)
        for sub, fn in self.routes:
            if sub in url:
                return fn(url)
        raise AssertionError(f"unexpected url {url}")


def pr_payload(sha):
    return 200, {}, {"head": {"sha": sha}, "state": "open"}


def runs_payload(runs, total=None):
    return 200, {}, {"total_count": len(runs) if total is None else total,
                     "check_runs": [
                         {"name": c["name"], "status": c["status"],
                          "conclusion": c["conclusion"],
                          "html_url": c["url"]} for c in runs]}


def run_watch(fetch, **kw):
    records = []
    code = w.watch(fetch, api_base="https://api.example.invalid",
                   repo="o/r", pr=kw.pop("pr", 1), ref=kw.pop("ref", None),
                   expect=kw.pop("expect", EXPECT), interval=0.01,
                   timeout=kw.pop("timeout", 5), once=kw.pop("once", True),
                   token=kw.pop("token", None), emit=records.append,
                   sleep=lambda s: None, **kw)
    return code, records


class WatchLoop(unittest.TestCase):
    def test_once_green_exit0(self):
        fetch = FakeFetch([("/pulls/1", lambda u: pr_payload("aaa")),
                           ("/check-runs", lambda u: runs_payload(GREEN))])
        code, recs = run_watch(fetch)
        self.assertEqual(code, 0)
        self.assertEqual(recs[0]["head_sha"], "aaa")

    def test_once_pending_exit2(self):
        fetch = FakeFetch([("/pulls/1", lambda u: pr_payload("aaa")),
                           ("/check-runs", lambda u: runs_payload(
                               [check("python tests", "queued", None)]))])
        code, _ = run_watch(fetch)
        self.assertEqual(code, 2)

    def test_head_change_resets_verdict(self):
        # H2: poll1 old head pending; poll2 head moved, new head green.
        # Must not exit on poll1 and must report the new SHA.
        shas = iter(["old111", "new222"])
        fetch = FakeFetch([
            ("/pulls/1", lambda u: pr_payload(next(shas))),
            ("/commits/old111/", lambda u: runs_payload(
                [check("python tests", "in_progress", None)])),
            ("/commits/new222/", lambda u: runs_payload(GREEN)),
        ])
        code, recs = run_watch(fetch, once=False)
        self.assertEqual(code, 0)
        self.assertEqual([r["head_sha"] for r in recs], ["old111", "new222"])
        self.assertTrue(recs[1]["head_changed"])

    def test_timeout_pending_exit2(self):
        ticks = iter([0.0, 0.0, 10.0, 10.0])
        fetch = FakeFetch([("/pulls/1", lambda u: pr_payload("aaa")),
                           ("/check-runs", lambda u: runs_payload([]))])
        records = []
        code = w.watch(fetch, api_base="https://api.example.invalid",
                       repo="o/r", pr=1, ref=None, expect=EXPECT,
                       interval=1, timeout=5, once=False, token=None,
                       emit=records.append, sleep=lambda s: None,
                       clock=lambda: next(ticks))
        self.assertEqual(code, 2)
        self.assertGreaterEqual(len(records), 1)

    def test_pagination_failure_on_page2_is_red(self):
        # H4: total 101; page1 all green, page2 has the failure.
        page1 = [check(f"python job {i}") for i in range(100)]

        def runs(url):
            if "page=2" in url:
                return runs_payload(
                    [check("unproved Rattle builds + diffs",
                           conclusion="failure")], total=101)
            return runs_payload(page1, total=101)
        fetch = FakeFetch([("/pulls/1", lambda u: pr_payload("aaa")),
                           ("/check-runs", runs)])
        code, recs = run_watch(fetch)
        self.assertEqual(code, 1)
        self.assertEqual(len(recs[0]["checks"]), 101)

    def test_rate_limit_hard_stop_no_retry(self):
        # H3: 403 + remaining 0 -> WatcherError, exactly one request.
        fetch = FakeFetch([("/pulls/1", lambda u: (
            403, {"x-ratelimit-remaining": "0",
                  "x-ratelimit-reset": "1798761600"},
            {"message": "API rate limit exceeded"}))])
        with self.assertRaises(w.WatcherError) as cm:
            run_watch(fetch, once=False)
        self.assertEqual(len(fetch.calls), 1)
        self.assertIn("hard stop", str(cm.exception))

    def test_429_is_rate_limit(self):
        fetch = FakeFetch([("/pulls/1", lambda u: (
            429, {}, {"message": "too many requests"}))])
        with self.assertRaises(w.WatcherError):
            run_watch(fetch)

    def test_http_404_is_watcher_error_not_red(self):
        fetch = FakeFetch([("/pulls/1", lambda u: (
            404, {}, {"message": "Not Found"}))])
        with self.assertRaises(w.WatcherError) as cm:
            run_watch(fetch)
        self.assertIn("404", str(cm.exception))

    def test_malformed_payloads_are_watcher_errors(self):
        fetch = FakeFetch([("/pulls/1", lambda u: (200, {}, {"nope": 1}))])
        with self.assertRaises(w.WatcherError):
            run_watch(fetch)
        fetch = FakeFetch([("/pulls/1", lambda u: pr_payload("aaa")),
                           ("/check-runs", lambda u: (200, {}, {"x": 1}))])
        with self.assertRaises(w.WatcherError):
            run_watch(fetch)

    def test_token_never_in_output_or_errors(self):
        # H6: even if the API echoes the token back in a message.
        token = "ghp_SECRETSECRETSECRET"
        fetch = FakeFetch([("/pulls/1", lambda u: (
            500, {}, {"message": f"boom {token}"}))])
        with self.assertRaises(w.WatcherError) as cm:
            run_watch(fetch, token=token)
        self.assertNotIn(token, str(cm.exception))
        fetch = FakeFetch([("/pulls/1", lambda u: pr_payload("aaa")),
                           ("/check-runs", lambda u: runs_payload(GREEN))])
        _, recs = run_watch(fetch, token=token)
        self.assertNotIn(token, json.dumps(recs))

    def test_bare_ref_skips_pr_lookup(self):
        fetch = FakeFetch([("/check-runs", lambda u: runs_payload(GREEN))])
        code, recs = run_watch(fetch, pr=None, ref="deadbeef")
        self.assertEqual(code, 0)
        self.assertFalse(any("/pulls/" in u for u in fetch.calls))


class CliContract(unittest.TestCase):
    def test_bad_args_exit3_not_pending2(self):
        for argv in ([], ["--pr", "1", "--ref", "x"],
                     ["--pr", "1", "--interval", "0"]):
            with self.assertRaises(SystemExit) as cm:
                w.main(argv)
            self.assertEqual(cm.exception.code, 3, argv)


if __name__ == "__main__":
    unittest.main(verbosity=2)
