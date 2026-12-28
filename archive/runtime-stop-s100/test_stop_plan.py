"""s100 tests: H1-H6 from README.md. Synthetic ids/hosts only."""
import pathlib
import subprocess
import sys
import unittest

import stop_plan

GOOD = dict(expected_id="m-synthetic-1",
            observed_id="m-synthetic-1",
            list_runtimes="present",
            authorised=True,
            no_job_running=True,
            checkpoint_verified=True,
            discard_authorised=False,
            cache="waived",
            endpoint="https://x.prod.r.colab.dev")


class TestH1FailClosed(unittest.TestCase):
    def test_all_gates_plan(self):
        verdict, lines = stop_plan.plan_stop(**GOOD)
        self.assertEqual(verdict, "PLAN")
        self.assertTrue(any("unassign exactly" in l for l in lines))

    def test_each_gate_removed_refuses_and_names_it(self):
        cases = [
            ({"authorised": False}, "authorised"),
            ({"observed_id": None}, "observed-runtime-id"),
            ({"observed_id": "m-other-2"}, "runtime-id-match"),
            ({"no_job_running": False}, "no-job-running"),
            ({"checkpoint_verified": False}, "checkpoint-verified"),
            ({"cache": "undecided"}, "cache disposition"),
            ({"endpoint": None}, "endpoint"),
            ({"endpoint": "https://colab.research.google.com"},
             "endpoint fence"),
        ]
        for override, needle in cases:
            kw = dict(GOOD, **override)
            verdict, lines = stop_plan.plan_stop(**kw)
            self.assertEqual(verdict, "REFUSE", override)
            self.assertTrue(any(needle in l for l in lines),
                            (override, lines))

    def test_discard_substitutes_for_checkpoint_only(self):
        kw = dict(GOOD, checkpoint_verified=False,
                  discard_authorised=True)
        self.assertEqual(stop_plan.plan_stop(**kw)[0], "PLAN")
        # discard does not substitute for stop authorisation
        kw["authorised"] = False
        self.assertEqual(stop_plan.plan_stop(**kw)[0], "REFUSE")

    def test_each_cache_disposition_accepted(self):
        for cache in ("reexported", "waived", "ghactions"):
            kw = dict(GOOD, cache=cache)
            self.assertEqual(stop_plan.plan_stop(**kw)[0], "PLAN")

    def test_unverifiable_identity_is_unknown_not_plan(self):
        for lr in ("401", "timeout", "unknown"):
            kw = dict(GOOD, list_runtimes=lr)
            self.assertEqual(stop_plan.plan_stop(**kw)[0],
                             "UNKNOWN", lr)


class TestH2H3Classify(unittest.TestCase):
    def test_absent_is_proof(self):
        v, _ = stop_plan.classify("m-synthetic-1", "absent", "404")
        self.assertEqual(v, "STOPPED")

    def test_404_only_is_unknown(self):
        v, lines = stop_plan.classify("m-synthetic-1", "unknown",
                                      "404")
        self.assertEqual(v, "UNKNOWN")
        self.assertTrue(any("expired proxy token" in l
                            for l in lines))

    def test_401_and_timeout_unknown(self):
        for lr in ("401", "timeout"):
            v, _ = stop_plan.classify("m-synthetic-1", lr, "404")
            self.assertEqual(v, "UNKNOWN", lr)

    def test_present_is_not_stopped(self):
        v, _ = stop_plan.classify("m-synthetic-1", "present", "404")
        self.assertEqual(v, "NOT_STOPPED")

    def test_contradictory_evidence_unknown(self):
        v, _ = stop_plan.classify("m-synthetic-1", "absent", "ok")
        self.assertEqual(v, "UNKNOWN")


class TestH4Idempotence(unittest.TestCase):
    def test_already_absent_plan_is_noop_success(self):
        kw = dict(GOOD, list_runtimes="absent", authorised=False,
                  checkpoint_verified=False, cache="undecided",
                  endpoint=None)
        verdict, lines = stop_plan.plan_stop(**kw)
        self.assertEqual(verdict, "ALREADY_STOPPED")
        self.assertFalse(any("unassign exactly" in l
                             for l in lines))

    def test_already_absent_classify_before(self):
        v, _ = stop_plan.classify("m-synthetic-1", "absent", "404",
                                  phase="before")
        self.assertEqual(v, "ALREADY_STOPPED")


class TestH5FenceAndPurity(unittest.TestCase):
    def test_endpoint_allowlist(self):
        for url in ("https://x.prod.r.colab.dev",
                    "https://prod.r.colab.dev",
                    "https://colab.googleapis.com",
                    "https://googleapis.com"):
            stop_plan.validate_endpoint(url)  # no raise
        for url in ("https://colab.research.google.com",
                    "https://google.com",
                    "https://x.prod.r.colab.dev.evil.example",
                    "https://evilprod.r.colab.dev",
                    "https://user@x.prod.r.colab.dev",
                    "http://x.prod.r.colab.dev",
                    "https://example.com"):
            with self.assertRaises(ValueError, msg=url):
                stop_plan.validate_endpoint(url)

    def test_no_network_or_env_surface(self):
        src = pathlib.Path(stop_plan.__file__).read_text()
        for banned in ("import socket", "import urllib",
                       "import requests", "http.client",
                       "import os", "os.environ", "getenv",
                       "subprocess"):
            self.assertNotIn(banned, src)

    def test_live_refused(self):
        r = subprocess.run(
            [sys.executable, stop_plan.__file__, "--live",
             "--expected-runtime-id", "m-synthetic-1"],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("REFUSED", r.stderr)


class TestH6Determinism(unittest.TestCase):
    def run_cli(self):
        return subprocess.run(
            [sys.executable, stop_plan.__file__,
             "--expected-runtime-id", "m-synthetic-1",
             "--observed-runtime-id", "m-synthetic-1",
             "--authorised", "--no-job-running",
             "--checkpoint-verified", "--cache", "waived",
             "--endpoint", "https://x.prod.r.colab.dev"],
            capture_output=True, text=True)

    def test_byte_identical_repeat(self):
        a, b = self.run_cli(), self.run_cli()
        self.assertEqual(a.returncode, 0)
        self.assertEqual(a.stdout, b.stdout)
        self.assertIn("VERDICT PLAN", a.stdout)

    def test_classify_cli_404_only_unknown_exit1(self):
        r = subprocess.run(
            [sys.executable, stop_plan.__file__, "--classify",
             "--expected-runtime-id", "m-synthetic-1",
             "--list-runtimes", "unknown", "--exec-state", "404"],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)
        self.assertIn("VERDICT UNKNOWN", r.stdout)


if __name__ == "__main__":
    unittest.main()
