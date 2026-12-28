#!/usr/bin/env python3
"""s97 tests: python3 -m unittest test_keepalive -v (in this dir)."""
import pathlib
import subprocess
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import keepalive as k


class HostFence(unittest.TestCase):
    def test_accepts(self):
        for url in ("https://abc.prod.r.colab.dev",
                    "https://abc.prod.r.colab.dev:443/exec",
                    "https://www.googleapis.com",
                    "https://googleapis.com"):
            self.assertTrue(k.validate_endpoint(url), url)

    def test_rejects(self):
        for url in ("https://colab.research.google.com",
                    "https://google.com",
                    "https://x.prod.r.colab.dev.evil.example",
                    "https://evilprod.r.colab.dev",
                    "https://user:pass@abc.prod.r.colab.dev",
                    "http://abc.prod.r.colab.dev",
                    "https://example.com"):
            with self.assertRaises(ValueError, msg=url):
                k.validate_endpoint(url)


class Schedule(unittest.TestCase):
    def test_interval_and_checks_before_deadline(self):  # H1
        for idle in (30.0, 60.0, 90.0):
            events, _ = k.simulate(idle_timeout_min=idle,
                                   max_runtime_min=idle,
                                   outcomes=("fail",),
                                   max_consecutive_fail=99)
            checks = [t for t, a, _ in events if a.startswith("CHECK")]
            self.assertGreaterEqual(
                len([t for t in checks if t < idle]), 3, idle)

    def test_all_fail_checkpoints_by_deadline_minus_lead(self):  # H4
        events, verdict = k.simulate(idle_timeout_min=90.0,
                                     checkpoint_lead_min=10.0,
                                     outcomes=("fail",))
        self.assertEqual(verdict, "checkpoint_and_stop")
        self.assertLessEqual(events[-1][0], 80.0)

    def test_ok_run_hits_hard_cap_never_past_it(self):  # H4
        events, verdict = k.simulate(max_runtime_min=120.0,
                                     outcomes=("ok",))
        self.assertEqual(verdict, "stop_max_runtime")
        self.assertTrue(all(t <= 120.0 for t, _, _ in events))

    def test_recovery_resets_failure_streak(self):
        events, verdict = k.simulate(
            max_runtime_min=60.0,
            outcomes=("fail", "fail", "ok"))
        self.assertEqual(verdict, "stop_max_runtime")

    def test_deterministic_with_jitter(self):  # H5
        a = k.simulate(max_runtime_min=180.0, jitter_min=2.0)
        b = k.simulate(max_runtime_min=180.0, jitter_min=2.0)
        self.assertEqual(a, b)


class DryRunPurity(unittest.TestCase):  # H3
    def test_no_network_imports_or_env_reads(self):
        src = (pathlib.Path(__file__).parent
               / "keepalive.py").read_text()
        for banned in ("import socket", "import urllib", "requests",
                       "http.client", "os.environ", "getenv"):
            self.assertNotIn(banned, src)

    def test_live_refused(self):
        r = subprocess.run(
            [sys.executable, str(pathlib.Path(__file__).parent
                                 / "keepalive.py"), "--live"],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("REFUSED", r.stderr)


if __name__ == "__main__":
    unittest.main()
