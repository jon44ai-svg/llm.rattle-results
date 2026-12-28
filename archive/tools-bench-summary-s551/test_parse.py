#!/usr/bin/env python3
"""s551 tests: one fixture per dialect + mismatch detection."""
import unittest
from pathlib import Path
import parse as P

ROOT = Path(__file__).resolve().parent.parent


def one(line):
    recs = P.parse_line("fixture", 1, line)
    assert len(recs) == 1, recs
    return recs[0]


class Dialects(unittest.TestCase):
    def test_label_colon_fair6(self):
        r = one("[VM t1] A_kvauto pp: vals=[60.83, 65.75, 66.02] median=65.75")
        self.assertEqual((r["kind"], r["dialect"], r["arm"], r["metric"]),
                         ("arm-metric", "label-colon", "A_kvauto", "pp"))
        self.assertEqual(r["mismatches"], [])

    def test_vals_by_round_spread_fair5(self):
        r = one("[t1] ggml pp: vals_by_round=[122.01, 121.41, 124.41] "
                "median=122.01 best=124.41 min=121.41 spread=2.5%")
        self.assertEqual(r["dialect"], "vals_by_round")
        self.assertEqual(r["mismatches"], [])

    def test_no_colon_decode2(self):
        r = one("[VM t1] shipped tg vals=[29.95, 31.9, 31.48] median=31.48")
        self.assertEqual(r["dialect"], "no-colon")
        self.assertEqual(r["mismatches"], [])

    def test_arm_in_label_s446(self):
        r = one("[VM E_t1] pp: vals=[59.44, 65.29, 63.85] median=63.85")
        self.assertEqual((r["dialect"], r["arm"]), ("arm-in-label", "E_t1"))

    def test_bare_fair(self):
        r = one("prebuilt pp: vals=[117.73, 121.98, 113.5] median=117.73 "
                "best=121.98 min=113.50")
        self.assertEqual((r["dialect"], r["label"]), ("bare", None))
        self.assertEqual(r["mismatches"], [])

    def test_ratio_paired_and_median_only(self):
        r = one("[VM t1] ratio A/C pp: median=0.5471 "
                 "paired=[0.5093, 0.5276, 0.5494] paired_median=0.5276")
        self.assertEqual((r["kind"], r["dialect"]), ("ratio", "ratio-paired"))
        self.assertEqual(r["mismatches"], [])
        r = one("[t1] ratio v17orig/v17rep pp: median_ratio=1.1239")
        self.assertEqual(r["dialect"], "ratio-median-only")

    def test_ratio_no_ratio_word_s446(self):
        r = one("[VM paired] E/G_t1 tg: paired=[0.7981, 0.8026, 0.8033] "
                 "paired_median=0.8026")
        self.assertEqual((r["kind"], r["arm"]), ("ratio", "E/G_t1"))

    def test_meta_and_series_and_ctx_and_run(self):
        self.assertEqual(one("gen_sha A/B: ['6f9867799d6f']")["kind"], "meta")
        self.assertEqual(one("load_before_1m: ['2.54', '2.37']")["kind"],
                         "meta")
        r = one("[VM t1] kv=f32 tg degradation ctx512/ctx128 "
                "per-round=[1.5828] median=1.5828")
        self.assertEqual(r["kind"], "series")
        recs = P.parse_line("f", 1, "[VM t1] ctx=128 kv=f32 pp=[6.94, 6.3] "
                            "tg=[3.14, 2.29] tg_median=2.71 pp_median=6.62 "
                            "gen_sha=['ff4a1374eb22']")
        self.assertEqual([x["metric"] for x in recs], ["pp", "tg"])
        self.assertTrue(all(not x["mismatches"] for x in recs))
        r = one("[VM t1] S1: wall=40.01s pp=11.13 dec=7.4 "
                "gen_sha=c1997b6ee51b")
        self.assertEqual(r["kind"], "run")

    def test_unparsed_not_dropped(self):
        r = one("bucket   %med   %range   ms/unit")
        self.assertEqual(r["kind"], "unparsed")

    def test_mismatch_detected(self):
        r = one("[VM t1] A pp: vals=[10.0, 20.0, 30.0] median=25.00")
        self.assertTrue(r["mismatches"])
        r = one("[VM t1] ratio A/C pp: paired=[0.5, 0.6] paired_median=0.9")
        self.assertTrue(r["mismatches"])

    def test_cross_check_ratio_vs_arms(self):
        lines = ["[VM t1] A pp: vals=[50.0, 60.0] median=55.00",
                 "[VM t1] C pp: vals=[100.0, 120.0] median=110.00",
                 "[VM t1] ratio A/C pp: median_ratio=0.9000 "
                 "paired=[0.5, 0.5] paired_median=0.5"]
        recs = [r for i, l in enumerate(lines, 1)
                for r in P.parse_line("f", i, l)]
        P.cross_check(recs)
        self.assertTrue(recs[2]["mismatches"])  # 55/110=0.5, not 0.9


    def test_paired_metric_list_dialect_s470_s503(self):
        r = one("[VM t1] paired b/a pp=[0.87, 0.98, 1.14] "
                "median=0.98 mean=1.00")
        self.assertEqual((r["kind"], r["arm"], r["metric"]),
                         ("ratio", "b/a", "pp"))
        self.assertEqual(r["mismatches"], [])
        r = one("[VM t1] ctx=128 paired f16/f32 tg=[0.7229, 0.6201] "
                "median=0.6715")
        self.assertEqual(r["arm"], "ctx128_f16/f32")
        self.assertEqual(r["mismatches"], [])

    def test_ratio_median_is_paired_median_s496(self):
        lines = ["[VM t1] ship tg: vals=[4.5, 3.94] median=4.2200",
                 "[VM t1] dfact tg: vals=[7.51, 4.53] median=6.0200",
                 "[VM t1] ratio dfact/ship tg: paired=[1.6689, 1.1497] "
                 "median=1.4093"]
        recs = [r for i, l in enumerate(lines, 1)
                for r in P.parse_line("f", i, l)]
        P.cross_check(recs)
        self.assertTrue(all(not r["mismatches"] for r in recs))

    def test_cross_check_label_aware_fair4(self):
        lines = ["[t1] ggml pp: vals=[100.0] median=100.00",
                 "[t1] a pp: vals=[50.0] median=50.00",
                 "[t2] ggml pp: vals=[200.0] median=200.00",
                 "[t2] a pp: vals=[50.0] median=50.00",
                 "[t2] ratio a/ggml pp: median_ratio=0.2500 "
                 "paired=[0.25] paired_median=0.25"]
        recs = [r for i, l in enumerate(lines, 1)
                for r in P.parse_line("f", i, l)]
        P.cross_check(recs)
        self.assertTrue(all(not r["mismatches"] for r in recs))


class Corpus(unittest.TestCase):
    def test_corpus_smoke(self):
        files = P.collect([str(ROOT)])
        # collect() recurses; restrict to the pre-registered depth<=2 set
        files = [f for f in files if len(f.relative_to(ROOT).parts) <= 2]
        if not files:
            self.skipTest("no corpus")
        recs = [r for f in files for r in P.parse_file(f)]
        self.assertGreater(len(recs), 100)
        kinds = {r["kind"] for r in recs}
        self.assertIn("arm-metric", kinds)
        self.assertIn("ratio", kinds)


if __name__ == "__main__":
    unittest.main()
