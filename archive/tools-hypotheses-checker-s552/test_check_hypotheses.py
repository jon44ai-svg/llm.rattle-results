#!/usr/bin/env python3
"""Fixtures for check_hypotheses.py (s552). Run: python3 -m unittest -v"""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from check_hypotheses import check_text, main

GOOD = """# exp

## Hypotheses

- H1 [VM t1]: decode 26-33 tok/s. Why: prior run.
- H2 [VM t1]: gen_sha unchanged. Why: no numerics change.

## Results

Numbers here.

## Hypotheses checked

| # | predicted | measured | verdict | changes |
|---|---|---|---|---|
| H1 | 26-33 | 30.1 | held | none |
| H2 | same sha | same | held | none |
"""


class CheckText(unittest.TestCase):
    def test_good(self):
        self.assertEqual(check_text(GOOD), ([], []))

    def test_heading_suffix_variants(self):
        text = GOOD.replace("## Hypotheses\n",
                            "## Hypotheses (written before runs, rule 12)\n")
        text = text.replace("## Hypotheses checked\n",
                            "## Hypotheses checked (rule 12)\n")
        self.assertEqual(check_text(text), ([], []))

    def test_missing_checked_is_error(self):
        errors, _ = check_text("# x\n\n## Hypotheses\n\n- H1: a\n")
        self.assertEqual(errors, ["missing-checked"])

    def test_missing_before_is_error(self):
        errors, _ = check_text("# x\n\n## Hypotheses checked\n\nH1 held\n")
        self.assertEqual(errors, ["missing-before"])

    def test_legacy_warns_unless_require_both(self):
        self.assertEqual(check_text("# old\n\nprose\n"),
                         ([], ["missing-both"]))
        self.assertEqual(check_text("# old\n\nprose\n", require_both=True),
                         (["missing-both"], []))

    def test_fenced_headings_do_not_count(self):
        text = "# x\n\n```\n## Hypotheses\n## Hypotheses checked\n```\n"
        self.assertEqual(check_text(text), ([], ["missing-both"]))

    def test_out_of_order(self):
        text = ("## Hypotheses checked\n\nH1 held\n\n"
                "## Hypotheses\n\n- H1: a\n")
        errors, _ = check_text(text)
        self.assertIn("checked-before-hypotheses", errors)

    def test_empty_section(self):
        text = ("## Hypotheses\n\n## Hypotheses\n\n- H1: a\n\n"
                "## Hypotheses checked\n\n| H1 | held |\n")
        errors, _ = check_text(text)
        self.assertEqual(errors, ["empty-before"])

    def test_multi_round_pairs_allowed(self):
        # addendum/retry/rerun write-ups repeat the pair: B C B C,
        # and B B C where one checked section covers an addendum.
        pair = ("## Hypotheses\n\n- H1: a\n\n"
                "## Hypotheses checked\n\n| H1 | held |\n\n")
        self.assertEqual(check_text(pair + pair), ([], []))
        addendum = ("## Hypotheses\n\n- H1: a\n\n"
                    "## Hypotheses (addendum)\n\n- H2: b\n\n"
                    "## Hypotheses checked\n\n| H1 | held |\n| H2 | failed |\n")
        self.assertEqual(check_text(addendum), ([], []))

    def test_trailing_unchecked_round(self):
        text = GOOD + "\n## Hypotheses (rerun)\n\n- H1: again\n"
        errors, _ = check_text(text)
        self.assertEqual(errors, ["missing-checked"])

    def test_range_covers_ids(self):
        text = ("## Hypotheses\n\n- H1: a\n- H2: b\n- H3: c\n\n"
                "## Hypotheses checked\n\n| H1-H3 | inconclusive |\n")
        self.assertEqual(check_text(text), ([], []))

    def test_shapes_and_crossrefs_are_not_ids(self):
        text = ("## Hypotheses\n\n- H1: vocab x H1024, s528 H10 showed x\n\n"
                "## Hypotheses checked\n\n| H1 | H128/ffn160 reject | held |\n")
        self.assertEqual(check_text(text), ([], []))

    def test_h_id_not_checked(self):
        text = GOOD.replace("| H2 | same sha | same | held | none |\n", "")
        errors, _ = check_text(text)
        self.assertEqual(errors, ["h2-not-checked"])

    def test_h_id_not_preregistered(self):
        text = GOOD + "| H3 | ? | ? | failed | ? |\n"
        errors, _ = check_text(text)
        self.assertEqual(errors, ["h3-not-preregistered"])

    def test_round_prefix_headings_and_slash_pair(self):
        text = ("## Hypotheses\n\n- H1: a\n- H2: b\n\n"
                "## Addendum hypotheses (round 2)\n\n- H3: c\n\n"
                "## Hypotheses checked\n\n"
                "| H1/H2 | held |\n| H3 | failed |\n")
        self.assertEqual(check_text(text), ([], []))
        retry = ("## Hypotheses\n\n- H1: a\n\n"
                 "## Hypotheses checked\n\n| H1 | failed |\n\n"
                 "## Retry hypotheses\n\n- H1: again\n\n"
                 "## Retry hypotheses checked\n\n| H1 | held |\n")
        self.assertEqual(check_text(retry), ([], []))

    def test_no_h_ids_no_coverage_judgement(self):
        text = ("## Hypotheses\n\n- decode will hold.\n\n"
                "## Hypotheses checked\n\nIt held.\n")
        self.assertEqual(check_text(text), ([], []))

    def test_no_verdict_word_warns(self):
        text = GOOD.replace("held", "as expected")
        errors, warnings = check_text(text)
        self.assertEqual(errors, [])
        self.assertEqual(warnings, ["no-verdict-word"])

    def test_hypotheses_checked_is_not_before(self):
        # The checked heading must not also satisfy the before check.
        errors, _ = check_text("## Hypotheses checked\n\nH1 held\n")
        self.assertNotIn("missing-checked", errors)


class Main(unittest.TestCase):
    def run_main(self, files, *flags):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rel, text in files.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text)
            out = io.StringIO()
            with redirect_stdout(out):
                code = main([str(root), *flags])
            return code, out.getvalue()

    def test_dir_scan_exit_0(self):
        code, out = self.run_main({"exp/README.md": GOOD})
        self.assertEqual(code, 0)
        self.assertIn("1 with both sections, 0 errors", out)

    def test_error_exit_1(self):
        code, out = self.run_main(
            {"exp/README.md": "## Hypotheses\n\n- H1: a\n"})
        self.assertEqual(code, 1)
        self.assertIn("missing-checked", out)

    def test_strict_fails_on_legacy_warning(self):
        files = {"old/README.md": "# old\n"}
        self.assertEqual(self.run_main(files)[0], 0)
        self.assertEqual(self.run_main(files, "--strict")[0], 1)
        self.assertEqual(self.run_main(files, "--require-both")[0], 1)

    def test_json_output(self):
        code, out = self.run_main({"exp/README.md": GOOD}, "--json")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["summary"],
                         {"files": 1, "both_sections": 1,
                          "errors": 0, "warnings": 0})

    def test_exclude_substring(self):
        files = {"exp/README.md": GOOD, "wip/README.md": "# wip\n"}
        code, out = self.run_main(files, "--exclude", "wip", "--strict")
        self.assertEqual(code, 0)
        self.assertIn("checked 1 files", out)

    def test_missing_path_exit_2(self):
        self.assertEqual(main(["/nonexistent-s552"]), 2)


if __name__ == "__main__":
    unittest.main()
