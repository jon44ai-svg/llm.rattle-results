#!/usr/bin/env python3
"""Rule-12 hypotheses checker (s552).

Every experiment write-up must state `## Hypotheses` before it runs
and `## Hypotheses checked` after (CLAUDE rule 12). This is the
mechanical gate for that: presence (heading suffixes allowed, e.g.
`## Hypotheses (written before runs, rule 12)`), order (multi-round
pairs allowed), empty sections, per-hypothesis H-id coverage, and a verdict word in
the checked section. Headings inside fenced code blocks don't count.

Severity: started-but-unchecked, checked-without-before,
out-of-order, duplicate, empty and H-id mismatches are errors.
Neither section present = legacy/pre-rule-12: warning by default
(whole-repo scans stay usable), error under --require-both (the
row-done gate for a new experiment dir). --strict fails on warnings.

Usage:
    python3 check_hypotheses.py <dir-or-file> [...] [--require-both]
                                [--strict] [--json]
Directory args scan README.md in the dir plus */README.md one level
down (dir-per-experiment layout). Exit 0 ok, 1 errors, 2 usage/IO.
Stdlib only, deterministic, no network.
"""

import argparse
import json
import re
import sys
from pathlib import Path

# Optional round prefix: "## Addendum hypotheses", "## Retry
# hypotheses checked" (repo convention for later rounds).
BEFORE_RE = re.compile(
    r"^##\s+(?:\w+\s+)?Hypotheses\b(?!\s+checked\b)", re.IGNORECASE)
CHECKED_RE = re.compile(
    r"^##\s+(?:\w+\s+)?Hypotheses\s+checked\b", re.IGNORECASE)
H2_RE = re.compile(r"^##\s+")
# Hypothesis ids are H1..H99 named as a bullet/table row/line start,
# or followed by a verdict; H1024/H128 are shapes, "s528 H10" is a
# cross-reference to another row, neither is this file's hypothesis.
H_ID_RE = re.compile(
    r"(?m)^\s*(?:[-*|]\s*)?H(\d{1,2})\b(?![\d-])"
    r"|\bH(\d{1,2})\s+(?:held|failed|inconclusive)\b")
H_RANGE_RE = re.compile(r"\bH(\d{1,2})-H(\d{1,2})\b")
H_SLASH_RE = re.compile(r"\bH(\d{1,2})/H(\d{1,2})\b")
VERDICT_RE = re.compile(
    r"\b(held|failed|inconclusive|half-\w+|partial\w*|confirmed|refuted)\b",
    re.IGNORECASE,
)
FENCE_RE = re.compile(r"^\s*(```|~~~)")


def sections(text):
    """Return (before_bodies, checked_bodies, before_idx, checked_idx).

    Bodies are lists of section texts (one per matching heading, so
    duplicates are visible); idx are line numbers of first headings.
    A section runs to the next `## ` heading or EOF. Fenced code
    blocks are skipped entirely.
    """
    lines = text.splitlines()
    headings = []  # (line_idx, kind) kind in {"before","checked","other"}
    in_fence = False
    for i, line in enumerate(lines):
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence or not H2_RE.match(line):
            continue
        if CHECKED_RE.match(line):
            headings.append((i, "checked"))
        elif BEFORE_RE.match(line):
            headings.append((i, "before"))
        else:
            headings.append((i, "other"))

    before, checked = [], []
    before_idx = checked_idx = None
    for pos, (i, kind) in enumerate(headings):
        if kind == "other":
            continue
        end = headings[pos + 1][0] if pos + 1 < len(headings) else len(lines)
        body = "\n".join(lines[i + 1 : end]).strip()
        if kind == "before":
            before.append(body)
            if before_idx is None:
                before_idx = i
        else:
            checked.append(body)
            if checked_idx is None:
                checked_idx = i
    kinds = [k for _, k in headings if k != "other"]
    return before, checked, before_idx, checked_idx, kinds


def h_ids(body):
    ids = {int(a or b) for a, b in H_ID_RE.findall(body)}
    for a, b in H_SLASH_RE.findall(body):
        ids.update((int(a), int(b)))
    for lo, hi in H_RANGE_RE.findall(body):
        if 0 < int(hi) - int(lo) <= 50:
            ids.update(range(int(lo), int(hi) + 1))
    return ids


def check_text(text, require_both=False):
    """Return (errors, warnings): lists of stable problem codes."""
    before, checked, before_idx, checked_idx, kinds = sections(text)
    errors, warnings = [], []

    if not before and not checked:
        (errors if require_both else warnings).append("missing-both")
        return errors, warnings
    # Multi-round write-ups legitimately repeat the pair (addendum,
    # retry, rerun: B C B C, or B B C where one checked covers an
    # addendum). What must hold: first section is a Before, last is
    # a Checked.
    if checked and not before:
        errors.append("missing-before")
    elif kinds and kinds[0] == "checked":
        errors.append("checked-before-hypotheses")
    if before and (not checked or kinds[-1] == "before"):
        errors.append("missing-checked")
    if any(not body for body in before):
        errors.append("empty-before")
    if any(not body for body in checked):
        errors.append("empty-checked")

    if before and checked:
        before_ids = h_ids("\n".join(before))
        checked_ids = h_ids("\n".join(checked))
        if before_ids:
            for n in sorted(before_ids - checked_ids):
                errors.append(f"h{n}-not-checked")
            for n in sorted(checked_ids - before_ids):
                errors.append(f"h{n}-not-preregistered")
        if not VERDICT_RE.search("\n".join(checked)):
            warnings.append("no-verdict-word")
    return errors, warnings


def collect(paths):
    """Expand dir/file args to a sorted, de-duplicated file list."""
    files, seen = [], set()
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            candidates = [p]
        elif p.is_dir():
            candidates = []
            if (p / "README.md").is_file():
                candidates.append(p / "README.md")
            candidates += sorted(p.glob("*/README.md"))
        else:
            raise FileNotFoundError(raw)
        for c in candidates:
            key = str(c.resolve())
            if key not in seen:
                seen.add(key)
                files.append(c)
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", help="Markdown files or dirs to scan")
    ap.add_argument("--require-both", action="store_true",
                    help="neither section present is an error (new-dir gate)")
    ap.add_argument("--strict", action="store_true",
                    help="warnings also fail the run")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--exclude", action="append", default=[], metavar="SUBSTR",
                    help="skip files whose path contains SUBSTR (repeatable)")
    args = ap.parse_args(argv)

    try:
        files = [f for f in collect(args.paths)
                 if not any(x in str(f) for x in args.exclude)]
    except FileNotFoundError as e:
        print(f"error: no such file or dir: {e}", file=sys.stderr)
        return 2
    if not files:
        print("error: no README.md found under given paths", file=sys.stderr)
        return 2

    results = []
    for f in files:
        errors, warnings = check_text(
            f.read_text(encoding="utf-8", errors="replace"),
            require_both=args.require_both,
        )
        results.append({"file": str(f), "errors": errors, "warnings": warnings})

    n_err = sum(len(r["errors"]) for r in results)
    n_warn = sum(len(r["warnings"]) for r in results)
    n_both = sum(1 for r in results
                 if not {"missing-both", "missing-before", "missing-checked"}
                 & set(r["errors"] + r["warnings"]))
    summary = {"files": len(results), "both_sections": n_both,
               "errors": n_err, "warnings": n_warn}

    if args.json:
        print(json.dumps({"summary": summary, "results": results}, indent=2))
    else:
        for r in results:
            for code in r["errors"]:
                print(f"ERROR {r['file']}: {code}")
            for code in r["warnings"]:
                print(f"warn  {r['file']}: {code}")
        print(f"checked {summary['files']} files: {n_both} with both sections, "
              f"{n_err} errors, {n_warn} warnings")

    if n_err or (args.strict and n_warn):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
