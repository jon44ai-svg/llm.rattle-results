"""s115 synthetic QA harness: greedy regression QA over token-id prompts.

Synthetic random weights know nothing, so this is determinism /
regression QA (prompt -> greedy ids -> gen_sha vs committed fixture),
plus the substring/regex scorer that transfers to real-file QA
(bench-qa semantics). Knowledge QA stays gated on an authorised
Qwen4 download.

Run:  python3 -I qwen4-synth-s115/qa.py            # check vs fixture
      python3 -I qwen4-synth-s115/qa.py --write    # regenerate fixture
"""
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Model

PROMPTS = [
    [1, 40, 17, 99, 3],
    [2, 7, 7, 7, 7, 7],
    [100, 101, 102, 103],
    [5, 5, 6, 6, 7, 7, 8, 8],
    [127, 0, 64, 32, 16],
    [42],
]
GEN = 16
FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "qa_fixture.json")


def gen_sha(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:12]


def score_answer(text, expect_any=(), expect_regex=()):
    """bench-qa scorer: any case-insensitive substring, or regex hit."""
    low = text.lower()
    if any(s.lower() in low for s in expect_any):
        return True
    return any(re.search(r, text) for r in expect_regex)


def run_qa(model):
    rows = []
    for prompt in PROMPTS:
        ids = model.generate(prompt, GEN)
        rows.append(dict(prompt=prompt, gen=ids, gen_sha=gen_sha(ids)))
    return rows


def main():
    model = Model()
    rows = run_qa(model)
    rows2 = run_qa(Model())  # fresh weights from seed: determinism
    deterministic = rows == rows2
    print(f"determinism across fresh models: {deterministic}")
    for r in rows:
        print(f"prompt={r['prompt']} gen={r['gen']} gen_sha={r['gen_sha']}")

    scorer_cases = [
        ("The capital is Paris.", ("paris",), (), True),
        ("The capital is Paris.", ("london", "paris"), (), True),
        ("The capital is Paris.", ("london",), (), False),
        ("symbol Au here", (), (r"\bAu\b",), True),
        ("symbol au here", (), (r"\bAu\b",), False),
        ("", ("x",), (), False),
    ]
    scorer_ok = all(score_answer(t, a, r) == want
                    for t, a, r, want in scorer_cases)
    print(f"scorer unit cases: {sum(score_answer(t, a, r) == w for t, a, r, w in scorer_cases)}/{len(scorer_cases)}")

    if "--write" in sys.argv:
        with open(FIXTURE, "w") as f:
            json.dump(rows, f, indent=1)
        print(f"fixture written: {FIXTURE}")
        return 0 if deterministic and scorer_ok else 1

    with open(FIXTURE) as f:
        fixture = json.load(f)
    match = sum(1 for a, b in zip(rows, fixture) if a == b)
    print(f"fixture match: {match}/{len(fixture)}")
    ok = deterministic and scorer_ok and match == len(fixture) == len(rows)
    print("QA PASS" if ok else "QA FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
