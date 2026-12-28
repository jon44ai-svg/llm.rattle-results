#!/usr/bin/env python3
"""s111 Qwen3.8 QA harness (synthetic-ready, no download).

Modes (exactly one):
  --stub perfect|empty          synthetic answers, no model/engine
  --answers FILE.json           {question_id: answer_text}
  --engine LABEL=PATH [...]     future real engine, bench-qa CLI contract;
                                requires --model PATH (must already exist;
                                this harness never downloads anything)

Questions: ../bench-qa/questions.json (30 static prompts) unless
--questions overrides. Scoring = bench-qa semantics via qwen38_ref.qa_score
(expect_any case-insensitive substring, expect_regex case-sensitive).
Exit 0 = completed run (pass rate is data); 1 = --min-pass shortfall;
2 = harness error (bad questions/answers, missing model/engine,
unparseable engine output). Prints one JSON summary object.
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwen38_ref as R

DEFAULT_QUESTIONS = os.path.join(HERE, "..", "bench-qa", "questions.json")


class HarnessError(Exception):
    pass


def load_questions(path):
    try:
        data = json.load(open(path))
        qs = data["questions"]
    except Exception as e:
        raise HarnessError(f"questions unreadable {path}: {e}")
    if not isinstance(qs, list) or not qs:
        raise HarnessError("questions: empty/not a list")
    seen = set()
    for q in qs:
        for key in ("id", "category", "prompt"):
            if not q.get(key):
                raise HarnessError(f"question missing {key}: {q!r}")
        if q["id"] in seen:
            raise HarnessError(f"duplicate question id {q['id']}")
        seen.add(q["id"])
        if not q.get("expect_any") and not q.get("expect_regex"):
            raise HarnessError(f"question {q['id']}: no expect_any/expect_regex")
        for pat in q.get("expect_regex", []):
            try:
                re.compile(pat)
            except re.error as e:
                raise HarnessError(f"question {q['id']}: bad regex {pat!r}: {e}")
    return qs


def stub_answers(qs, kind):
    if kind == "empty":
        return {q["id"]: "" for q in qs}
    out = {}
    for q in qs:  # perfect: first expect_any, else regex minus \b anchors
        if q.get("expect_any"):
            out[q["id"]] = q["expect_any"][0]
        else:
            out[q["id"]] = q["expect_regex"][0].replace(r"\b", "")
    return out


def score(qs, answers):
    passed, total, per_cat = R.qa_score(qs, answers)
    failing = []
    for q in qs:
        one, _, _ = R.qa_score([q], answers)
        if not one:
            failing.append(q["id"])
    return {"passed": passed, "total": total,
            "per_category": {k: v for k, v in sorted(per_cat.items())},
            "failing": failing}


def run_engine(binary, model, prompt, a):
    cmd = []
    if a.cpu:
        cmd += ["taskset", "-c", a.cpu]
    cmd += [binary, model, "--prompt", prompt, "--gen", str(a.gen),
            "--temp", a.temp, "--seed", a.seed, "--top-k", a.top_k]
    cmd += shlex.split(a.extra)
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=a.timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise HarnessError(f"engine run failed: {e}")
    log = out.stdout + out.stderr
    if out.returncode != 0:
        raise HarnessError(f"engine rc={out.returncode}: {log[-1000:]}")
    gen, text, inside = [], [], False
    for ln in log.splitlines():
        if ln.startswith("gen "):
            try:
                gen.append(int(ln.split()[2]))
            except (IndexError, ValueError):
                raise HarnessError(f"unparseable gen line: {ln!r}")
        if ln == "text_begin":
            inside = True
        elif ln == "text_end":
            inside = False
        elif inside:
            text.append(ln)
    if not gen or not text:
        raise HarnessError(f"unparseable engine output: {log[-1000:]}")
    return gen, "\n".join(text).strip()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--questions", default=DEFAULT_QUESTIONS)
    p.add_argument("--stub", choices=["perfect", "empty"])
    p.add_argument("--answers")
    p.add_argument("--engine", action="append", default=[],
                   metavar="LABEL=PATH")
    p.add_argument("--model", help="required with --engine; must exist")
    p.add_argument("--gen", type=int, default=48)
    p.add_argument("--temp", default="0")
    p.add_argument("--seed", default="42")
    p.add_argument("--top-k", default="40")
    p.add_argument("--cpu", default="", help="taskset cpu; empty = none")
    p.add_argument("--extra", default="")
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--min-pass", type=int, default=None)
    a = p.parse_args(argv)
    modes = bool(a.stub) + bool(a.answers) + bool(a.engine)
    if modes != 1:
        print("exactly one of --stub/--answers/--engine required",
              file=sys.stderr)
        return 2
    try:
        qs = load_questions(a.questions)
        summary = {"questions": len(qs), "synthetic": not a.engine}
        if a.stub:
            summary["mode"] = f"stub:{a.stub}"
            summary.update(score(qs, stub_answers(qs, a.stub)))
        elif a.answers:
            try:
                answers = json.load(open(a.answers))
            except Exception as e:
                raise HarnessError(f"answers unreadable: {e}")
            if not isinstance(answers, dict) or not all(
                    isinstance(v, str) for v in answers.values()):
                raise HarnessError("answers must be {id: text} object")
            summary["mode"] = "answers"
            summary.update(score(qs, answers))
        else:
            if not a.model or not os.path.isfile(a.model):
                raise HarnessError(
                    f"model missing (no download performed): {a.model}")
            engines = []
            for spec in a.engine:
                label, _, path = spec.partition("=")
                if not label or not path:
                    raise HarnessError(f"--engine needs LABEL=PATH: {spec!r}")
                path = os.path.expanduser(path)
                if not os.access(path, os.X_OK):
                    raise HarnessError(f"engine not executable: {path}")
                engines.append((label, path))
            summary["mode"] = "engine"
            summary["model"] = a.model
            summary["engines"] = {}
            all_gen = {}
            for label, binary in engines:
                answers, gens, shas = {}, {}, {}
                for q in qs:
                    gen, text = run_engine(binary, a.model, q["prompt"], a)
                    answers[q["id"]] = text
                    gens[q["id"]] = gen
                    shas[q["id"]] = hashlib.sha256(
                        ",".join(map(str, gen)).encode()).hexdigest()[:12]
                all_gen[label] = gens
                entry = score(qs, answers)
                entry["gen_sha"] = shas
                summary["engines"][label] = entry
            first = engines[0][0]
            summary.update({k: summary["engines"][first][k]
                            for k in ("passed", "total", "failing")})
            if len(engines) > 1:
                agree = {}
                for label, _ in engines[1:]:
                    ok = tot = exact = 0
                    for q in qs:
                        g0 = all_gen[first][q["id"]]
                        g1 = all_gen[label][q["id"]]
                        m, n = R.gen_agreement(g0, g1)
                        ok += m; tot += n; exact += g0 == g1
                    agree[label] = {"gen_agree": ok, "gen_total": tot,
                                    "exact_answers": exact}
                summary["agreement_vs_first"] = agree
    except HarnessError as e:
        print(f"harness error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=1, sort_keys=True))
    if a.min_pass is not None and summary["passed"] < a.min_pass:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
