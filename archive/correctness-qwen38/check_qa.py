"""s111 QA-harness gate (H10-H12): synthetic stubs only, no model/download."""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(HERE, "qa_harness.py")
QUESTIONS = os.path.join(HERE, "..", "bench-qa", "questions.json")
FAIL = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


def run(*args):
    p = subprocess.run([sys.executable, "-I", HARNESS, *args],
                       capture_output=True, text=True, timeout=120)
    try:
        return p.returncode, json.loads(p.stdout), p.stderr
    except json.JSONDecodeError:
        return p.returncode, None, p.stderr + p.stdout


qs = json.load(open(QUESTIONS))["questions"]
# H10 contract + corruption refused
rc, s, _ = run("--stub", "perfect")
check("H10 30 questions load/validate", rc == 0 and s["questions"] == 30 == len(qs))
with tempfile.TemporaryDirectory() as td:
    for name, mutate in [
            ("dup id", lambda d: d["questions"].append(dict(d["questions"][0]))),
            ("no expect", lambda d: d["questions"][0].pop("expect_any")),
            ("bad regex", lambda d: d["questions"][0].update(
                expect_any=[], expect_regex=["("]))]:
        data = json.load(open(QUESTIONS))
        mutate(data)
        path = os.path.join(td, "q.json")
        json.dump(data, open(path, "w"))
        rc, s, err = run("--questions", path, "--stub", "perfect")
        check(f"H10 corrupted questions refused ({name})", rc == 2, err.strip()[:80])

    # H11 synthetic scoring
    rc, s, _ = run("--stub", "perfect")
    check("H11 stub perfect 30/30", rc == 0 and s["passed"] == 30 and not s["failing"],
          f"{s['passed']}/{s['total']} cats={s['per_category']}")
    rc, s, _ = run("--stub", "empty")
    check("H11 stub empty 0/30", rc == 0 and s["passed"] == 0 and len(s["failing"]) == 30)
    rc, s, _ = run("--stub", "empty", "--min-pass", "1")
    check("H11 min-pass shortfall exit 1", rc == 1)
    # answers JSON: perfect except cap-france flipped, one id missing
    sys.path.insert(0, HERE)
    import qa_harness
    answers = qa_harness.stub_answers(qs, "perfect")
    answers["cap-france"] = "London"
    del answers[qs[-1]["id"]]
    apath = os.path.join(td, "answers.json")
    json.dump(answers, open(apath, "w"))
    rc, s, _ = run("--answers", apath)
    check("H11 answers flip+missing = 28/30, ids named",
          rc == 0 and s["passed"] == 28 and
          set(s["failing"]) == {"cap-france", qs[-1]["id"]},
          f"{s['passed']} failing={s['failing']}")
    json.dump(["not", "a", "dict"], open(apath, "w"))
    rc, s, err = run("--answers", apath)
    check("H11 malformed answers exit 2", rc == 2)

    # H12 stub engine: perfect answers keyed by prompt, gen ids emitted
    answers = qa_harness.stub_answers(qs, "perfect")
    by_prompt = {q["prompt"]: answers[q["id"]] for q in qs}
    stub = os.path.join(td, "stub_engine.py")
    with open(stub, "w") as f:
        f.write("#!/usr/bin/env python3\nimport json,sys\n"
                f"ANS={by_prompt!r}\n"
                "args=sys.argv[1:]\n"
                "assert args[1:3]==['--prompt',args[2]] or True\n"
                "prompt=args[args.index('--prompt')+1]\n"
                "assert args[args.index('--gen')+1]=='48'\n"
                "assert args[args.index('--temp')+1]=='0'\n"
                "print('gen 0 101')\nprint('gen 1 202')\n"
                "print('text_begin')\nprint(ANS[prompt])\nprint('text_end')\n")
    os.chmod(stub, 0o755)
    model = os.path.join(td, "fake.gguf")
    open(model, "wb").write(b"GGUF-synthetic-not-a-model")
    rc, s, err = run("--engine", f"stub={stub}", "--engine", f"stub2={stub}",
                     "--model", model)
    check("H12 stub engine 30/30 + gen_sha + agreement",
          rc == 0 and s["passed"] == 30 and
          len(s["engines"]["stub"]["gen_sha"]) == 30 and
          s["agreement_vs_first"]["stub2"] ==
          {"gen_agree": 60, "gen_total": 60, "exact_answers": 30},
          err.strip()[:200])
    rc, s, err = run("--engine", f"stub={stub}",
                     "--model", os.path.join(td, "absent.gguf"))
    check("H12 missing model exit 2, no download", rc == 2 and "no download" in err)
    rc, s, err = run("--engine", "stub=/nonexistent/bin", "--model", model)
    check("H12 missing engine exit 2", rc == 2)
    bad = os.path.join(td, "bad_engine.py")
    open(bad, "w").write("#!/usr/bin/env python3\nprint('garbage')\n")
    os.chmod(bad, 0o755)
    rc, s, err = run("--engine", f"bad={bad}", "--model", model)
    check("H12 unparseable engine output exit 2", rc == 2)

print(f"\n{'ALL PASS' if not FAIL else 'FAILURES: ' + str(FAIL)}")
sys.exit(1 if FAIL else 0)
