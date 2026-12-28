#!/usr/bin/env python3
"""[VM] tests for s554 S1-S6 (hypotheses: README.md). Stdlib only.
Run: python3 test_pin_prep.py"""
import json, os, stat, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pin_prep as P

FAKE = """#!/usr/bin/env python3
import sys
if "--help" in sys.argv:
    print(%r)
    sys.exit(0)
print("| model | size | params | backend | threads | test | t/s |")
print("| pp128 | 100.00 ± 1.00 |")
print("| tg128 | 25.00 ± 0.50 |")
"""
HELP_WITH = "  -C, --cpu-mask <hex,hex>  (default: 0x0)\n  --cpu-strict <0|1>"
HELP_WITHOUT = "  -t, --threads <n>  (default: 4)"

def fixture(tmp, help_text=HELP_WITH, model_bytes=b"GGUF" + b"\0" * 64):
    bench = os.path.join(tmp, "llama-bench")
    with open(bench, "w") as f:
        f.write(FAKE % help_text)
    os.chmod(bench, os.stat(bench).st_mode | stat.S_IEXEC)
    model = os.path.join(tmp, "Qwen3-0.6B-Q4_K_M.gguf")
    with open(model, "wb") as f:
        f.write(model_bytes)
    return bench, model

def run_cli(tmp, bench, model, extra=()):
    out = os.path.join(tmp, "out")
    rc = P.main(["--llama-bench", bench, "--model", model,
                 "--outdir", out, "--big", "1", "--little", "0",
                 "--rounds", "1", "--label", "VM"] + list(extra))
    return rc, out

def test_s1_mask_hex():
    assert P.mask_hex([6, 7]) == "0xc0"
    assert P.mask_hex([0, 1, 6, 7]) == "0xc3"
    assert P.mask_hex(list(range(8))) == "0xff"
    assert P.mask_hex([0]) == "0x1"
    class A: llama_bench = "lb"; model = "m"; pp = 128; tg = 128
    unp = {"name": "G_unp4", "threads": 4, "mask": None}
    cmd = P.ggml_cmd(A, unp, native_mask=True)
    assert "-C" not in cmd and "--cpu-strict" not in cmd
    pin = {"name": "G_mix4", "threads": 4, "mask": [0, 1, 6, 7]}
    cmd = P.ggml_cmd(A, pin, native_mask=True)
    assert cmd[cmd.index("-C") + 1] == "0xc3"
    assert cmd[cmd.index("--cpu-strict") + 1] == "1"
    assert "-C" not in P.ggml_cmd(A, pin, native_mask=False)

def test_s2_ggml_only_and_preflight_refusals():
    with tempfile.TemporaryDirectory() as tmp:
        bench, model = fixture(tmp)
        rc, out = run_cli(tmp, bench, model)  # no engine-bin, no ids
        assert rc == 0, rc
        recs = [json.loads(l) for l in open(os.path.join(out, "results.jsonl"))]
        assert recs and all(r["pp"] == 100.0 and r["tg"] == 25.0
                            for r in recs)
        assert os.path.isfile(os.path.join(out, "summary.txt"))
    with tempfile.TemporaryDirectory() as tmp:
        bench, model = fixture(tmp)
        rc, out = run_cli(tmp, bench, os.path.join(tmp, "missing.gguf"))
        assert rc == 2 and not os.path.exists(
            os.path.join(out, "results.jsonl"))
    with tempfile.TemporaryDirectory() as tmp:
        bench, model = fixture(tmp, model_bytes=b"NOPE" + b"\0" * 64)
        rc, _ = run_cli(tmp, bench, model)
        assert rc == 2  # non-GGUF refused preflight
    with tempfile.TemporaryDirectory() as tmp:
        # Foreign-arch ELF: aarch64 header on x86-64 VM (or vice versa).
        bench, model = fixture(tmp)
        foreign = 183 if P.host_arch() == "x86-64" else 62
        with open(bench, "wb") as f:
            f.write(b"\x7fELF\x02\x01\x01" + b"\0" * 9 +
                    foreign.to_bytes(2, "little") + b"\0" * 8)
        rc, _ = run_cli(tmp, bench, model)
        assert rc == 2  # refused, never exec-probed

def test_s3_cpu_mask_feature_detect():
    with tempfile.TemporaryDirectory() as tmp:
        bench, model = fixture(tmp, help_text=HELP_WITH)
        assert P.detect_native_mask(bench) is True
        rc, out = run_cli(tmp, bench, model)
        assert rc == 0
        recs = [json.loads(l) for l in open(os.path.join(out, "results.jsonl"))]
        assert all(r["cpu_mask_native"] for r in recs)
        pinned = [r for r in recs if r["mask"]]
        run_txt = open(os.path.join(
            out, "run_r1p1_%s.txt" % pinned[0]["arm"])).read() \
            if pinned else ""
        assert "-C" in run_txt or any(
            "-C" in open(os.path.join(out, f)).read()
            for f in os.listdir(out) if f.startswith("run_"))
    with tempfile.TemporaryDirectory() as tmp:
        bench, model = fixture(tmp, help_text=HELP_WITHOUT)
        assert P.detect_native_mask(bench) is False
        rc, out = run_cli(tmp, bench, model)
        assert rc == 0
        recs = [json.loads(l) for l in open(os.path.join(out, "results.jsonl"))]
        assert all(not r["cpu_mask_native"] for r in recs)
        assert all("-C" not in open(os.path.join(out, f)).read()
                   for f in os.listdir(out) if f.startswith("run_"))

def test_s4_resume_fingerprint():
    with tempfile.TemporaryDirectory() as tmp:
        bench, model = fixture(tmp)
        rc, out = run_cli(tmp, bench, model)
        assert rc == 0
        n1 = len(open(os.path.join(out, "results.jsonl")).readlines())
        rc, _ = run_cli(tmp, bench, model)  # same fingerprint: skip all
        assert rc == 0
        assert len(open(os.path.join(out, "results.jsonl")).readlines()) == n1
        with open(model, "ab") as f:  # changed model -> re-run
            f.write(b"x")
        rc, _ = run_cli(tmp, bench, model)
        assert rc == 0
        assert len(open(os.path.join(out, "results.jsonl")).readlines()) > n1

def test_s5_decision_summary():
    def rec(arm, rnd, pp, tg):
        return {"arm": arm, "round": rnd, "pp": pp, "tg": tg, "rc": 0}
    results = []
    for rnd in (1, 2):
        results += [rec("G_big1", rnd, 100.0, 20.0),
                    rec("G_lit1", rnd, 55.0, 16.0),   # r = 0.55
                    rec("G_big2", rnd, 200.0, 30.0),
                    rec("G_mix4", rnd, 220.0, 36.0),  # mix4/big2 = 1.10
                    rec("G_unp4", rnd, 200.0, 36.0),  # pp 1.10 tg 1.00
                    rec("G_lit4", rnd, 220.0, 33.0)]
    s = P.summarize(results, "VM")
    assert "r = lit1/big1 pp = 0.5500" in s, s
    assert "straggler mix4/big2 pp: model(r)=1.1000 measured=1.1000" in s
    assert "straggler lit4/mix4 pp: model(r)=1.0000 measured=1.0000" in s
    assert "H2 pinning t4: mix4/unp4 pp=1.1000 tg=1.0000 -> PASS" in s
    # Regression veto: pp passes, tg regresses >1% -> FAIL.
    for r in results:
        if r["arm"] == "G_mix4":
            r["tg"] = 35.0  # 35/36 = 0.9722
    s = P.summarize(results, "VM")
    assert "-> FAIL" in s, s
    # Thermal decay: round2 pp halved on every arm -> 0.5000.
    for r in results:
        if r["round"] == 2:
            r["pp"] /= 2
    s = P.summarize(results, "VM")
    assert "thermal decay last/first pp median=0.5000" in s, s

def test_s6_plan_purity_and_lock():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out")
        rc = P.main(["--dry-run", "--outdir", out, "--big", "6,7",
                     "--little", "0-5"])
        assert rc == 0 and not os.path.exists(out)
        bench, model = fixture(tmp)
        os.makedirs(os.path.join(out, ".lock"))
        with open(os.path.join(out, ".lock", "holder"), "w") as f:
            f.write("pid=99999 started=test")
        rc = P.main(["--llama-bench", bench, "--model", model,
                     "--outdir", out, "--big", "1", "--little", "0",
                     "--rounds", "1"])
        assert rc == 4
        assert not os.path.exists(os.path.join(out, "results.jsonl"))

if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print("all s554 VM tests pass (%d/%d)" % (len(tests), len(tests)))
