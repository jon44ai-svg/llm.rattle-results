"""[VM] tests for s180 script hypotheses S1-S4. Run:
python3 -m pytest test_pin_bench.py -q   (or plain python3, see main)"""
import json, os, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pin_bench as pb

def fixture_sysfs(root, freqs):
    for cpu, khz in freqs.items():
        d = os.path.join(root, f"cpu{cpu}", "cpufreq")
        os.makedirs(d)
        with open(os.path.join(d, "cpuinfo_max_freq"), "w") as f:
            f.write(f"{khz}\n")

def test_s2_topology_7050():
    with tempfile.TemporaryDirectory() as td:
        fixture_sysfs(td, {**{c: 2000000 for c in range(6)},
                           6: 2600000, 7: 2600000})
        big, little, _ = pb.detect_topology(td)
        assert big == [6, 7] and little == [0, 1, 2, 3, 4, 5]
        arms = pb.build_arms(big, little, with_ggml=True)
        names = [a["name"] for a in arms]
        assert names == ["big1", "lit1", "big2", "unp2", "mix4", "unp4",
                         "lit4", "mix6", "all8",
                         "G_big2", "G_unp4", "G_mix4", "G_all8"]
        by = {a["name"]: a for a in arms}
        assert by["mix4"]["mask"] == [0, 1, 6, 7]
        assert by["mix6"]["mask"] == [0, 1, 2, 3, 6, 7]
        assert by["all8"]["threads"] == 8 and by["unp4"]["mask"] is None

def test_s2_homogeneous_degrades():
    with tempfile.TemporaryDirectory() as td:
        fixture_sysfs(td, {c: 3000000 for c in range(4)})
        big, little, _ = pb.detect_topology(td)
        assert big == [] and little == [0, 1, 2, 3]
        assert [a["name"] for a in pb.build_arms(big, little)] == \
            ["unp1", "unp2", "unp4"]

def test_s1_affinity_probe():
    n = os.cpu_count() or 1
    assert pb.probe_mask([0]) == [0]
    if n >= 4:
        assert pb.probe_mask([1, 3]) == [1, 3]
    assert pb.probe_mask([999]) is None  # invalid mask refuses, no crash

def test_s3_parse():
    eng = ("gen 0 9707 x\ngen 1 25 y\n"
           "timing prefill_tokens=128 prefill_s=1.28 prefill_tok_s=100.0 "
           "decode_steps=128 decode_s=6.4 decode_tok_s=20.0\n")
    r = pb.parse_engine(eng)
    assert r["pp"] == 100.0 and r["tg"] == 20.0 and r["gen_n"] == 2
    assert r["gen_sha"] == pb.parse_engine(eng)["gen_sha"]
    gg = "| qwen3 | 396 MiB | 0.6 B | CPU | 4 | pp128 | 116.17 ± 1.0 |\n" \
         "| qwen3 | 396 MiB | 0.6 B | CPU | 4 | tg128 | 24.54 ± 0.5 |\n"
    g = pb.parse_ggml(gg)
    assert g["pp"] == 116.17 and g["tg"] == 24.54

def test_s3_summary_paired():
    res = []
    for rnd, (b, u) in enumerate([(110.0, 100.0), (99.0, 90.0)], 1):
        res.append({"arm": "big2", "round": rnd, "rc": 0, "pp": b,
                    "tg": b / 5, "gen_sha": "abc"})
        res.append({"arm": "unp2", "round": rnd, "rc": 0, "pp": u,
                    "tg": u / 5, "gen_sha": "abc"})
    s = pb.summarize(res, "VM")
    assert "big2/unp2 pp: paired=[1.1, 1.1] paired_median=1.1000" in s
    assert "gen_sha set: ['abc']" in s

FAKE_ENGINE = """import sys
print("gen 0 9707 x")
print("gen 1 25 y")
print("timing prefill_tokens=128 prefill_s=1.0 prefill_tok_s=128.0 "
      "decode_steps=128 decode_s=6.4 decode_tok_s=20.0")
"""

def test_s3_resume_and_s4_dryrun():
    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(here, "pin_bench.py")
    with tempfile.TemporaryDirectory() as td:
        fake = os.path.join(td, "fake_engine.py")
        open(fake, "w").write(FAKE_ENGINE)
        model = os.path.join(td, "m.gguf"); open(model, "wb").write(b"x")
        out = os.path.join(td, "out")
        # VM-shaped topology (big=2,3 little=0,1) so the pinned arm
        # really runs under affinity here; 7050 shape is S2's fixture.
        base = [sys.executable, script, "--big", "2,3", "--little", "0,1",
                "--arms", "big2,unp2", "--rounds", "2",
                "--engine-bin", f"{sys.executable} {fake}",
                "--model", model, "--ids", "1,2,3", "--outdir", out,
                "--label", "VM"]
        dry = subprocess.run(base + ["--dry-run"], capture_output=True,
                             text=True)
        assert dry.returncode == 0 and "dry-run" in dry.stdout
        assert not os.path.exists(out)
        r1 = subprocess.run(base, capture_output=True, text=True)
        assert r1.returncode == 0, r1.stdout + r1.stderr
        rows = [json.loads(l) for l in open(os.path.join(out,
                                                         "results.jsonl"))]
        assert len(rows) == 4 and all(r["pp"] == 128.0 for r in rows)
        r2 = subprocess.run(base, capture_output=True, text=True)
        assert r2.returncode == 0 and "4 done, 0 to run" in r2.stdout
        rows2 = open(os.path.join(out, "results.jsonl")).readlines()
        assert len(rows2) == 4  # resume appended nothing

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"PASS {name}")
    print("all s180 VM tests pass")
