#!/usr/bin/env python3
"""[VM] tests for s555 bench_harness.py (S1-S6 in README.md).
Run: python3 test_bench_harness.py   (stdlib only, no /tmp: fixtures
under ./test-fixtures-tmp, removed on success unless KEEP=1)."""
import hashlib, json, os, shutil, struct, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_harness as bh

TMP = os.path.join(HERE, "test-fixtures-tmp")
PASS = FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("ok   %s %s" % (name, extra))
    else:
        FAIL += 1
        print("FAIL %s %s" % (name, extra))


def write(path, data, mode="w"):
    with open(path, mode) as f:
        f.write(data)
    return path


# S1 parsers against real bench-fair6 output
fair6 = os.path.join(HERE, "..", "bench-fair6")
eng = bh.parse_engine(open(os.path.join(
    fair6, "run_t1_r1p1_A_kvauto.txt")).read())
check("S1 engine pp/tg", eng["pp"] == 60.83 and eng["tg"] == 30.55, str(eng))
check("S1 engine sha/n", eng["gen_sha"] == "6f9867799d6f"
      and eng["gen_n"] == 128)
check("S1 engine hwm", eng["peak_hwm_kb"] == 873000)
gg = bh.parse_ggml(open(os.path.join(
    fair6, "run_t1_r1p3_C_ggml.txt")).read())
check("S1 ggml pp/tg", gg["pp"] == 119.43 and gg["tg"] == 39.50, str(gg))
check("S1 ggml build/backend", gg["build"] == "7b923e60a (13368)"
      and "libggml-cpu" in (gg["backend"] or ""))
junk = bh.parse_engine("garbage\ngen x y\n")
check("S1 junk -> None", junk["pp"] is None and junk["tg"] is None
      and junk["gen_n"] == 0)
check("S1 junk ggml -> None", bh.parse_ggml("nope")["pp"] is None)

# fixtures: fake engine/ggml scripts, GGUF model, 128 ids
shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(TMP)
model = write(os.path.join(TMP, "model.gguf"), b"GGUF" + b"\0" * 1024, "wb")
ids = write(os.path.join(TMP, "ids.txt"),
            " ".join(str(i) for i in range(128)))
FAKE_ENGINE = '''#!/usr/bin/env python3
import sys
a = sys.argv[1:]
if "--prompt" in a:
    print("text_begin\\nParis is the capital.\\ntext_end")
    for i in range(10):
        print("gen %d %d" % (i, 100 + i))
    print("timing prefill_tokens=40 prefill_s=1.0 prefill_tok_s=40.0 "
          "decode_steps=9 decode_s=0.5 decode_tok_s=20.0 total_s=1.5")
    sys.exit(0)
t = int(a[a.index("--threads") + 1])
gen = int(a[a.index("--gen") + 1])
for i in range(gen):
    print("gen %d %d" % (i, 1000 + i))
print("timing prefill_tokens=128 prefill_s=1.0 prefill_tok_s=%.2f "
      "decode_steps=127 decode_s=1.0 decode_tok_s=%.2f total_s=2.0"
      % (50.0 * t, 20.0 * t))
print("rss stage=end rss_kb=100 hwm_kb=200")
'''
FAKE_GGML = '''#!/usr/bin/env python3
import sys
a = sys.argv[1:]
assert a[a.index("-ngl") + 1] == "0", "ggml must be CPU-only"
t = int(a[a.index("-t") + 1])
print("load_backend: loaded CPU backend from /x/libggml-cpu-test.so")
print("| qwen3 | 372 MiB | 596 M | CPU | %d | pp128 | %.2f ± 0.00 |"
      % (t, 100.0 * t))
print("| qwen3 | 372 MiB | 596 M | CPU | %d | tg128 | %.2f ± 0.00 |"
      % (t, 25.0 * t))
print("build: abc123 (9999)")
'''
engine = write(os.path.join(TMP, "engine"), FAKE_ENGINE)
ggml = write(os.path.join(TMP, "llama-bench"), FAKE_GGML)
os.chmod(engine, 0o755)
os.chmod(ggml, 0o755)
outdir = os.path.join(TMP, "out")
base = ["--engine", engine, "--llama-bench", ggml, "--model", model,
        "--ids-file", ids, "--outdir", outdir, "--label", "VM",
        "--mem-available-kb", str(8 * 1024 * 1024)]


def run_cli(*extra):
    return subprocess.run([sys.executable,
                           os.path.join(HERE, "bench_harness.py")] + list(extra),
                          capture_output=True, text=True)


# S2 plan purity
r = run_cli("plan", "--rounds", "3", *base)
check("S2 plan rc0", r.returncode == 0, r.stdout[-200:] + r.stderr)
check("S2 plan arms/runs", "arms=7 runs=21" in r.stdout
      and "E_t4b" in r.stdout and "-ngl 0" in r.stdout)
check("S2 plan wrote nothing", not os.path.exists(outdir))

# S3 guards
def elf(path, machine):
    head = bytearray(64)
    head[:4] = b"\x7fELF"
    head[5] = 1
    struct.pack_into("<H", head, 18, machine)
    return write(path, bytes(head), "wb")


x86 = elf(os.path.join(TMP, "engine-x86"), 62)
check("S3 elf parse", bh.elf_machine(x86) == "x86-64"
      and bh.elf_machine(engine) == "script"
      and bh.elf_machine(model) == "unknown"
      and bh.elf_machine("/nonexistent") is None)
r = run_cli("verify", "--engine", x86, "--llama-bench", ggml,
            "--model", model, "--ids-file", ids, "--outdir", outdir,
            "--host-arch", "aarch64",
            "--mem-available-kb", str(8 * 1024 * 1024))
check("S3 x86 ELF on aarch64 refused rc3", r.returncode == 3
      and "refusing to exec-probe" in r.stdout, r.stdout)
r = run_cli("verify", "--engine", engine, "--model", "/sdcard/model.gguf",
            "--ids-file", ids, "--outdir", outdir)
check("S3 /sdcard refused rc5", r.returncode == 5, r.stdout)
r = run_cli("verify", *base[:-2], "--mem-available-kb", "1024")
check("S3 low mem refused rc6", r.returncode == 6
      and "MemAvailable" in r.stdout, r.stdout)
bad_ids = write(os.path.join(TMP, "ids3.txt"), "1 2 3")
r = run_cli("verify", "--engine", engine, "--model", model,
            "--ids-file", bad_ids, "--outdir", outdir,
            "--mem-available-kb", str(8 * 1024 * 1024))
check("S3 ids!=128 refused rc2", r.returncode == 2, r.stdout)
check("S3 refusals spawned/wrote nothing", not os.path.exists(outdir))

# S4 e2e go + resume + identity
r = run_cli("go", "--rounds", "2", *base)
check("S4 go rc0", r.returncode == 0, r.stdout[-600:] + r.stderr)
rows = [json.loads(l) for l in open(os.path.join(outdir, "results.jsonl"))]
bench = [x for x in rows if x["arm"] != "verify"]
check("S4 rows", len(rows) == 15 and len(bench) == 14,
      "%d rows" % len(rows))
check("S4 rotation", [x["arm"] for x in bench if x["round"] == 1]
      == ["E_t1", "E_t2", "E_t4", "E_t4b", "G_t1", "G_t2", "G_t4"]
      and [x["arm"] for x in bench if x["round"] == 2][0] == "E_t2")
check("S4 one gen_sha", len({x["gen_sha"] for x in bench
                             if x["gen_sha"]}) == 1)
before = open(os.path.join(outdir, "results.jsonl")).read()
r = run_cli("go", "--rounds", "2", *base)
check("S4 resume skips all", r.returncode == 0
      and "0/14 runs to do" in r.stdout
      and open(os.path.join(outdir, "results.jsonl")).read() == before,
      r.stdout[-300:])
with open(engine, "a") as f:
    f.write("# changed\n")
r = run_cli("go", "--rounds", "2", *base)
check("S4 changed binary resume refused rc7", r.returncode == 7
      and "never mix binaries" in r.stdout, r.stdout)
write(engine, FAKE_ENGINE)
os.chmod(engine, 0o755)

# S4b failed arm stops, not recorded, resumable
out2 = os.path.join(TMP, "out2")
bad = write(os.path.join(TMP, "engine-bad"),
            "#!/usr/bin/env python3\nimport sys\n"
            "print('Paris') if '--prompt' in sys.argv else sys.exit(3)\n"
            "for i in range(10): print('gen %d %d' % (i, i))\n")
os.chmod(bad, 0o755)
r = run_cli("go", "--rounds", "1", "--engine", bad, "--llama-bench", ggml,
            "--model", model, "--ids-file", ids, "--outdir", out2,
            "--label", "VM", "--mem-available-kb", str(8 * 1024 * 1024))
rows2 = [json.loads(l) for l in open(os.path.join(out2, "results.jsonl"))]
check("S4b failed arm rc8 not recorded", r.returncode == 8
      and [x["arm"] for x in rows2] == ["verify"], r.stdout[-300:])

# S5 summary math on fixture (hand-computed)
fix = []
for rnd, (e_pp, eb_pp, g_pp) in enumerate(
        [(100, 102, 200), (110, 108, 210)], 1):
    fix += [{"arm": "E_t4", "round": rnd, "pp": e_pp, "tg": 20,
             "rc": 0, "gen_sha": "abc"},
            {"arm": "E_t4b", "round": rnd, "pp": eb_pp, "tg": 20,
             "rc": 0, "gen_sha": "abc"},
            {"arm": "G_t4", "round": rnd, "pp": g_pp, "tg": 25,
             "rc": 0, "gen_sha": None}]
s = bh.summarize(fix, "VM")
# E/G pp ratios 0.5, 0.5238 median 0.5119; A/A 0.9804,1.0185 spread .0196
check("S5 paired E/G median", "E_t4/G_t4 pp: ratios=[0.5, 0.5238] "
      "median=0.5119" in s, s)
check("S5 A/A spread", "spread=0.0196" in s, s)
check("S5 outside-noise verdict", "verdict=outside A/A noise" in s)
near = [dict(x) for x in fix]
for x in near:
    if x["arm"] == "G_t4":
        x["pp"] = 101 if x["round"] == 1 else 109
check("S5 within-noise verdict",
      "verdict=within-noise" in bh.summarize(near, "VM"))
check("S5 thermal line", "[VM thermal] round2/round1 pp" in s)
r = run_cli("summary", *base)
check("S5 summary mode", r.returncode == 0 and "[VM paired]" in r.stdout)

# S6 lock
lock = bh.Lock(outdir)
lock.acquire()
try:
    try:
        bh.Lock(outdir).acquire()
        check("S6 second lock refused", False)
    except bh.GuardError as e:
        check("S6 second lock refused", e.code == 4 and "holder" in e.msg)
finally:
    lock.release()
check("S6 lock released", not os.path.exists(os.path.join(outdir, ".lock")))

# arms shape
arms = bh.build_arms([1, 2, 4], with_ggml=False)
check("arms engine-only", [a["name"] for a in arms]
      == ["E_t1", "E_t2", "E_t4", "E_t4b"])

print("\n%d/%d pass" % (PASS, PASS + FAIL))
if FAIL == 0 and not os.environ.get("KEEP"):
    shutil.rmtree(TMP, ignore_errors=True)
sys.exit(1 if FAIL else 0)
