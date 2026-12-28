#!/usr/bin/env python3
"""s234 gates: engine-v19-full-kvflag both --kv modes [VM t1].

Identity gates are contention-proof; wall times are not speed
claims (sibling contention). Expected pp128/gen128 greedy
gen_sha: default/f32 = 6f9867799d6f (v17 = v19-full),
f16 = 4a9dee8c4031 (s149 = s192 v19-kvf16). Bins in
/tmp/s234 (build.sh); guard cases in test_guards.py.
"""
import hashlib
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("V19", "/tmp/s234/engine_v19fullkvflag")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(
    HERE, "..", "engine-v17", "ids_pp128.txt")).read().split())

fails = []


def run(label, args, expect_rc=0):
    t0 = time.time()
    r = subprocess.run(["taskset", "-c", "3", BIN, MODEL] + args,
                       capture_output=True, text=True, timeout=1800)
    wall = time.time() - t0
    gen = [ln.split()[2] for ln in r.stdout.splitlines()
           if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
    banner = [ln for ln in r.stdout.splitlines()
              if "kv_bytes_token=" in ln]
    text = ""
    if "text_begin" in r.stdout:
        text = r.stdout.split("text_begin\n")[1].split("\ntext_end")[0]
    print(f"[{label}] rc={r.returncode} wall_s={wall:.1f} "
          f"gen_n={len(gen)} gen_sha={sha} banner={banner}",
          flush=True)
    if r.returncode != expect_rc:
        fails.append(f"{label}: rc {r.returncode} != {expect_rc}\n"
                     + r.stdout[-2000:] + r.stderr[-2000:])
    return gen, sha, banner, text, r


def gate(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {label} {detail}", flush=True)
    if not cond:
        fails.append(f"{label} {detail}")


print(f"loadavg_start={os.getloadavg()} [VM t1]", flush=True)
pp = ["--ids", IDS, "--gen", "128", "--chunk", "128",
      "--load-threads", "1"]

gen_d, sha_d, ban_d, _, _ = run("default pp128gen128", pp)
gate("default gen_sha == v17/full", sha_d == "6f9867799d6f", sha_d)
gate("default banner f32/229376",
     ban_d and "kv=f32" in ban_d[0]
     and "kv_bytes_token=229376" in ban_d[0], str(ban_d))

gen_f, sha_f, ban_f, _, _ = run("f16 pp128gen128", pp + ["--kv", "f16"])
gate("f16 gen_sha == s149/s192 kvf16", sha_f == "4a9dee8c4031", sha_f)
gate("f16 banner f16/114688",
     ban_f and "kv=f16" in ban_f[0]
     and "kv_bytes_token=114688" in ban_f[0], str(ban_f))
gate("f16 diverges from f32 (numerics really switched)",
     gen_f != gen_d)

gen_32, _, _, _, _ = run(
    "explicit f32 pp128gen32",
    ["--ids", IDS, "--gen", "32", "--chunk", "128",
     "--load-threads", "1", "--kv", "f32"])
gate("explicit f32 ids == default prefix", gen_32 == gen_d[:32])

paris = ["--prompt", "What is the capital of France?", "--gen", "32",
         "--load-threads", "2"]
g_pd, _, _, t_pd, _ = run("paris default", paris)
g_pf, _, _, t_pf, _ = run("paris f16", paris + ["--kv", "f16"])
gate("paris default", "Paris" in t_pd, repr(t_pd))
gate("paris f16", "Paris" in t_pf, repr(t_pf))
gate("paris ids identical both modes", g_pd == g_pf,
     f"{g_pd} vs {g_pf}")

for mode in ("w", "exact"):
    _, _, _, t, _ = run(f"paris f16 --attn {mode}",
                        paris + ["--kv", "f16", "--attn", mode])
    gate(f"f16 --attn {mode} paris", "Paris" in t, repr(t))

seeded = ["--prompt", "Explain gravity in one sentence.",
          "--gen", "24", "--temp", "0.7", "--top-k", "20",
          "--seed", "42", "--load-threads", "1"]
g_sd, _, _, _, _ = run("seeded default", seeded)
g_s32, _, _, _, _ = run("seeded explicit f32", seeded + ["--kv", "f32"])
gate("seeded default == explicit f32", g_sd == g_s32)

_, _, _, _, r = run("bad --kv", paris + ["--kv", "q8"], expect_rc=1)
gate("bad --kv rejected loudly",
     'bad --kv "q8" (f32|f16)' in (r.stdout + r.stderr))

print(f"loadavg_end={os.getloadavg()}")
if fails:
    print("\nFAILURES:")
    for f in fails:
        print("-", f)
    sys.exit(1)
print("\nALL GATES PASS")
