#!/usr/bin/env python3
"""s246 gates: full-kvflag-parload2 exact, both --kv x load threads.

pp128/gen128 greedy gen_sha at --load-threads 1/2/4 for both
--kv modes: f32 = 6f9867799d6f (v17 = s234 default),
f16 = 4a9dee8c4031 (s149/s192/s234 f16). Weights line identical
modulo load_threads (parload2 store byte-identical to serial).
Paris ids identical both modes, seeded default == explicit
f32, --attn w/exact under f16, bad --kv rejected. Identity
gates are contention-proof; wall times are not speed claims.
Bins in /tmp/s246 (build.sh); guard cases in test_guards.py.
[VM t1/t2/t4 load, gen pinned t1]
"""
import hashlib
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("V19", "/tmp/s246/engine_v19fullkvflagparload2")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(
    HERE, "..", "engine-v17", "ids_pp128.txt")).read().split())
CPUS = {1: "3", 2: "3,1", 4: "3,1,2,0"}

fails = []


def run(label, args, threads=1, expect_rc=0):
    t0 = time.time()
    r = subprocess.run(["taskset", "-c", CPUS[threads], BIN, MODEL] + args,
                       capture_output=True, text=True, timeout=1800)
    wall = time.time() - t0
    gen = [ln.split()[2] for ln in r.stdout.splitlines()
           if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
    banner = [ln for ln in r.stdout.splitlines()
              if "kv_bytes_token=" in ln]
    w = re.search(r"weights mode=(\S+) load_threads=(\d+) "
                  r"q4_tensors=(\d+) q6_tensors=(\d+) fallback=(\d+) "
                  r"orig_bytes=(\d+) repacked_bytes=(\d+)", r.stdout)
    text = ""
    if "text_begin" in r.stdout:
        text = r.stdout.split("text_begin\n")[1].split("\ntext_end")[0]
    print(f"[{label}] rc={r.returncode} wall_s={wall:.1f} "
          f"gen_n={len(gen)} gen_sha={sha} banner={banner} "
          f"weights={w.groups() if w else None}", flush=True)
    if r.returncode != expect_rc:
        fails.append(f"{label}: rc {r.returncode} != {expect_rc}\n"
                     + r.stdout[-2000:] + r.stderr[-2000:])
    return gen, sha, banner, (w.groups() if w else None), text, r


def gate(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {label} {detail}", flush=True)
    if not cond:
        fails.append(f"{label} {detail}")


print(f"loadavg_start={os.getloadavg()} [VM t1/t2/t4 load]",
      flush=True)
pp = ["--ids", IDS, "--gen", "128", "--chunk", "128"]
want_weights = None
for kv, want_sha, want_bytes in (("f32", "6f9867799d6f", "229376"),
                                 ("f16", "4a9dee8c4031", "114688")):
    for t in (1, 2, 4):
        args = pp + ["--load-threads", str(t)]
        if kv == "f16" or t != 1:
            args += ["--kv", kv]  # t1/f32 run is the bare default
        _, sha, ban, w, _, _ = run(f"pp128gen128 kv={kv} lt={t}",
                                   args, threads=t)
        gate(f"kv={kv} lt={t} gen_sha", sha == want_sha, sha)
        gate(f"kv={kv} lt={t} banner",
             ban and f"kv={kv}" in ban[0]
             and f"kv_bytes_token={want_bytes}" in ban[0], str(ban))
        gate(f"kv={kv} lt={t} weights load_threads",
             w is not None and w[1] == str(t), str(w))
        if w is not None:
            rest = (w[0],) + w[2:]
            if want_weights is None:
                want_weights = rest
            gate(f"kv={kv} lt={t} weights identical modulo lt",
                 rest == want_weights, f"{rest} vs {want_weights}")

paris = ["--prompt", "What is the capital of France?", "--gen", "32",
         "--load-threads", "2"]
g_pd, _, _, _, t_pd, _ = run("paris default", paris, threads=2)
g_pf, _, _, _, t_pf, _ = run("paris f16", paris + ["--kv", "f16"],
                             threads=2)
gate("paris default", "Paris" in t_pd, repr(t_pd))
gate("paris f16", "Paris" in t_pf, repr(t_pf))
gate("paris ids identical both modes", g_pd == g_pf,
     f"{g_pd} vs {g_pf}")

for mode in ("w", "exact"):
    _, _, _, _, t, _ = run(f"paris f16 --attn {mode}",
                           paris + ["--kv", "f16", "--attn", mode],
                           threads=2)
    gate(f"f16 --attn {mode} paris", "Paris" in t, repr(t))

seeded = ["--prompt", "Explain gravity in one sentence.",
          "--gen", "24", "--temp", "0.7", "--top-k", "20",
          "--seed", "42", "--load-threads", "1"]
g_sd, sha_sd, _, _, _, _ = run("seeded default", seeded)
g_s32, _, _, _, _, _ = run("seeded explicit f32",
                           seeded + ["--kv", "f32"])
gate("seeded default == explicit f32", g_sd == g_s32)
gate("seeded sha == s234 seeded", sha_sd == "be6313cde0d2", sha_sd)

_, _, _, _, _, r = run("bad --kv", paris + ["--kv", "q8"],
                       threads=2, expect_rc=1)
gate("bad --kv rejected loudly",
     'bad --kv "q8" (f32|f16)' in (r.stdout + r.stderr))

print(f"loadavg_end={os.getloadavg()}")
if fails:
    print("\nFAILURES:")
    for f in fails:
        print("-", f)
    sys.exit(1)
print("\nALL GATES PASS")
