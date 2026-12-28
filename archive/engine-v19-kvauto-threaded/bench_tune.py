#!/usr/bin/env python3
"""s447 tuning sweep [VM t1/t2]: t1, t2 default, t2 min0,
t2 min2m, t2 spin50000; 3 order-rotated rounds pp128/gen128.
Paired vs same-round t1 and t2-default. Logs run_tune_*.txt.
"""
import hashlib
import os
import statistics
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("BIN", "/tmp/s447/engine_v19kvautothreaded")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(HERE, "ids_pp128.txt")).read().split())
ROUNDS = int(os.environ.get("ROUNDS", "3"))
CONTENDERS = {
    "t1": ["--threads", "1"],
    "t2def": ["--threads", "2"],
    "t2min0": ["--threads", "2", "--min-bytes", "0"],
    "t2min2m": ["--threads", "2", "--min-bytes", "2000000"],
    "t2spin50k": ["--threads", "2", "--spin", "50000"],
}
results = {k: [] for k in CONTENDERS}
print(f"rounds={ROUNDS} loadavg_start={os.getloadavg()}", flush=True)
for rnd in range(1, ROUNDS + 1):
    names = list(CONTENDERS)
    order = names[rnd - 1:] + names[:rnd - 1]
    for name in order:
        cmd = ["taskset", "-c", "0-3", BIN, MODEL, "--ids", IDS,
               "--gen", "128", "--load-threads", "1"] + CONTENDERS[name]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=900)
        wall = time.time() - t0
        open(os.path.join(HERE, f"run_tune_{name}_{rnd}.txt"),
             "w").write(r.stdout + r.stderr)
        gen = [ln.split()[2] for ln in r.stdout.splitlines()
               if ln.startswith("gen ")]
        sha = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
        pp = dec = None
        pool = []
        for ln in r.stdout.splitlines():
            if ln.startswith("timing "):
                kv = dict(p.split("=", 1) for p in ln.split()[1:]
                          if "=" in p)
                pp = float(kv["prefill_tok_s"])
                dec = float(kv["decode_tok_s"])
            if ln.startswith("pool decode"):
                pool.append(ln)
        assert r.returncode == 0 and sha == "6f9867799d6f", \
            (name, rnd, r.returncode, sha)
        results[name].append((pp, dec))
        print(f"[round{rnd} {name}] wall_s={wall:.1f} pp={pp:.2f} "
              f"dec={dec:.2f} gen_sha={sha}", flush=True)
        for ln in pool:
            print(f"  {ln}", flush=True)
print(f"loadavg_end={os.getloadavg()}")
for name in CONTENDERS:
    for i, metric in enumerate(["pp128", "decode"]):
        vs_t1 = [results[name][r][i] / results["t1"][r][i]
                 for r in range(ROUNDS)]
        vs_def = [results[name][r][i] / results["t2def"][r][i]
                  for r in range(ROUNDS)]
        print(f"{name} {metric}: med={statistics.median([x[i] for x in results[name]]):.2f} "
              f"paired_vs_t1={[round(x, 3) for x in vs_t1]} "
              f"med={statistics.median(vs_t1):.3f} "
              f"paired_vs_t2def={[round(x, 3) for x in vs_def]} "
              f"med={statistics.median(vs_def):.3f}")
