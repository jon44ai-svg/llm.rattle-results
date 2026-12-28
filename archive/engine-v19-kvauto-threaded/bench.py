#!/usr/bin/env python3
"""s447 paired scaling bench [VM t1/t2]: pp128/gen128, default
repack chunk128, --threads 1 vs 2 interleaved order-rotated
rounds, taskset 0-3, --load-threads 1 both. Paired per-round
ratios are the claim (shared ~1.5-CPU quota VM, absolutes
load-dependent). ROUNDS env (default 5). Logs
run_bench_<name>_<r>.txt; gen_sha must be the f32 pin in all.
"""
import hashlib
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("BIN", "/tmp/s447/engine_v19kvautothreaded")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(HERE, "ids_pp128.txt")).read().split())
ROUNDS = int(os.environ.get("ROUNDS", "5"))
CONTENDERS = {"t1": ["--threads", "1"], "t2": ["--threads", "2"]}

results = {k: [] for k in CONTENDERS}
print(f"rounds={ROUNDS} loadavg_start={os.getloadavg()}", flush=True)
for rnd in range(1, ROUNDS + 1):
    order = list(CONTENDERS) if rnd % 2 else list(CONTENDERS)[::-1]
    for name in order:
        cmd = ["taskset", "-c", "0-3", BIN, MODEL, "--ids", IDS,
               "--gen", "128", "--load-threads", "1"] + CONTENDERS[name]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=900)
        wall = time.time() - t0
        open(os.path.join(HERE, f"run_bench_{name}_{rnd}.txt"),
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
            if ln.startswith("pool "):
                pool.append(ln)
        assert r.returncode == 0 and sha == "6f9867799d6f", \
            (name, rnd, r.returncode, sha)
        results[name].append((pp, dec))
        print(f"[round{rnd} {name}] wall_s={wall:.1f} pp={pp:.2f} "
              f"dec={dec:.2f} gen_sha={sha}", flush=True)
        for ln in pool:
            print(f"  {ln}", flush=True)
print(f"loadavg_end={os.getloadavg()}")
for i, metric in enumerate(["pp128", "decode"]):
    paired = [results["t2"][r][i] / results["t1"][r][i]
              for r in range(ROUNDS)]
    print(f"{metric}: t1_med={statistics.median([x[i] for x in results['t1']]):.2f} "
          f"t2_med={statistics.median([x[i] for x in results['t2']]):.2f} "
          f"paired_t2_t1={[round(x, 3) for x in paired]} "
          f"paired_med={statistics.median(paired):.3f}")
