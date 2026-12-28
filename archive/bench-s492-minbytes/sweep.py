#!/usr/bin/env python3
"""s492 min-bytes class sweep [VM t1/t2]: pp128/gen64,
5 order-rotated rounds, paired vs same-round t2 default
(min_bytes=1500000) and t1. One representative per
dispatch equivalence class + 1300000 A/A twin of default.
Logs run_<name>_<rnd>.txt, summary sweep.json + stdout.
Exactness: gen64 sha identical across all configs."""
import hashlib
import json
import os
import statistics
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("BIN", "/tmp/s492/engine_v19kvautothreaded")
MODEL = os.path.expanduser(
    "~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(
    HERE, "..", "engine-v19-kvauto-threaded",
    "ids_pp128.txt")).read().split())
ROUNDS = int(os.environ.get("ROUNDS", "5"))
GEN = int(os.environ.get("GEN", "64"))
# name -> (threads, min_bytes or None for default)
CONFIGS = {
    "t1": (1, None),
    "t2min0": (2, 0),
    "t2min700k": (2, 700000),
    "t2min1200k": (2, 1200000),
    "t2min1300k": (2, 1300000),   # A/A twin of default class
    "t2def": (2, 1500000),
    "t2min2m": (2, 2000000),
    "t2min4m": (2, 4000000),
    "t2min200m": (2, 200000000),
}
EXPECTED_PAR_PER_STEP = {
    "t1": 0, "t2min0": 197, "t2min700k": 155,
    "t2min1200k": 141, "t2min1300k": 85, "t2def": 85,
    "t2min2m": 15, "t2min4m": 1, "t2min200m": 0,
}


def run_one(name, rnd):
    threads, min_bytes = CONFIGS[name]
    cmd = ["taskset", "-c", "0-3", BIN, MODEL, "--ids", IDS,
           "--gen", str(GEN), "--load-threads", "1",
           "--threads", str(threads)]
    if min_bytes is not None:
        cmd += ["--min-bytes", str(min_bytes)]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True,
                       timeout=900)
    wall = time.time() - t0
    open(os.path.join(HERE, f"run_{name}_{rnd}.txt"),
         "w").write(r.stdout + r.stderr)
    gen = [ln.split()[2] for ln in r.stdout.splitlines()
           if ln.startswith("gen ")]
    sha = hashlib.sha256(
        ",".join(gen).encode()).hexdigest()[:12]
    pp = dec = None
    pool = {}
    for ln in r.stdout.splitlines():
        if ln.startswith("timing "):
            kv = dict(p.split("=", 1) for p in ln.split()[1:]
                      if "=" in p)
            pp = float(kv["prefill_tok_s"])
            dec = float(kv["decode_tok_s"])
        if ln.startswith("pool "):
            parts = ln.split()
            pool[parts[1]] = dict(
                p.split("=", 1) for p in parts[2:] if "=" in p)
    assert r.returncode == 0 and pp and dec, \
        (name, rnd, r.returncode)
    steps = GEN - 1
    # +1: the prefill next-token argmax (kind 9) also lands
    # in the decode pool stats when it parallelizes.
    par_calls = int(pool["decode"]["par_calls"])
    if par_calls:
        par_calls -= 1
    par_step = par_calls / steps
    assert par_step == EXPECTED_PAR_PER_STEP[name], \
        (name, rnd, par_step, EXPECTED_PAR_PER_STEP[name])
    pre = pool["prefill"]
    pre_par_frac = int(pre["par_calls"]) / max(
        1, int(pre["par_calls"]) + int(pre["ser_calls"]))
    rec = {"name": name, "round": rnd, "wall_s": round(wall, 2),
           "pp": pp, "dec": dec, "gen_sha": sha,
           "par_per_step": par_step,
           "pre_par_frac": round(pre_par_frac, 4),
           "dispatch_us": float(
               pool["decode"]["dispatch_us_per_call"]),
           "wait_us": float(pool["decode"]["wait_us_per_call"])}
    print(f"[round{rnd} {name}] wall_s={wall:.1f} pp={pp:.2f} "
          f"dec={dec:.2f} sha={sha} par/step={par_step:.0f} "
          f"pre_par={pre_par_frac:.3f} "
          f"disp_us={rec['dispatch_us']:.2f} "
          f"wait_us={rec['wait_us']:.1f}", flush=True)
    return rec


def main():
    print(f"rounds={ROUNDS} gen={GEN} "
          f"loadavg_start={os.getloadavg()}", flush=True)
    results = {k: [] for k in CONFIGS}
    names = list(CONFIGS)
    for rnd in range(1, ROUNDS + 1):
        order = names[rnd - 1:] + names[:rnd - 1]
        for name in order:
            results[name].append(run_one(name, rnd))
    shas = {r["gen_sha"] for v in results.values() for r in v}
    assert len(shas) == 1, shas
    print(f"gen_sha all configs: {shas.pop()}")
    print(f"loadavg_end={os.getloadavg()}")
    summary = {}
    for name in CONFIGS:
        entry = {}
        for i, metric in enumerate(["pp", "dec"]):
            vals = [r[metric] for r in results[name]]
            vs_def = [results[name][r][metric] /
                      results["t2def"][r][metric]
                      for r in range(ROUNDS)]
            vs_t1 = [results[name][r][metric] /
                     results["t1"][r][metric]
                     for r in range(ROUNDS)]
            entry[metric] = {
                "median": statistics.median(vals),
                "paired_vs_def": [round(x, 4) for x in vs_def],
                "paired_vs_def_median": statistics.median(vs_def),
                "paired_vs_t1_median": statistics.median(vs_t1),
            }
            print(f"{name} {metric}: med={entry[metric]['median']:.2f} "
                  f"vs_def={[round(x, 3) for x in vs_def]} "
                  f"med={entry[metric]['paired_vs_def_median']:.3f} "
                  f"vs_t1_med={entry[metric]['paired_vs_t1_median']:.3f}")
        summary[name] = entry
    json.dump({"rounds": ROUNDS, "gen": GEN,
               "results": results, "summary": summary},
              open(os.path.join(HERE, "sweep.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
