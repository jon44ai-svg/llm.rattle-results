#!/usr/bin/env python3
"""Interleaved paired [VM t1] bench: v18-kvf16 vs v17 (s149).

PP/GEN/ROUNDS/CPU/LOGTAG/DEBUG env. ids = ../engine-v17/
ids_pp128.txt repeated to PP. Order rotates by round; paired
same-round ratio is the claim (sibling contention: absolutes
phase-dependent, loadavg printed per round). gen_sha differs
between contenders by design (f16 KV numerics); reported,
not gated. V17_BIN env overrides baseline (default
/tmp/engine_v17_s149, built from ../engine-v17/engine.rt).
"""
import hashlib
import os
import resource
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
CONTENDERS = {
    "v17": [os.environ.get("V17_BIN", "/tmp/engine_v17_s149"),
            "--chunk", "128"],
    "v18": [os.path.join(HERE, "engine_v18"), "--chunk", "128"],
}
CPU = os.environ.get("CPU", "3")
PP = int(os.environ.get("PP", "128"))
GEN = os.environ.get("GEN", "64")
ROUNDS = int(os.environ.get("ROUNDS", "5"))
LOGTAG = os.environ.get("LOGTAG", "")
DEBUG = os.environ.get("DEBUG", "") == "1"


def one(argv):
    out_path, cmd = argv[0], argv[1:]
    with open(out_path, "w") as f:
        rc = subprocess.run(cmd, stdout=f,
                            stderr=subprocess.STDOUT).returncode
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"rc={rc} rss_kb={rss}")
    return rc


def main():
    base = open(os.path.join(HERE, "..", "engine-v17",
                             "ids_pp128.txt")).read().split()
    assert PP % len(base) == 0, PP
    csv = ",".join(base * (PP // len(base)))
    names = list(CONTENDERS)
    results = {}
    print(f"loadavg_start={os.getloadavg()} cpu={CPU} pp={PP} "
          f"gen={GEN} rounds={ROUNDS} debug={DEBUG} [VM t1]")
    for rnd in range(1, ROUNDS + 1):
        print(f"loadavg_round{rnd}_start={os.getloadavg()}")
        order = names[rnd - 1:] + names[:rnd - 1]
        for name in order:
            out = os.path.join(
                HERE, f"run_pp{PP}gen{GEN}{LOGTAG}_{name}_{rnd}.txt")
            cmd = [sys.executable, os.path.abspath(__file__), "--one",
                   out, "taskset", "-c", CPU, CONTENDERS[name][0],
                   MODEL, "--ids", csv, "--gen", GEN] \
                + CONTENDERS[name][1:] + (["--debug"] if DEBUG else [])
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True)
            wall = time.time() - t0
            lines = open(out).read().splitlines()
            gen = [ln.split()[2] for ln in lines
                   if ln.startswith("gen ")]
            gh = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
            pp = dec = None
            for ln in lines:
                if ln.startswith("timing "):
                    kv = dict(p.split("=", 1) for p in ln.split()[1:]
                              if "=" in p)
                    pp, dec = (float(kv["prefill_tok_s"]),
                               float(kv["decode_tok_s"]))
            rss = int(r.stdout.strip().split("rss_kb=")[1])
            results.setdefault(name, []).append((rnd, pp, dec, rss, gh))
            print(f"[pp{PP}gen{GEN} round{rnd} {name}] "
                  f"{r.stdout.strip()} wall_s={wall:.1f} "
                  f"gen_n={len(gen)} gen_sha={gh} pp={pp} dec={dec}")
            sys.stdout.flush()
    print(f"loadavg_end={os.getloadavg()}")
    print("\n== summary [VM t1]: median [range], paired vs v17")
    for name in names:
        vs = results[name]
        base_r = {v[0]: v for v in results["v17"]}
        pp_r = [v[1] / base_r[v[0]][1] for v in vs]
        dec_r = [v[2] / base_r[v[0]][2] for v in vs]
        print(f"  {name}: pp {statistics.median([v[1] for v in vs]):.2f} "
              f"paired_pp median={statistics.median(pp_r):.3f} "
              f"ratios={[round(x, 3) for x in pp_r]}")
        print(f"  {name}: dec {statistics.median([v[2] for v in vs]):.2f} "
              f"[{min(v[2] for v in vs):.2f}-{max(v[2] for v in vs):.2f}] "
              f"paired_dec median={statistics.median(dec_r):.3f} "
              f"ratios={[round(x, 3) for x in dec_r]} "
              f"rss_max_kb={max(v[3] for v in vs)} "
              f"gen_sha={sorted({v[4] for v in vs})}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        sys.exit(one(sys.argv[2:]))
    main()
