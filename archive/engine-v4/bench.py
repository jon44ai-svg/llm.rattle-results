#!/usr/bin/env python3
"""Interleaved [VM t1] bench: engine-v4 (n4 prefill) vs engine-repack.

Cases pp128 (ids_pp128.txt, gen 16) and q3gen128 (ids_q3.txt,
gen 128), 3 rounds each. Three contenders per round, order
rotates by round: v4-origdrop (n4 on original arena, dropped
after prefill), v4-repack (n4 on repacked layouts, no arena),
repack (../engine-repack, tlane4 orig prefill, arena kept).
taskset -c 3 (sibling agents pin cpu0). Each run via a fresh
`--one` wrapper so ru_maxrss is that run's peak RSS. Logs saved
next to this script; summary printed (redirect to bench.txt).
"""
import os
import resource
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
V4 = os.path.join(HERE, "engine_v4")
REPACK = os.path.join(HERE, "..", "engine-repack", "engine_repack")
CASES = [("pp128", "ids_pp128.txt", 16), ("q3gen128", "ids_q3.txt", 128)]
CONTENDERS = ["v4origdrop", "v4repack", "repack"]


def cmd_for(name, csv, gen):
    base = ["taskset", "-c", "3"]
    if name == "repack":
        return base + [REPACK, MODEL, csv, str(gen)]
    mode = "orig-drop" if name == "v4origdrop" else "repack"
    return base + [V4, MODEL, "--ids", csv, "--gen", str(gen),
                   "--prefill", mode]


def one(argv):
    out_path, cmd = argv[0], argv[1:]
    with open(out_path, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"rc={rc} rss_kb={rss_kb}")
    return rc


def main():
    print(f"loadavg_start={os.getloadavg()}")
    for label, ids_file, gen in CASES:
        ids = open(os.path.join(HERE, ids_file)).read().split()
        csv = ",".join(ids)
        for rnd in (1, 2, 3):
            order = CONTENDERS[rnd - 1:] + CONTENDERS[:rnd - 1]
            for name in order:
                out = os.path.join(HERE, f"run_{label}_{name}_{rnd}.txt")
                cmd = [sys.executable, os.path.abspath(__file__), "--one",
                       out] + cmd_for(name, csv, gen)
                t0 = time.time()
                r = subprocess.run(cmd, capture_output=True, text=True)
                wall = time.time() - t0
                lines = open(out).read().splitlines()
                keep = [ln for ln in lines if ln.startswith(
                    ("weights ", "repack ", "rss ", "timing ",
                     "checksum ", "done "))]
                print(f"[{label} round{rnd} {name}] {r.stdout.strip()} "
                      f"wall_s={wall:.1f}")
                for ln in keep:
                    print(f"  {ln}")
                sys.stdout.flush()
    print(f"loadavg_end={os.getloadavg()}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        sys.exit(one(sys.argv[2:]))
    main()
