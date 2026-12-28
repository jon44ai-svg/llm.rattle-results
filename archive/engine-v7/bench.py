#!/usr/bin/env python3
"""Interleaved [VM t1] bench: pp128 (ids_pp128.txt) gen128, v7 vs v6.

Four contenders, 4 rounds, order rotates by round, taskset -c 3,
per-run peak RSS via --one wrapper:
  v6origdrop  ../engine-v6 orig-drop (r64-nib decode)
  v7origdrop  engine-v7 orig-drop (r64-nib-x16-u4 decode)
  v6repack    ../engine-v6 repack
  v7repack    engine-v7 repack
Prefill code is identical v6/v7, so pp128 is a control; decode128
is the claim (Q4 stream +13.7-15.6% paired in perf-decode2, Q6
and non-matvec decode unchanged, so expect a smaller whole-step
gain). Logs run_pp128gen128_<name>_<round>.txt; summary to stdout
(redirect to bench.txt). gen_sha must be 6f9867799d6f (v6 default)
for every run: x16-u4 is bit-identical, ids must not move.
"""
import hashlib
import os
import resource
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
V6 = os.path.join(HERE, "..", "engine-v6", "engine_v6")
V7 = os.path.join(HERE, "engine_v7")
CONTENDERS = {
    "v6origdrop": [V6, "--prefill", "orig-drop"],
    "v7origdrop": [V7, "--prefill", "orig-drop"],
    "v6repack": [V6, "--prefill", "repack"],
    "v7repack": [V7, "--prefill", "repack"],
}


def one(argv):
    out_path, cmd = argv[0], argv[1:]
    with open(out_path, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"rc={rc} rss_kb={rss_kb}")
    return rc


def main():
    ids = open(os.path.join(HERE, "ids_pp128.txt")).read().split()
    csv = ",".join(ids)
    names = list(CONTENDERS)
    print(f"loadavg_start={os.getloadavg()}")
    for rnd in (1, 2, 3, 4):
        order = names[rnd - 1:] + names[:rnd - 1]
        for name in order:
            out = os.path.join(HERE, f"run_pp128gen128_{name}_{rnd}.txt")
            exe_args = CONTENDERS[name]
            cmd = [sys.executable, os.path.abspath(__file__), "--one", out,
                   "taskset", "-c", "3", exe_args[0], MODEL,
                   "--ids", csv, "--gen", "128"] + exe_args[1:]
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True)
            wall = time.time() - t0
            lines = open(out).read().splitlines()
            keep = [ln for ln in lines if ln.startswith(
                ("weights ", "rss ", "v6 ", "v7 ", "timing ",
                 "checksum ", "quant ", "done "))]
            gen = [ln.split()[2] for ln in lines if ln.startswith("gen ")]
            gh = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
            print(f"[pp128gen128 round{rnd} {name}] {r.stdout.strip()} "
                  f"wall_s={wall:.1f} gen_n={len(gen)} gen_sha={gh}")
            for ln in keep:
                print(f"  {ln}")
            sys.stdout.flush()
    print(f"loadavg_end={os.getloadavg()}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        sys.exit(one(sys.argv[2:]))
    main()
