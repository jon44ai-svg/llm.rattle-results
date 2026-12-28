#!/usr/bin/env python3
"""Interleaved [VM t1] bench: pp128 (ids_pp128.txt) gen128, v9 vs v7.

Four contenders, 4 rounds, order rotates by round, taskset -c 3,
per-run peak RSS via --one wrapper:
  v7origdrop  ../engine-v7 orig-drop (r32-i8 Q6 decode)
  v9origdrop  engine-v9 orig-drop (r32-i8-2acci Q6 decode)
  v7repack    ../engine-v7 repack
  v9repack    engine-v9 repack
Prefill code is identical v7/v9, so pp128 is a control; decode128
is the claim (Q6 stream +1.9-3.4% paired in perf-decode-q6, Q4
and non-matvec decode unchanged, so expect a smaller whole-step
gain). Logs run_pp128gen128_<name>_<round>.txt; summary to stdout
(redirect to bench.txt). gen_sha must be 6f9867799d6f (v7 default)
for every run: 2acci is bit-identical, ids must not move.
"""
import hashlib
import os
import resource
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
V7 = os.path.join(HERE, "..", "engine-v7", "engine_v7")
V9 = os.path.join(HERE, "engine_v9")
CONTENDERS = {
    "v7origdrop": [V7, "--prefill", "orig-drop"],
    "v9origdrop": [V9, "--prefill", "orig-drop"],
    "v7repack": [V7, "--prefill", "repack"],
    "v9repack": [V9, "--prefill", "repack"],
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
                ("weights ", "rss ", "v7 ", "v9 ", "timing ",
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
