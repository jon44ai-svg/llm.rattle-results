#!/usr/bin/env python3
"""Interleaved [VM t1] bench: pp128 gen128 (127 decode steps).

Engines: repack (../engine-repack/engine_repack, always top5+
checksum), v3 (SIMD attn, no debug), v3w ('w' scalar-dot +
SIMD weighted-V, bit-identical, no debug). 3 rounds, order
rotates each round, taskset -c 0, per-run peak RSS via --one
wrapper. Logs run_pp128gen128_<eng>_<round>.txt.
"""
import hashlib
import os
import resource
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
ENGINES = {
    "repack": (os.path.join(HERE, "..", "engine-repack", "engine_repack"), []),
    "v3": (os.path.join(HERE, "engine_v3"), []),
    "v3w": (os.path.join(HERE, "engine_v3"), ["w"]),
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
    names = ["repack", "v3", "v3w"]
    for rnd in (1, 2, 3):
        order = names[rnd - 1:] + names[:rnd - 1]
        for eng in order:
            out = os.path.join(HERE, f"run_pp128gen128_{eng}_{rnd}.txt")
            exe, extra = ENGINES[eng]
            cmd = [sys.executable, os.path.abspath(__file__), "--one", out,
                   "taskset", "-c", "0", exe, MODEL, csv, "128"] + extra
            r = subprocess.run(cmd, capture_output=True, text=True)
            lines = open(out).read().splitlines()
            keep = [ln for ln in lines if ln.startswith(
                ("v3 ", "timing ", "checksum ", "quant ", "done "))]
            gen = [ln.split()[2] for ln in lines if ln.startswith("gen ")]
            gh = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
            print(f"[pp128gen128 round{rnd} {eng}] {r.stdout.strip()} "
                  f"gen_n={len(gen)} gen_sha={gh}")
            for ln in keep:
                print(f"  {ln}")
            sys.stdout.flush()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        sys.exit(one(sys.argv[2:]))
    main()
