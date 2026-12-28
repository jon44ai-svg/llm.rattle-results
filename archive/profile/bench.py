#!/usr/bin/env python3
"""Interleaved [VM t1] bench: engine-repack vs engine-prefill.

pp128 (ids_pp128.txt, gen 16) and Q3 decode (ids_q3.txt, gen 128),
3 pairs each, starting engine alternates per pair, taskset -c 0.
Each run goes through a fresh `--one` wrapper so ru_maxrss is that
run's peak RSS. Run logs saved next to this script.
"""
import os
import resource
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
ENGINES = {
    "repack": os.path.join(HERE, "engine_repack"),
    "prefill": os.path.join(HERE, "..", "archive/engine-prefill", "engine_prefill"),
}
CASES = [("pp128", "ids_pp128.txt", 16), ("q3gen128", "ids_q3.txt", 128)]


def one(argv):
    out_path, cmd = argv[0], argv[1:]
    with open(out_path, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"rc={rc} rss_kb={rss_kb}")
    return rc


def main():
    for label, ids_file, gen in CASES:
        ids = open(os.path.join(HERE, ids_file)).read().split()
        csv = ",".join(ids)
        for pair in (1, 2, 3):
            order = ["repack", "prefill"] if pair % 2 else ["prefill", "repack"]
            for eng in order:
                out = os.path.join(HERE, f"run_{label}_{eng}_{pair}.txt")
                cmd = [sys.executable, os.path.abspath(__file__), "--one", out,
                       "taskset", "-c", "0", ENGINES[eng], MODEL, csv, str(gen)]
                r = subprocess.run(cmd, capture_output=True, text=True)
                lines = open(out).read().splitlines()
                keep = [ln for ln in lines if ln.startswith(
                    ("repack ", "timing ", "checksum ", "done "))]
                print(f"[{label} pair{pair} {eng}] {r.stdout.strip()}")
                for ln in keep:
                    print(f"  {ln}")
                sys.stdout.flush()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        sys.exit(one(sys.argv[2:]))
    main()
