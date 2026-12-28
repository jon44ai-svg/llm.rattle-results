#!/usr/bin/env python3
"""Interleaved [VM t1] bench: engine-v2 prefill modes.

pp128 (ids_pp128.txt, gen 16) and Q3 decode (ids_q3.txt,
gen 128), 3 pairs each, starting mode alternates per pair,
taskset -c 0. Modes: repack (repack-native tlane prefill, no
arena ever) vs orig-drop (arena through first prefill, then
dropped). Each run goes through a fresh `--one` wrapper so
ru_maxrss is that run's peak RSS. Run logs saved next to this
script; summary lines printed (redirect to bench.txt).
"""
import os
import resource
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
ENGINE = os.path.join(HERE, "engine_v2")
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
            order = ["repack", "orig-drop"] if pair % 2 else ["orig-drop", "repack"]
            for mode in order:
                tag = mode.replace("-", "")
                out = os.path.join(HERE, f"run_{label}_{tag}_{pair}.txt")
                cmd = [sys.executable, os.path.abspath(__file__), "--one", out,
                       "taskset", "-c", "0", ENGINE, MODEL,
                       "--ids", csv, "--gen", str(gen),
                       "--prefill", mode]
                r = subprocess.run(cmd, capture_output=True, text=True)
                lines = open(out).read().splitlines()
                keep = [ln for ln in lines if ln.startswith(
                    ("weights ", "rss ", "timing ", "checksum ", "done "))]
                print(f"[{label} pair{pair} {mode}] {r.stdout.strip()}")
                for ln in keep:
                    print(f"  {ln}")
                sys.stdout.flush()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        sys.exit(one(sys.argv[2:]))
    main()
