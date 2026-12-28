#!/usr/bin/env python3
"""Interleaved [VM t1] bench: pp128 (ids_pp128.txt) gen128.

Six contenders, 3 rounds, order rotates by round, taskset -c 3
(sibling agents pin cpu0), per-run peak RSS via --one wrapper:
  v4repack    ../engine-v4 repack prefill (top5+checksum default)
  v4origdrop  ../engine-v4 orig-drop prefill
  v5repack    engine-v5 default: repack + SIMD attn, no top5
  v5origdrop  engine-v5 orig-drop + SIMD attn, no top5
  v5w         engine-v5 repack --attn w (bit-identical), no top5
  v5wdebug    engine-v5 repack --attn w --debug (top5+checksum,
              apples-to-apples vs v4 decode overhead)
Logs run_pp128gen128_<name>_<round>.txt; summary to stdout
(redirect to bench.txt). gen_sha pins id trajectory per run.
"""
import hashlib
import os
import resource
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
V4 = os.path.join(HERE, "..", "engine-v4", "engine_v4")
V5 = os.path.join(HERE, "engine_v5")
CONTENDERS = {
    "v4repack": [V4, "--prefill", "repack"],
    "v4origdrop": [V4, "--prefill", "orig-drop"],
    "v5repack": [V5, "--prefill", "repack"],
    "v5origdrop": [V5, "--prefill", "orig-drop"],
    "v5w": [V5, "--prefill", "repack", "--attn", "w"],
    "v5wdebug": [V5, "--prefill", "repack", "--attn", "w", "--debug"],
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
    for rnd in (1, 2, 3):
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
                ("weights ", "rss ", "v5 ", "timing ", "checksum ",
                 "quant ", "done "))]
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
