#!/usr/bin/env python3
"""Interleaved [VM t1] bench: pp128 + pp512 prefill, v8 chunk vs v7.

Contenders (taskset -c 3, gen16 so gen_sha/decode are controls):
  orig-drop: v7, v8 --chunk 32/64/128
  repack:    v7, v8 --chunk 64/128
pp128 (ids_pp128.txt) 4 rounds, pp512 (ids_pp512.txt = pp128
tiled x4, timing-only prompt) 3 rounds; contender order rotates
by round within each workload. Per-run peak RSS via --one
wrapper. Logs run_<pp>gen16_<name>_<round>.txt; summary (median
[range] prefill tok/s + paired per-round ratio vs v7 same mode)
to stdout (redirect to bench.txt). gen_sha must match across all
contenders within a workload: chunk size is bit-identical.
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
V7 = os.path.join(HERE, "..", "engine-v7", "engine_v7")
V8 = os.path.join(HERE, "engine_v8")
CONTENDERS = {
    "v7orig": [V7, "--prefill", "orig-drop"],
    "v8c32orig": [V8, "--prefill", "orig-drop", "--chunk", "32"],
    "v8c64orig": [V8, "--prefill", "orig-drop", "--chunk", "64"],
    "v8c128orig": [V8, "--prefill", "orig-drop", "--chunk", "128"],
    "v7rep": [V7],
    "v8c64rep": [V8, "--chunk", "64"],
    "v8c128rep": [V8, "--chunk", "128"],
}
WORKLOADS = [("pp128", "ids_pp128.txt", 4), ("pp512", "ids_pp512.txt", 3)]
GEN = "16"
PREFIX = "run"
if len(sys.argv) > 1 and sys.argv[1] in ("orig", "rep"):
    # Focused rerun: one mode only, gen1, more rounds (bench.txt
    # was contention-phase dominated in absolute tok/s).
    keys = (("v7orig", "v8c64orig", "v8c128orig") if sys.argv[1] == "orig"
            else ("v7rep", "v8c64rep", "v8c128rep"))
    CONTENDERS = {k: CONTENDERS[k] for k in keys}
    WORKLOADS = [("pp128", "ids_pp128.txt", 6),
                 ("pp512", "ids_pp512.txt", 4)]
    GEN = "1"
    PREFIX = "run2"
BASE = {"orig": "v7orig", "rep": "v7rep"}


def one(argv):
    out_path, cmd = argv[0], argv[1:]
    with open(out_path, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"rc={rc} rss_kb={rss_kb}")
    return rc


def main():
    names = list(CONTENDERS)
    results = {}  # (workload, name) -> [(round, pp_tok_s, rss_kb, gen_sha)]
    print(f"loadavg_start={os.getloadavg()}")
    for workload, ids_file, rounds in WORKLOADS:
        csv = ",".join(open(os.path.join(HERE, ids_file)).read().split())
        for rnd in range(1, rounds + 1):
            order = names[rnd - 1:] + names[:rnd - 1]
            for name in order:
                out = os.path.join(
                    HERE, f"{PREFIX}_{workload}gen{GEN}_{name}_{rnd}.txt")
                exe_args = CONTENDERS[name]
                cmd = [sys.executable, os.path.abspath(__file__), "--one",
                       out, "taskset", "-c", "3", exe_args[0], MODEL,
                       "--ids", csv, "--gen", GEN] + exe_args[1:]
                t0 = time.time()
                r = subprocess.run(cmd, capture_output=True, text=True)
                wall = time.time() - t0
                lines = open(out).read().splitlines()
                keep = [ln for ln in lines if ln.startswith(
                    ("weights ", "rss ", "v7 ", "v8 ", "timing ",
                     "checksum ", "done "))]
                gen = [ln.split()[2] for ln in lines
                       if ln.startswith("gen ")]
                gh = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
                pp = dec = rss = None
                for ln in lines:
                    if ln.startswith("timing "):
                        kv = dict(p.split("=", 1) for p in ln.split()[1:]
                                  if "=" in p)
                        pp = float(kv["prefill_tok_s"])
                        dec = float(kv["decode_tok_s"])
                rss = int(r.stdout.strip().split("rss_kb=")[1])
                results.setdefault((workload, name), []).append(
                    (rnd, pp, dec, rss, gh))
                print(f"[{workload}gen{GEN} round{rnd} {name}] "
                      f"{r.stdout.strip()} wall_s={wall:.1f} "
                      f"gen_n={len(gen)} gen_sha={gh}")
                for ln in keep:
                    print(f"  {ln}")
                sys.stdout.flush()
    print(f"loadavg_end={os.getloadavg()}")
    print("\n== summary: prefill tok/s median [range], paired ratio vs v7")
    for workload, _, _ in WORKLOADS:
        shas = {v[4] for (w, _), vs in results.items() if w == workload
                for v in vs}
        print(f"{workload}: gen_sha set={sorted(shas)}")
        for name in names:
            vs = results[(workload, name)]
            pps = [v[1] for v in vs]
            decs = [v[2] for v in vs]
            rss = max(v[3] for v in vs)
            mode = "orig" if name.endswith("orig") else "rep"
            base = {v[0]: v[1] for v in results[(workload, BASE[mode])]}
            ratios = [v[1] / base[v[0]] for v in vs]
            print(f"  {name:12s} pp {statistics.median(pps):6.2f} "
                  f"[{min(pps):.2f}-{max(pps):.2f}] "
                  f"paired_vs_v7 median={statistics.median(ratios):.3f} "
                  f"ratios={[round(x, 3) for x in ratios]} "
                  f"decode_med={statistics.median(decs):.2f} "
                  f"rss_max_kb={rss}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        sys.exit(one(sys.argv[2:]))
    main()
