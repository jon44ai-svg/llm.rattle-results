#!/usr/bin/env python3
"""Interleaved [VM t1] bench: pp128 prefill + decode, v14 vs v13.

Contenders (taskset -c $CPU, default 1 = quiet at v14 start, loadavg ~0.1; paired
per-round ratios are the claim, absolutes are
phase-dependent; a fair bench may run in parallel, so
loadavg is printed per round and contention flagged):
  v13orig  v13 --prefill orig-drop --chunk 64
  v14orig  v14 --prefill orig-drop --chunk 64   (+ Q4 n4 vec epilogue)
  v13rep   v13 --chunk 128
  v14rep   v14 --chunk 128   (repack Q4 untouched: control)
Decode is untouched by v14 in both modes (control);
repack prefill is also untouched (matmat_rep_q4), so
v14rep paired pp ~1.0 is the second control and orig-drop
is the claim. perf-next follow-up: Q4 matmat ~11.7 ms/tok
prefill, +10% there ~= Q6 slice gain (~+6-7% pp).
ROUNDS/GEN/CPU env override (probe: ROUNDS=3 GEN=8).
Workload pp128 (ids_pp128.txt) gen128, 5 rounds, order rotates
by round: timing line splits prefill_tok_s / decode_tok_s
(127 decode steps). Per-run peak RSS via --one wrapper.
Logs run_pp128gen128_<name>_<round>.txt; summary to stdout
(redirect to bench.txt). gen_sha must match across contenders.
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
V13 = os.path.join(HERE, "..", "engine-v13", "engine_v13")
V14 = os.path.join(HERE, "engine_v14")
CPU = os.environ.get("CPU", "1")
CONTENDERS = {
    "v13orig": [V13, "--prefill", "orig-drop", "--chunk", "64"],
    "v14orig": [V14, "--prefill", "orig-drop", "--chunk", "64"],
    "v13rep": [V13, "--chunk", "128"],
    "v14rep": [V14, "--chunk", "128"],
}
BASE = {"orig": "v13orig", "rep": "v13rep"}
ROUNDS = int(os.environ.get("ROUNDS", "5"))
GEN = os.environ.get("GEN", "128")
LOGTAG = os.environ.get("LOGTAG", "")  # e.g. _probe: keep gen128 logs


def one(argv):
    out_path, cmd = argv[0], argv[1:]
    with open(out_path, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"rc={rc} rss_kb={rss_kb}")
    return rc


def main():
    names = list(CONTENDERS)
    results = {}
    print(f"loadavg_start={os.getloadavg()} cpu={CPU}")
    csv = ",".join(open(os.path.join(HERE, "ids_pp128.txt")).read().split())
    for rnd in range(1, ROUNDS + 1):
        print(f"loadavg_round{rnd}_start={os.getloadavg()}")
        order = names[rnd - 1:] + names[:rnd - 1]
        for name in order:
            out = os.path.join(
                HERE, f"run_pp128gen128{LOGTAG}_{name}_{rnd}.txt")
            exe_args = CONTENDERS[name]
            cmd = [sys.executable, os.path.abspath(__file__), "--one",
                   out, "taskset", "-c", CPU, exe_args[0], MODEL,
                   "--ids", csv, "--gen", GEN] + exe_args[1:]
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True)
            wall = time.time() - t0
            lines = open(out).read().splitlines()
            keep = [ln for ln in lines if ln.startswith(
                ("weights ", "rss ", "v13 ", "v14 ", "timing ",
                 "checksum ", "done "))]
            gen = [ln.split()[2] for ln in lines
                   if ln.startswith("gen ")]
            gh = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
            pp = dec = None
            for ln in lines:
                if ln.startswith("timing "):
                    kv = dict(p.split("=", 1) for p in ln.split()[1:]
                              if "=" in p)
                    pp = float(kv["prefill_tok_s"])
                    dec = float(kv["decode_tok_s"])
            rss = int(r.stdout.strip().split("rss_kb=")[1])
            results.setdefault(name, []).append((rnd, pp, dec, rss, gh))
            print(f"[pp128gen128 round{rnd} {name}] "
                  f"{r.stdout.strip()} wall_s={wall:.1f} "
                  f"gen_n={len(gen)} gen_sha={gh}")
            for ln in keep:
                print(f"  {ln}")
            sys.stdout.flush()
    print(f"loadavg_end={os.getloadavg()}")
    print("\n== summary: tok/s median [range], paired ratio vs v13 same mode")
    shas = {v[4] for vs in results.values() for v in vs}
    print(f"pp128gen128: gen_sha set={sorted(shas)}")
    for name in names:
        vs = results[name]
        mode = "orig" if name.endswith("orig") else "rep"
        base = {v[0]: v for v in results[BASE[mode]]}
        pp_r = [v[1] / base[v[0]][1] for v in vs]
        dec_r = [v[2] / base[v[0]][2] for v in vs]
        pps = [v[1] for v in vs]
        decs = [v[2] for v in vs]
        print(f"  {name:8s} pp {statistics.median(pps):6.2f} "
              f"[{min(pps):.2f}-{max(pps):.2f}] "
              f"paired_pp median={statistics.median(pp_r):.3f} "
              f"ratios={[round(x, 3) for x in pp_r]}")
        print(f"  {'':8s} dec {statistics.median(decs):6.2f} "
              f"[{min(decs):.2f}-{max(decs):.2f}] "
              f"paired_dec median={statistics.median(dec_r):.3f} "
              f"ratios={[round(x, 3) for x in dec_r]} "
              f"rss_max_kb={max(v[3] for v in vs)}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        sys.exit(one(sys.argv[2:]))
    main()
