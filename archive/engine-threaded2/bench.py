#!/usr/bin/env python3
"""Interleaved [VM] bench: pp128 prefill + gen128 decode, threads.

MODE=orig (default): orig-drop --chunk 64 (v12 best pp58/dec30 t1),
  contenders v12 (control), t1, t2, t4.
MODE=rep: repack --chunk 128, contenders v12, t1, t2, t4.
taskset -c 0-3 for all (threaded needs >1 cpu; t1/v12 may migrate).
Order rotates per round; paired per-round ratios vs t1 (and t1 vs
v12) are the claim -- absolutes are phase/load dependent on the
~1.5-CPU-quota VM shared with other agents.
ROUNDS/GEN env override. Logs run_pp128gen128_<mode>_<name>_<r>.txt.
gen_sha must match across contenders. cpu/wall from child rusage.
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
V12 = os.path.join(HERE, "..", "engine-v12", "engine_v12")
THR = os.path.join(HERE, "engine_threaded2")
MODE = os.environ.get("MODE", "orig")
MODE_ARGS = (["--prefill", "orig-drop", "--chunk", "64"]
             if MODE == "orig" else ["--chunk", "128"])
CONTENDERS = {
    "v12": [V12] + MODE_ARGS,
    "t1": [THR] + MODE_ARGS + ["--threads", "1"],
    "t2": [THR] + MODE_ARGS + ["--threads", "2"],
    "t4": [THR] + MODE_ARGS + ["--threads", "4"],
}
ROUNDS = int(os.environ.get("ROUNDS", "5" if MODE == "orig" else "3"))
GEN = os.environ.get("GEN", "128")


def one(argv):
    out_path, cmd = argv[0], argv[1:]
    with open(out_path, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(f"rc={rc} rss_kb={ru.ru_maxrss} "
          f"user_s={ru.ru_utime:.2f} sys_s={ru.ru_stime:.2f}")
    return rc


def main():
    names = list(CONTENDERS)
    results = {}
    print(f"mode={MODE} rounds={ROUNDS} gen={GEN} "
          f"loadavg_start={os.getloadavg()}")
    csv = ",".join(open(os.path.join(HERE, "ids_pp128.txt")).read().split())
    for rnd in range(1, ROUNDS + 1):
        order = names[rnd - 1:] + names[:rnd - 1]
        for name in order:
            out = os.path.join(
                HERE, f"run_pp128gen128_{MODE}_{name}_{rnd}.txt")
            exe_args = CONTENDERS[name]
            cmd = [sys.executable, os.path.abspath(__file__), "--one",
                   out, "taskset", "-c", "0-3", exe_args[0], MODEL,
                   "--ids", csv, "--gen", GEN] + exe_args[1:]
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True)
            wall = time.time() - t0
            lines = open(out).read().splitlines()
            keep = [ln for ln in lines if ln.startswith(
                ("timing ", "pool ", "threads=", "done "))]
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
            kv = dict(p.split("=", 1) for p in r.stdout.split()
                      if "=" in p)
            cpu = float(kv["user_s"]) + float(kv["sys_s"])
            results.setdefault(name, []).append(
                (rnd, pp, dec, int(kv["rss_kb"]), gh, cpu / wall, cpu))
            print(f"[{MODE} round{rnd} {name}] {r.stdout.strip()} "
                  f"wall_s={wall:.1f} cpu_wall={cpu / wall:.2f} "
                  f"gen_n={len(gen)} gen_sha={gh}")
            for ln in keep:
                print(f"  {ln}")
            sys.stdout.flush()
    print(f"loadavg_end={os.getloadavg()}")
    print("\n== summary: tok/s median [range], paired ratio vs t1 "
          "(t1 vs v12)")
    shas = {v[4] for vs in results.values() for v in vs}
    print(f"{MODE} pp128gen128: gen_sha set={sorted(shas)}")
    for name in names:
        vs = results[name]
        base_name = "v12" if name == "t1" else "t1"
        base = {v[0]: v for v in results[base_name]}
        pp_r = [v[1] / base[v[0]][1] for v in vs]
        dec_r = [v[2] / base[v[0]][2] for v in vs]
        pps = [v[1] for v in vs]
        decs = [v[2] for v in vs]
        print(f"  {name:4s} pp {statistics.median(pps):6.2f} "
              f"[{min(pps):.2f}-{max(pps):.2f}] "
              f"paired_pp_vs_{base_name} median="
              f"{statistics.median(pp_r):.3f} "
              f"ratios={[round(x, 3) for x in pp_r]}")
        print(f"  {'':4s} dec {statistics.median(decs):6.2f} "
              f"[{min(decs):.2f}-{max(decs):.2f}] "
              f"paired_dec_vs_{base_name} median="
              f"{statistics.median(dec_r):.3f} "
              f"ratios={[round(x, 3) for x in dec_r]} "
              f"cpu_wall_med={statistics.median([v[5] for v in vs]):.2f} "
              f"cpu_s_med={statistics.median([v[6] for v in vs]):.1f} "
              f"rss_max_kb={max(v[3] for v in vs)}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        sys.exit(one(sys.argv[2:]))
    main()
