#!/usr/bin/env python3
"""Tuning probe: pp128 gen64 orig-drop chunk64, 2 rotating rounds.
Contenders t1/t2/t4 defaults vs t4 spin0 / spin50000 / min-bytes
2MiB (logits+gate/up/down only) and t2 min-bytes 2MiB.
Logs tune_<name>_<round>.txt; summary paired vs t1 same round."""
import hashlib
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
THR = os.path.join(HERE, "engine_threaded2")
BASE = [THR, "--prefill", "orig-drop", "--chunk", "64"]
CONTENDERS = {
    "t1": BASE + ["--threads", "1"],
    "t2min12": BASE + ["--threads", "2", "--min-bytes", "1200000"],
    "t2min15": BASE + ["--threads", "2", "--min-bytes", "1500000"],
    "t4min15": BASE + ["--threads", "4", "--min-bytes", "1500000"],
    "t2min2m": BASE + ["--threads", "2", "--min-bytes", "2097152"],
    "t4min2m": BASE + ["--threads", "4", "--min-bytes", "2097152"],
}
ROUNDS = int(os.environ.get("ROUNDS", "2"))


def main():
    names = list(CONTENDERS)
    results = {}
    print(f"loadavg_start={os.getloadavg()}")
    csv = ",".join(open(os.path.join(HERE, "ids_pp128.txt")).read().split())
    for rnd in range(1, ROUNDS + 1):
        order = names[rnd - 1:] + names[:rnd - 1]
        for name in order:
            out = os.path.join(HERE, f"tune2_{name}_{rnd}.txt")
            cmd = ["taskset", "-c", "0-3"] + CONTENDERS[name] + [
                MODEL, "--ids", csv, "--gen", "64"]
            # model path must be argv[1]: rebuild
            cmd = ["taskset", "-c", "0-3", THR, MODEL, "--ids", csv,
                   "--gen", "64", "--prefill", "orig-drop",
                   "--chunk", "64"] + CONTENDERS[name][len(BASE):]
            t0 = time.time()
            with open(out, "w") as f:
                rc = subprocess.run(cmd, stdout=f,
                                    stderr=subprocess.STDOUT).returncode
            wall = time.time() - t0
            lines = open(out).read().splitlines()
            gen = [ln.split()[2] for ln in lines if ln.startswith("gen ")]
            gh = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
            pp = dec = None
            pool = [ln for ln in lines if ln.startswith("pool ")]
            for ln in lines:
                if ln.startswith("timing "):
                    kv = dict(p.split("=", 1) for p in ln.split()[1:]
                              if "=" in p)
                    pp = float(kv["prefill_tok_s"])
                    dec = float(kv["decode_tok_s"])
            results.setdefault(name, []).append((rnd, pp, dec, gh))
            print(f"[tune round{rnd} {name}] rc={rc} wall_s={wall:.1f} "
                  f"pp={pp:.2f} dec={dec:.2f} gen_sha={gh}")
            for ln in pool:
                print(f"  {ln}")
            sys.stdout.flush()
    print(f"loadavg_end={os.getloadavg()}")
    print(f"gen_sha set={sorted({v[3] for vs in results.values() for v in vs})}")
    base = {v[0]: v for v in results["t1"]}
    for name in names:
        vs = results[name]
        pp_r = [v[1] / base[v[0]][1] for v in vs]
        dec_r = [v[2] / base[v[0]][2] for v in vs]
        print(f"  {name:10s} pp_med={statistics.median([v[1] for v in vs]):6.2f} "
              f"paired_pp={[round(x, 3) for x in pp_r]} "
              f"dec_med={statistics.median([v[2] for v in vs]):6.2f} "
              f"paired_dec={[round(x, 3) for x in dec_r]}")


if __name__ == "__main__":
    main()
