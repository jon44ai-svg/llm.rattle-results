#!/usr/bin/env python3
"""Paired interleaved [VM t1] bench s189: v17 vs v19-topk.

pp128 gen64, greedy and temp0.7/top-k40/seed42, taskset -c
$CPU(3), order rotates per round, ROUNDS env (default 3).
Gen ids must match v17 exactly every run (greedy gen_sha is
the pp128/gen128 gate in check.py; here gen64 ids compared
pairwise). Paired same-round ratios are the claim; absolutes
are contention-dependent. Prefill ratio is the control for
the temp mode (sampler does not run in prefill).
"""
import hashlib
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
V17 = os.path.join(HERE, "engine_v17_ref")
V19 = os.path.join(HERE, "engine_v19topk")
CPU = os.environ.get("CPU", "3")
ROUNDS = int(os.environ.get("ROUNDS", "3"))
CONTENDERS = {
    "v17greedy": [V17],
    "v19greedy": [V19],
    "v17temp": [V17, "--temp", "0.7", "--top-k", "40", "--seed", "42"],
    "v19temp": [V19, "--temp", "0.7", "--top-k", "40", "--seed", "42"],
}
BASE = {"greedy": "v17greedy", "temp": "v17temp"}


def main():
    names = list(CONTENDERS)
    csv = ",".join(open(os.path.join(
        HERE, "..", "engine-v17", "ids_pp128.txt")).read().split())
    assert len(csv.split(",")) == 128
    results = {}
    print(f"loadavg_start={os.getloadavg()} cpu={CPU} rounds={ROUNDS} [VM t1]")
    for rnd in range(1, ROUNDS + 1):
        print(f"loadavg_round{rnd}_start={os.getloadavg()}")
        order = names[rnd - 1:] + names[:rnd - 1]
        for name in order:
            exe = CONTENDERS[name]
            cmd = ["taskset", "-c", CPU, exe[0], MODEL,
                   "--ids", csv, "--gen", "64"] + exe[1:]
            t0 = time.time()
            p = subprocess.run(cmd, capture_output=True, text=True)
            wall = time.time() - t0
            gen = [ln.split()[2] for ln in p.stdout.splitlines()
                   if ln.startswith("gen ")]
            gh = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
            pp = dec = None
            for ln in p.stdout.splitlines():
                if ln.startswith("timing "):
                    kv = dict(x.split("=", 1) for x in ln.split()[1:]
                              if "=" in x)
                    pp, dec = float(kv["prefill_tok_s"]), float(kv["decode_tok_s"])
            assert p.returncode == 0 and pp and dec, (name, rnd, p.returncode)
            results.setdefault(name, []).append((rnd, pp, dec, gh, len(gen)))
            print(f"[round{rnd} {name}] wall_s={wall:.1f} pp={pp:.2f} "
                  f"dec={dec:.2f} gen_n={len(gen)} gen_sha={gh}")
            sys.stdout.flush()
    print(f"loadavg_end={os.getloadavg()}")
    for mode, base in BASE.items():
        shas = {v[3] for n in (base, "v19" + mode) for v in results[n]}
        print(f"\n== {mode} gen_sha set={sorted(shas)} [VM t1]")
        assert len(shas) == 1, (mode, shas)
    for name in names:
        vs = results[name]
        mode = name[3:]
        base = {v[0]: v for v in results[BASE[mode]]}
        pp_r = [v[1] / base[v[0]][1] for v in vs]
        dec_r = [v[2] / base[v[0]][2] for v in vs]
        print(f"  {name:10s} pp med {statistics.median([v[1] for v in vs]):6.2f} "
              f"paired_pp median={statistics.median(pp_r):.3f} "
              f"ratios={[round(x, 3) for x in pp_r]}")
        print(f"  {'':10s} dec med {statistics.median([v[2] for v in vs]):6.2f} "
              f"paired_dec median={statistics.median(dec_r):.3f} "
              f"ratios={[round(x, 3) for x in dec_r]}")


if __name__ == "__main__":
    main()
