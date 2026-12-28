#!/usr/bin/env python3
"""Paired interleaved [VM t1] temp-decode bench s182.

pp128 (../engine-v17/ids_pp128.txt) gen64, --temp 0.7
--seed 42, top-k 20 and 40, v17 (collect+full-sort sampler)
vs v18-topk (threshold-select), taskset -c $CPU(3), order
rotates per round, ROUNDS env (default 3). Seeded gen ids
must match v17 exactly every run. Paired same-round decode
ratio is the claim; absolutes are contention-dependent.
Prefill ratio is the same-code control. V17 env = baseline
binary (default /tmp/engine_v17_s182, fresh-built v17).
"""
import hashlib
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
V17 = os.environ.get("V17", "/tmp/engine_v17_s182")
V18 = os.path.join(HERE, "engine_v18topk")
CPU = os.environ.get("CPU", "3")
ROUNDS = int(os.environ.get("ROUNDS", "3"))
CONTENDERS = {
    "v17k40": [V17, "--top-k", "40"],
    "v18k40": [V18, "--top-k", "40"],
    "v17k20": [V17, "--top-k", "20"],
    "v18k20": [V18, "--top-k", "20"],
}
BASE = {"k40": "v17k40", "k20": "v17k20"}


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
            out = os.path.join(HERE, f"run_temp_{name}_{rnd}.txt")
            exe = CONTENDERS[name]
            cmd = ["taskset", "-c", CPU, exe[0], MODEL,
                   "--ids", csv, "--gen", "64",
                   "--temp", "0.7", "--seed", "42"] + exe[1:]
            t0 = time.time()
            with open(out, "w") as f:
                rc = subprocess.run(cmd, stdout=f,
                                    stderr=subprocess.STDOUT).returncode
            wall = time.time() - t0
            lines = open(out).read().splitlines()
            gen = [ln.split()[2] for ln in lines if ln.startswith("gen ")]
            gh = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
            pp = dec = None
            for ln in lines:
                if ln.startswith("timing "):
                    kv = dict(p.split("=", 1) for p in ln.split()[1:]
                              if "=" in p)
                    pp, dec = float(kv["prefill_tok_s"]), float(kv["decode_tok_s"])
            assert rc == 0 and pp and dec, (name, rnd, rc)
            results.setdefault(name, []).append((rnd, pp, dec, gh, len(gen)))
            print(f"[round{rnd} {name}] rc={rc} wall_s={wall:.1f} "
                  f"pp={pp:.2f} dec={dec:.2f} gen_n={len(gen)} gen_sha={gh}")
            sys.stdout.flush()
    print(f"loadavg_end={os.getloadavg()}")
    for mode in ("k40", "k20"):
        shas = {v[3] for n in (BASE[mode], "v18" + mode)
                for v in results[n]}
        print(f"\n== {mode} gen_sha set={sorted(shas)} [VM t1]")
        assert len(shas) == 1, (mode, shas)
    for name in names:
        vs = results[name]
        mode = name[3:]
        base = {v[0]: v for v in results[BASE[mode]]}
        pp_r = [v[1] / base[v[0]][1] for v in vs]
        dec_r = [v[2] / base[v[0]][2] for v in vs]
        print(f"  {name:7s} pp med {statistics.median([v[1] for v in vs]):6.2f} "
              f"paired_pp median={statistics.median(pp_r):.3f} "
              f"ratios={[round(x, 3) for x in pp_r]}")
        print(f"  {'':7s} dec med {statistics.median([v[2] for v in vs]):6.2f} "
              f"paired_dec median={statistics.median(dec_r):.3f} "
              f"ratios={[round(x, 3) for x in dec_r]}")


if __name__ == "__main__":
    main()
