#!/usr/bin/env python3
"""Paired interleaved [VM t1] bench s153: v17 vs v18-argmax.

pp128 gen128 (../engine-v17/ids_pp128.txt), taskset -c $CPU(3),
order rotates per round, ROUNDS env (default 7). Modes: rep
(--chunk 128; prefill-final + decode fused) and orig
(--prefill orig-drop --chunk 64; decode fused, prefill arena
control). gen_sha must be single-valued 6f9867799d6f.
V17 env = baseline binary (default /tmp/engine_v17_s153, built
fresh from ../engine-v17/engine.rt). Paired same-round ratio is
the claim; absolutes are contention/phase-dependent.
"""
import hashlib
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
V17 = os.environ.get("V17", "/tmp/engine_v17_s153")
V18 = os.path.join(HERE, "engine_v18argmax")
CPU = os.environ.get("CPU", "3")
ROUNDS = int(os.environ.get("ROUNDS", "7"))
CONTENDERS = {
    "v17rep": [V17, "--chunk", "128"],
    "v18rep": [V18, "--chunk", "128"],
    "v17orig": [V17, "--prefill", "orig-drop", "--chunk", "64"],
    "v18orig": [V18, "--prefill", "orig-drop", "--chunk", "64"],
}
BASE = {"orig": "v17orig", "rep": "v17rep"}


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
            out = os.path.join(HERE, f"run_pp128gen128_{name}_{rnd}.txt")
            exe = CONTENDERS[name]
            cmd = ["taskset", "-c", CPU, exe[0], MODEL,
                   "--ids", csv, "--gen", "128"] + exe[1:]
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
            results.setdefault(name, []).append((rnd, pp, dec, gh))
            print(f"[round{rnd} {name}] rc={rc} wall_s={wall:.1f} "
                  f"pp={pp:.2f} dec={dec:.2f} gen_n={len(gen)} gen_sha={gh}")
            sys.stdout.flush()
    print(f"loadavg_end={os.getloadavg()}")
    shas = {v[3] for vs in results.values() for v in vs}
    print(f"\n== summary [VM t1] gen_sha set={sorted(shas)}")
    for name in names:
        vs = results[name]
        mode = "orig" if name.endswith("orig") else "rep"
        base = {v[0]: v for v in results[BASE[mode]]}
        pp_r = [v[1] / base[v[0]][1] for v in vs]
        dec_r = [v[2] / base[v[0]][2] for v in vs]
        print(f"  {name:8s} pp med {statistics.median([v[1] for v in vs]):6.2f} "
              f"paired_pp median={statistics.median(pp_r):.3f} "
              f"ratios={[round(x, 3) for x in pp_r]}")
        print(f"  {'':8s} dec med {statistics.median([v[2] for v in vs]):6.2f} "
              f"paired_dec median={statistics.median(dec_r):.3f} "
              f"ratios={[round(x, 3) for x in dec_r]}")


if __name__ == "__main__":
    main()
