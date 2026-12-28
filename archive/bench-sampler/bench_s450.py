#!/usr/bin/env python3
"""s450 sampler quiet absolute bench [VM t1].

engine-v19-kvauto only (shipped sampler), fresh unproved build,
pp128 (engine-v17/ids_pp128.txt) gen128 seed42, taskset -c 3,
--kv f32 --load-threads 1. Interleaved greedy vs temp configs,
3 rounds, config order rotates, loadavg recorded per round.

Gate: seeded-identical repeat -- gen_sha identical across rounds
per config; greedy gen_sha == 6f9867799d6f (shipped pp128/gen128
gate). Claim = absolute temp decode tok/s at quiet load plus
paired same-round ratio vs greedy; t0.7k0 (full-softmax path,
top-k disabled) is the in-binary control quantifying the top-k
win in absolute terms.
"""
import hashlib
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
CPU = os.environ.get("CPU", "3")
ROUNDS = int(os.environ.get("ROUNDS", "3"))
BIN = os.path.join(HERE, "bin", "engine_kvauto_s450")
# (label, temp, top_k)
CONFIGS = [("greedy", "0", "40"), ("t0.7k20", "0.7", "20"),
           ("t0.7k40", "0.7", "40"), ("t1.0k40", "1.0", "40"),
           ("t0.7k0", "0.7", "0")]


def build():
    os.makedirs(os.path.join(HERE, "bin"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "runs-s450"), exist_ok=True)
    if os.path.exists(BIN):
        print(f"reuse {BIN} {os.path.getsize(BIN)} B")
        return
    rattle = os.path.expanduser("~/workspace/openrattle-01736db1/rattle")
    crate = "engine_kvautos450"
    cmd = ["build/rattle", "build", "--unproved", "-O3",
           "--threads", "2", "--crate-name", crate,
           "--output", BIN, "--library-crates",
           "core,os,access,heap,global,alloc,std,mapped",
           "core=library/core/src/lib.rt",
           "os=library/os/src/lib.rt,core",
           "access=library/access/src/lib.rt,core,os",
           "heap=library/heap/src/lib.rt,core,access,os",
           "global=library/global/src/lib.rt,core",
           "alloc=library/alloc/src/lib.rt,core,global",
           "std=library/std/src/lib.rt,core,access,alloc,global,heap,os",
           "mapped=library/mapped/src/lib.rt,core",
           f"{crate}={os.path.join(ROOT, 'engine-v19-kvauto', 'engine.rt')},"
           "core,std,mapped"]
    log = subprocess.run(cmd, cwd=rattle, capture_output=True, text=True)
    open(os.path.join(HERE, "build_kvauto_s450.log"), "w").write(
        log.stdout + log.stderr)
    assert log.returncode == 0, log.stdout[-2000:]
    n = (log.stdout + log.stderr).count("simplify")
    assert n == 1, ("simplify notes", n)
    print(f"built kvauto {os.path.getsize(BIN)} B, 1 simplify note as gated")


def run_one(label, temp, k, rnd, csv):
    out = os.path.join(HERE, "runs-s450", f"{label}_r{rnd}.txt")
    cmd = ["taskset", "-c", CPU, BIN, MODEL, "--ids", csv,
           "--gen", "128", "--temp", temp, "--seed", "42",
           "--top-k", k, "--kv", "f32", "--load-threads", "1"]
    t0 = time.time()
    with open(out, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    lines = open(out).read().splitlines()
    gen = [ln.split()[2] for ln in lines if ln.startswith("gen ")]
    gh = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
    pp = dec = None
    for ln in lines:
        if ln.startswith("timing "):
            kv = dict(p.split("=", 1) for p in ln.split()[1:] if "=" in p)
            pp, dec = float(kv["prefill_tok_s"]), float(kv["decode_tok_s"])
    # temp configs may stop early at im_end (gen < 128); decode
    # tok/s is over actual tokens, seeded gate compares full ids.
    assert rc == 0 and pp and dec and 64 <= len(gen) <= 128, \
        (label, rnd, rc, len(gen))
    print(f"[{label} r{rnd}] wall={time.time()-t0:.1f}s gen={len(gen)} pp={pp:.2f} "
          f"dec={dec:.2f} gen_sha={gh} loadavg={os.getloadavg()}")
    sys.stdout.flush()
    return pp, dec, gh


def main():
    build()
    ids = open(os.path.join(ROOT, "engine-v17", "ids_pp128.txt")).read().split()
    assert len(ids) == 128, len(ids)
    csv = ",".join(ids)
    print(f"loadavg_start={os.getloadavg()} cpu={CPU} rounds={ROUNDS} "
          f"pp128 gen128 seed42 kv=f32 [VM t1]")
    results = {}
    for rnd in range(1, ROUNDS + 1):
        print(f"loadavg_round{rnd}_start={os.getloadavg()}")
        cfgs = CONFIGS[rnd - 1:] + CONFIGS[:rnd - 1]
        for label, temp, k in cfgs:
            results.setdefault(label, {})[rnd] = run_one(label, temp, k, rnd, csv)
    print(f"loadavg_end={os.getloadavg()}")
    print("\n== summary [VM t1] absolute medians + paired ratio vs greedy")
    for label, temp, k in CONFIGS:
        shas = {results[label][r][2] for r in results[label]}
        assert len(shas) == 1, (label, shas)
        dec_r = [results[label][r][1] / results["greedy"][r][1]
                 for r in sorted(results[label])]
        pp_r = [results[label][r][0] / results["greedy"][r][0]
                for r in sorted(results[label])]
        med = lambda i: statistics.median([results[label][r][i]
                                           for r in results[label]])
        print(f"{label:9s} gen_sha={next(iter(shas))} pp={med(0):6.2f} "
              f"dec={med(1):6.2f} dec_all="
              f"{[round(results[label][r][1],2) for r in sorted(results[label])]} "
              f"paired_dec_vs_greedy median={statistics.median(dec_r):.3f} "
              f"ratios={[round(x,3) for x in dec_r]} "
              f"paired_pp median={statistics.median(pp_r):.3f}")
    assert results["greedy"][1][2] == "6f9867799d6f", results["greedy"][1][2]
    print("seeded-identical repeat gate: PASS all configs/rounds; "
          "greedy gen_sha == 6f9867799d6f")


if __name__ == "__main__":
    main()
