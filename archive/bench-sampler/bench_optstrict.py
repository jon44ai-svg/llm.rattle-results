#!/usr/bin/env python3
"""s297 sampler bench: v17 vs engine-v19-optstrict-kvguard paired [VM t1].

pp64 (first 64 of engine-v17/ids_pp128.txt) gen32, seed 42,
taskset -c $CPU(3), order rotates per round, ROUNDS env
(default 3). Configs sweep temp/top-k incl. controls:
greedy (temp 0), k=0 full-softmax and k=300 fallback (both
keep v17 path in optstrict, expect ratio ~1). Optstrict =
combine-strict+opt-strict+kv16-guard, --kv f32 --load-threads 1, 1 known
simplify note gated; v17 zero.

Gate: seeded gen ids identical v17 vs optstrict for every config
every round (gen_sha single-valued per config). Claim =
paired same-round decode ratio median; prefill ratio is the
same-code control. Absolutes are contention-dependent;
loadavg disclosed per round.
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
ENGINES = {"v17": os.path.join(HERE, "bin", "engine_v17"),
           "optstrict": os.path.join(HERE, "bin", "engine_optstrict")}
# (label, temp, top_k)
CONFIGS = [("greedy", "0", "40"), ("t0.7k5", "0.7", "5"),
           ("t0.7k20", "0.7", "20"), ("t0.7k40", "0.7", "40"),
           ("t0.7k256", "0.7", "256"), ("t1.0k20", "1.0", "20"),
           ("t0.7k0", "0.7", "0"), ("t0.7k300", "0.7", "300")]


def build():
    os.makedirs(os.path.join(HERE, "bin"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    rattle = os.path.expanduser(
        "~/workspace/openrattle-01736db1/rattle")
    srcs = {"v17": "engine-v17", "optstrict": "engine-v19-optstrict-kvguard"}
    for name, d in srcs.items():
        out = ENGINES[name]
        if os.path.exists(out):
            continue
        crate = f"engine_{name}sampler"
        cmd = ["build/rattle", "build", "--unproved", "-O3",
               "--threads", "2", "--crate-name", crate,
               "--output", out, "--library-crates",
               "core,os,access,heap,global,alloc,std,mapped",
               "core=library/core/src/lib.rt",
               "os=library/os/src/lib.rt,core",
               "access=library/access/src/lib.rt,core,os",
               "heap=library/heap/src/lib.rt,core,access,os",
               "global=library/global/src/lib.rt,core",
               "alloc=library/alloc/src/lib.rt,core,global",
               "std=library/std/src/lib.rt,core,access,alloc,"
               "global,heap,os",
               "mapped=library/mapped/src/lib.rt,core",
               f"{crate}={os.path.join(ROOT, d, 'engine.rt')},"
               "core,std,mapped"]
        log = subprocess.run(cmd, cwd=rattle, capture_output=True,
                             text=True)
        open(os.path.join(HERE, f"build_{name}_s297.log"), "w").write(
            log.stdout + log.stderr)
        assert log.returncode == 0, (name, log.stdout[-2000:])
        n=(log.stdout+log.stderr).count("simplify"); assert n==(1 if name=="optstrict" else 0),(name,n)
        print(f"built {name} {os.path.getsize(out)} B, "
              "simplify notes as gated")


def run_one(engine, label, temp, k, rnd, csv):
    out = os.path.join(HERE, "runs", f"{label}_{engine}_{rnd}.txt")
    cmd = ["taskset", "-c", CPU, ENGINES[engine], MODEL,
           "--ids", csv, "--gen", "32", "--temp", temp,
           "--seed", "42", "--top-k", k]
    if engine == "optstrict":
        cmd += ["--kv", "f32", "--load-threads", "1"]
    t0 = time.time()
    with open(out, "w") as f:
        rc = subprocess.run(cmd, stdout=f,
                            stderr=subprocess.STDOUT).returncode
    lines = open(out).read().splitlines()
    gen = [ln.split()[2] for ln in lines if ln.startswith("gen ")]
    gh = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
    pp = dec = None
    for ln in lines:
        if ln.startswith("timing "):
            kv = dict(p.split("=", 1) for p in ln.split()[1:]
                      if "=" in p)
            pp, dec = float(kv["prefill_tok_s"]), float(
                kv["decode_tok_s"])
    assert rc == 0 and pp and dec and len(gen) == 32, (
        label, engine, rnd, rc, len(gen))
    print(f"[{label} r{rnd} {engine}] wall={time.time()-t0:.1f}s "
          f"pp={pp:.2f} dec={dec:.2f} gen_sha={gh}")
    sys.stdout.flush()
    return pp, dec, gh


def main():
    build()
    ids = open(os.path.join(
        ROOT, "engine-v17", "ids_pp128.txt")).read().split()[:64]
    csv = ",".join(ids)
    print(f"loadavg_start={os.getloadavg()} cpu={CPU} "
          f"rounds={ROUNDS} pp64 gen32 seed42 [VM t1]")
    results = {}
    for rnd in range(1, ROUNDS + 1):
        print(f"loadavg_round{rnd}_start={os.getloadavg()}")
        jobs = [(label, temp, k, eng) for label, temp, k in CONFIGS
                for eng in ENGINES]
        jobs = jobs[rnd - 1:] + jobs[:rnd - 1] if rnd > 1 else jobs
        # interleave engines per config, rotate config order
        jobs = []
        cfgs = CONFIGS[rnd - 1:] + CONFIGS[:rnd - 1]
        for label, temp, k in cfgs:
            pair = ["v17", "optstrict"] if rnd % 2 else ["optstrict", "v17"]
            jobs += [(label, temp, k, e) for e in pair]
        for label, temp, k, eng in jobs:
            results.setdefault((label, eng), {})[rnd] = run_one(
                eng, label, temp, k, rnd, csv)
    print(f"loadavg_end={os.getloadavg()}")
    print("\n== summary [VM t1] paired same-round ratios optstrict/v17")
    for label, temp, k in CONFIGS:
        shas = {results[(label, e)][r][2] for e in ENGINES
                for r in results[(label, e)]}
        assert len(shas) == 1, (label, shas)
        pp_r = [results[(label, "optstrict")][r][0] /
                results[(label, "v17")][r][0]
                for r in sorted(results[(label, "v17")])]
        dec_r = [results[(label, "optstrict")][r][1] /
                 results[(label, "v17")][r][1]
                 for r in sorted(results[(label, "v17")])]
        med = lambda e, i: statistics.median(
            [results[(label, e)][r][i]
             for r in results[(label, e)]])
        print(f"{label:9s} gen_sha={next(iter(shas))} "
              f"dec v17={med('v17',1):6.2f} optstrict={med('optstrict',1):6.2f} "
              f"paired_dec median={statistics.median(dec_r):.3f} "
              f"ratios={[round(x,3) for x in dec_r]} "
              f"paired_pp median={statistics.median(pp_r):.3f}")
    print("seeded-identical gate: PASS all configs/rounds")


if __name__ == "__main__":
    main()
