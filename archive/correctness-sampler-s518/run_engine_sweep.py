#!/usr/bin/env python3
"""s518 engine seeded sweep [VM t1] exactness only (H5/H6).

engine-v19-kvauto fresh unproved build in this dir, pp64
(first 64 of engine-v17/ids_pp128.txt) gen32, taskset -c 3,
--kv f32 --load-threads 1. Grid: seeds x (temp,k), each twice;
greedy/debug/edge probes. Raw log: engine-sweep.txt (this script
prints; caller tees). No perf claim.
"""
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
BIN = os.path.join(HERE, "bin", "engine_kvauto_s518")
GOLDEN = "11400714819323198485"
SEEDS = ["0", "1", "42", "12345", GOLDEN]
CONFIGS = [("0.7", "20"), ("1.0", "40"), ("0.7", "0"),
           ("0.7", "300"), ("2.0", "5"), ("0.1", "20")]


def build():
    os.makedirs(os.path.join(HERE, "bin"), exist_ok=True)
    if os.path.exists(BIN):
        print(f"reuse {BIN} {os.path.getsize(BIN)} B", flush=True)
        return
    rattle = os.path.expanduser("~/workspace/openrattle-01736db1/rattle")
    crate = "engine_kvautos518"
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
    open(os.path.join(HERE, "build.log"), "w").write(log.stdout + log.stderr)
    assert log.returncode == 0, log.stdout[-2000:]
    n = (log.stdout + log.stderr).count("simplify")
    assert n == 1, ("simplify notes", n)
    print(f"built kvauto {os.path.getsize(BIN)} B, 1 simplify note", flush=True)


CACHE = os.path.join(HERE, "sweep-cache.jsonl")
_seen = {}


def run(csv, temp, k, seed, debug=False):
    key = (temp, k, seed, debug)
    rep = _seen.get(key, 0)
    _seen[key] = rep + 1
    if os.path.exists(CACHE):
        for ln in open(CACHE):
            e = json.loads(ln)
            if (e["temp"], e["k"], e["seed"], e["debug"], e["rep"]) == \
                    (temp, k, seed, debug, rep):
                print(f"cached temp={temp} k={k} seed={seed} "
                      f"debug={int(debug)} rep={rep} sha={e['sha']}",
                      flush=True)
                class R:  # minimal stand-in
                    returncode = e["rc"]
                    stdout = e["stdout_tail"]
                    stderr = e["stderr_tail"]
                return R(), e["gen"], e["sha"]
    cmd = ["taskset", "-c", "3", BIN, MODEL, "--ids", csv,
           "--gen", "32", "--temp", temp, "--seed", seed,
           "--top-k", k, "--kv", "f32", "--load-threads", "1"]
    if debug:
        cmd.append("--debug")
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    gen = [ln.split()[2] for ln in r.stdout.splitlines()
           if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
    print(f"temp={temp} k={k} seed={seed} debug={int(debug)} rc={r.returncode} "
          f"gen={len(gen)} sha={sha} wall={time.time()-t0:.1f}s "
          f"loadavg1={os.getloadavg()[0]:.2f}", flush=True)
    with open(CACHE, "a") as f:
        f.write(json.dumps({"temp": temp, "k": k, "seed": seed,
                            "debug": debug, "rep": rep, "rc": r.returncode,
                            "gen": gen, "sha": sha,
                            "stdout_tail": r.stdout[-300:],
                            "stderr_tail": r.stderr[-300:]}) + "\n")
    return r, gen, sha


def main():
    build()
    ids = open(os.path.join(ROOT, "engine-v17", "ids_pp128.txt")).read().split()
    csv = ",".join(ids[:64])
    print(f"s518 sweep pp64/gen32 [VM t1] loadavg={os.getloadavg()}", flush=True)
    results = {}
    for temp, k in CONFIGS:
        for seed in SEEDS:
            pair = []
            for _ in range(2):
                r, gen, sha = run(csv, temp, k, seed)
                assert r.returncode == 0 and 1 <= len(gen) <= 32, \
                    (temp, k, seed, r.returncode, r.stderr[-500:])
                pair.append((gen, sha))
            assert pair[0] == pair[1], ("repeat mismatch", temp, k, seed)
            results[(temp, k, seed)] = pair[0][1]
    # H5: seed 0 == seed golden, every config
    for temp, k in CONFIGS:
        assert results[(temp, k, "0")] == results[(temp, k, GOLDEN)], (temp, k)
    print("H5 seed0==golden all configs PASS", flush=True)
    distinct = {results[("0.7", "20", s)] for s in ("0", "1", "42", "12345")}
    print(f"H5 distinct (0.7,20) seqs across seeds 0/1/42/12345: "
          f"{len(distinct)} {sorted(distinct)}", flush=True)
    assert len(distinct) >= 3
    # greedy: seed-invariant + debug-invariant
    greedy = {}
    for seed in SEEDS:
        r, gen, sha = run(csv, "0", "40", seed)
        assert r.returncode == 0
        greedy[seed] = sha
    assert len(set(greedy.values())) == 1, greedy
    r, gen, sha_dbg = run(csv, "0", "40", "42", debug=True)
    assert sha_dbg == greedy["42"], (sha_dbg, greedy)
    print(f"H5 greedy seed+debug invariant sha={greedy['42']}", flush=True)
    # temp debug invariance (want_top5 widening, k=20 and k=3<5)
    for k in ("20", "3"):
        _, _, sha = run(csv, "0.7", k, "42")
        _, _, sha_d = run(csv, "0.7", k, "42", debug=True)
        assert sha == sha_d, (k, sha, sha_d)
        print(f"H5 temp0.7 k={k} debug invariant sha={sha}", flush=True)
    # H6 edges
    # H6 predicted temp=-1 == greedy; measured: CLI rejects
    # (0<=temp<100 at parse), rc=1 'bad --temp "-1"'. Assert the
    # measured safe behaviour; hypothesis failure recorded in README.
    r_neg, gen_neg, _ = run(csv, "-1", "40", "42")
    assert r_neg.returncode != 0 and not gen_neg
    print(f"H6 temp=-1 rejected rc={r_neg.returncode} "
          f"stderr={r_neg.stderr.strip()[-80:]!r} (predicted greedy: FAILED)",
          flush=True)
    pair = [run(csv, "0.7", "1000000", "42")[2] for _ in range(2)]
    assert pair[0] == pair[1]
    print(f"H6 k=1000000 repeat-identical sha={pair[0]}", flush=True)
    r, gen, sha = run(csv, "nan", "20", "42")
    print(f"H6 temp=nan rc={r.returncode} gen={len(gen)} "
          f"stderr_tail={r.stderr.strip()[-200:]!r} "
          f"stdout_tail={r.stdout.strip()[-200:]!r}", flush=True)
    assert r.returncode != 0
    print(f"s518 sweep ALL PASS loadavg_end={os.getloadavg()}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
