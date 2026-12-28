#!/usr/bin/env python3
"""s526 sampler quiet idle bench [VM t1]. See README hypotheses (pre-registered).

Build shipped engine-v19-kvauto (unproved, 1 simplify note gated),
wait for idle gate (loadavg1m < 1.0, 3 polls 20s apart, budget
WAIT_MIN default 25), then 5 rounds pp128/gen128/seed42 taskset -c 3
--kv f32 --load-threads 1, config order rotates, greedy duplicated
as greedyAA A/A control. If gate times out, rounds still run but
are flagged non-idle (Hload failed, absolutes not idle-quotable).
"""
import hashlib, os, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
CPU = os.environ.get("CPU", "3")
ROUNDS = int(os.environ.get("ROUNDS", "5"))
WAIT_MIN = float(os.environ.get("WAIT_MIN", "25"))
BIN = os.path.join(HERE, "bin", "engine_kvauto_s526")
CONFIGS = [("greedy", "0", "40"), ("greedyAA", "0", "40"),
           ("t0.7k20", "0.7", "20"), ("t0.7k40", "0.7", "40"),
           ("t1.0k40", "1.0", "40"), ("t0.7k0", "0.7", "0")]
EXPECT_SHA = {"greedy": "6f9867799d6f", "greedyAA": "6f9867799d6f",
              "t0.7k20": "7c09491c1956", "t0.7k40": "0502eed405a8",
              "t1.0k40": "6b28e4514ae2", "t0.7k0": "ac594ef7738e"}

def build():
    os.makedirs(os.path.join(HERE, "bin"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    if os.path.exists(BIN):
        print(f"reuse {BIN} {os.path.getsize(BIN)} B", flush=True); return
    rattle = os.path.expanduser("~/workspace/openrattle-01736db1/rattle")
    crate = "engine_kvautos526"
    cmd = ["build/rattle", "build", "--unproved", "-O3", "--threads", "2",
           "--crate-name", crate, "--output", BIN, "--library-crates",
           "core,os,access,heap,global,alloc,std,mapped",
           "core=library/core/src/lib.rt", "os=library/os/src/lib.rt,core",
           "access=library/access/src/lib.rt,core,os",
           "heap=library/heap/src/lib.rt,core,access,os",
           "global=library/global/src/lib.rt,core",
           "alloc=library/alloc/src/lib.rt,core,global",
           "std=library/std/src/lib.rt,core,access,alloc,global,heap,os",
           "mapped=library/mapped/src/lib.rt,core",
           f"{crate}={os.path.join(ROOT, 'engine-v19-kvauto', 'engine.rt')},core,std,mapped"]
    log = subprocess.run(cmd, cwd=rattle, capture_output=True, text=True)
    open(os.path.join(HERE, "build.log"), "w").write(log.stdout + log.stderr)
    assert log.returncode == 0, log.stdout[-2000:]
    n = (log.stdout + log.stderr).count("simplify")
    assert n == 1, ("simplify notes", n)
    print(f"built kvauto {os.path.getsize(BIN)} B, 1 simplify note as gated", flush=True)

def wait_idle():
    t0 = time.time(); ok = 0
    while time.time() - t0 < WAIT_MIN * 60:
        la = os.getloadavg()
        ok = ok + 1 if la[0] < 1.0 else 0
        print(f"wait_idle t={time.time()-t0:.0f}s loadavg={tuple(round(x,2) for x in la)} ok_streak={ok}", flush=True)
        if ok >= 3:
            print(f"idle gate OPEN after {time.time()-t0:.0f}s", flush=True); return True
        time.sleep(20)
    print(f"idle gate TIMEOUT after {WAIT_MIN}min loadavg={os.getloadavg()} -- running flagged non-idle", flush=True)
    return False

def run_one(label, temp, k, rnd, csv):
    out = os.path.join(HERE, "runs", f"{label}_r{rnd}.txt")
    cmd = ["taskset", "-c", CPU, BIN, MODEL, "--ids", csv, "--gen", "128",
           "--temp", temp, "--seed", "42", "--top-k", k,
           "--kv", "f32", "--load-threads", "1"]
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
    assert rc == 0 and pp and dec and 64 <= len(gen) <= 128, (label, rnd, rc, len(gen))
    print(f"[{label} r{rnd}] wall={time.time()-t0:.1f}s gen={len(gen)} pp={pp:.2f} dec={dec:.2f} gen_sha={gh} loadavg={tuple(round(x,2) for x in os.getloadavg())}", flush=True)
    return pp, dec, gh

def main():
    build()
    idle = wait_idle()
    if not idle and os.environ.get("RUN_ON_TIMEOUT", "1") == "0":
        print("RUN_ON_TIMEOUT=0 and gate shut: no rounds run"); return
    ids = open(os.path.join(ROOT, "engine-v17", "ids_pp128.txt")).read().split()
    assert len(ids) == 128
    csv = ",".join(ids)
    print(f"idle_gate={idle} loadavg_start={os.getloadavg()} cpu={CPU} rounds={ROUNDS} pp128 gen128 seed42 kv=f32 [VM t1]", flush=True)
    results = {}
    for rnd in range(1, ROUNDS + 1):
        print(f"loadavg_round{rnd}_start={tuple(round(x,2) for x in os.getloadavg())}", flush=True)
        cfgs = CONFIGS[rnd - 1:] + CONFIGS[:rnd - 1]
        for label, temp, k in cfgs:
            results.setdefault(label, {})[rnd] = run_one(label, temp, k, rnd, csv)
    print(f"loadavg_end={os.getloadavg()}")
    print("\n== summary [VM t1] absolute medians + paired ratio vs greedy")
    for label, temp, k in CONFIGS:
        shas = {results[label][r][2] for r in results[label]}
        dec_r = [results[label][r][1] / results["greedy"][r][1] for r in sorted(results[label])]
        pp_r = [results[label][r][0] / results["greedy"][r][0] for r in sorted(results[label])]
        med = lambda i: statistics.median([results[label][r][i] for r in results[label]])
        print(f"{label:9s} gen_sha={sorted(shas)} expect={EXPECT_SHA[label]} sha_ok={shas=={EXPECT_SHA[label]}} pp={med(0):6.2f} dec={med(1):6.2f} dec_all={[round(results[label][r][1],2) for r in sorted(results[label])]} pp_all={[round(results[label][r][0],2) for r in sorted(results[label])]} paired_dec median={statistics.median(dec_r):.4f} ratios={[round(x,4) for x in dec_r]} paired_pp median={statistics.median(pp_r):.4f}")
    print(f"idle_gate={idle}")

if __name__ == "__main__":
    main()
