#!/usr/bin/env python3
"""s574 exact gates [VM t1]: pp128/gen128 gen_sha pins
(f32 6f9867799d6f, f16 4a9dee8c4031) + Paris.
Contention-proof identity only; no speed claim here.
Bin in /tmp/s574 (build.sh)."""
import hashlib, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("BIN", "/tmp/s574/engine_ropehoist_s574")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(HERE, "ids_pp128.txt")).read().split())
fails = []

def gate(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {label} {detail}", flush=True)
    if not cond:
        fails.append(label)

def run(args, timeout=1800):
    t0 = time.time()
    r = subprocess.run(["taskset", "-c", "3", BIN, MODEL] + args,
                       capture_output=True, text=True, timeout=timeout)
    return r, time.time() - t0

def gen_sha(r):
    ids = [ln.split()[2] for ln in r.stdout.splitlines()
           if ln.startswith("gen ")]
    return hashlib.sha256(",".join(ids).encode()).hexdigest()[:12], len(ids)

def main():
    if not os.path.isfile(BIN):
        print(f"engine not found: {BIN} (run build.sh)", file=sys.stderr)
        return 2
    print(f"loadavg_start={os.getloadavg()} [VM t1]", flush=True)
    for kv, want in (("f32", "6f9867799d6f"), ("f16", "4a9dee8c4031")):
        r, wall = run(["--ids", IDS, "--gen", "128", "--chunk", "128",
                       "--kv", kv])
        got, n = gen_sha(r)
        banner = [ln for ln in r.stdout.splitlines()
                  if ln.startswith("v19-kvauto ")]
        print(f"[pp128gen128 kv={kv}] rc={r.returncode} wall_s={wall:.1f} "
              f"gen_sha={got} n={n} banner={banner[0] if banner else ''}",
              flush=True)
        gate(f"kv={kv} rc", r.returncode == 0)
        gate(f"kv={kv} gen_sha == {want}", got == want, got)
    r, wall = run(["--prompt", "What is the capital of France?",
                   "--gen", "32"])
    tail = [ln for ln in r.stdout.splitlines() if ln.strip()][-6:]
    print(f"[paris] rc={r.returncode} wall_s={wall:.1f} tail={tail}",
          flush=True)
    gate("paris rc", r.returncode == 0)
    gate("paris contains Paris", "Paris" in r.stdout)
    print(f"loadavg_end={os.getloadavg()}")
    print(f"{'ALL PASS' if not fails else 'FAILURES: ' + str(fails)}")
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())
