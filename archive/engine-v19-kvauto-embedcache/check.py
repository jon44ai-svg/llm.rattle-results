#!/usr/bin/env python3
"""s576 gates [VM t1]: exact gen_sha + Paris + in-engine
counters vs s477 model (153 hits/102 misses pp128gen128),
paired candidate/shipped interleaved S C C S S C (adjacent
pairs + shipped A/A), taskset -c 3. Shipped binary from
/tmp/bench6 (bench-fair6), provenance self-checked by its
gen_sha pin in every run."""
import hashlib, os, re, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
CAND = os.environ.get("CAND", "/tmp/s576/engine_v19kvauto_embedcache")
SHIP = os.environ.get("SHIP", "/tmp/bench6/engine_v19kvauto")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(HERE, "ids_pp128.txt")).read().split())
fails = []

def gate(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {label} {detail}", flush=True)
    if not cond:
        fails.append(label)

def run(binpath, args):
    t0 = time.time()
    r = subprocess.run(["taskset", "-c", "3", binpath, MODEL] + args,
                       capture_output=True, text=True, timeout=1200)
    return r, time.time() - t0

def parse(r):
    gen = [ln.split()[2] for ln in r.stdout.splitlines()
           if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
    m = re.search(r"prefill_tok_s=([\d.]+).*decode_tok_s=([\d.]+)",
                  r.stdout)
    c = re.search(r"embedcache hits=(\d+) misses=(\d+)", r.stdout)
    rss = re.findall(r"rss[^\n]*?(\d+)", r.stdout)
    return dict(sha=sha, n=len(gen),
                pp=float(m.group(1)) if m else None,
                dec=float(m.group(2)) if m else None,
                hits=int(c.group(1)) if c else None,
                misses=int(c.group(2)) if c else None,
                rss_lines=[ln for ln in r.stdout.splitlines()
                           if "rss" in ln.lower()])

def main():
    for b in (CAND, SHIP):
        if not os.path.isfile(b):
            print(f"missing {b}", file=sys.stderr); return 2
    print(f"loadavg_start={os.getloadavg()} [VM t1]", flush=True)
    # Paris verify, candidate.
    # Repack mode, not orig-drop: arena mode OOM-killed rc=-9
    # at loadavg 16.4 / MemAvailable ~0.8 GB (first attempt,
    # gates.txt history in README); load path does not affect
    # embed numerics.
    r, wall = run(CAND, ["--prompt", "What is the capital of France?",
                         "--gen", "32"])
    p = parse(r)
    print(f"[paris cand] rc={r.returncode} wall_s={wall:.1f} {p}",
          flush=True)
    gate("paris rc", r.returncode == 0)
    gate("paris answer", "Paris" in r.stdout)
    # Paired pp128/gen128, interleaved S C C S S C.
    seq = [("ship", SHIP), ("cand", CAND), ("cand", CAND),
           ("ship", SHIP), ("ship", SHIP), ("cand", CAND)]
    res = []
    for i, (name, b) in enumerate(seq):
        r, wall = run(b, ["--ids", IDS, "--gen", "128",
                          "--chunk", "128"])
        p = parse(r); p["name"] = name
        res.append(p)
        print(f"[r{i} {name}] rc={r.returncode} wall_s={wall:.1f} "
              f"sha={p['sha']} pp={p['pp']} dec={p['dec']} "
              f"hits={p['hits']} misses={p['misses']} "
              f"rss={p['rss_lines'][-1:] } load={os.getloadavg()}",
              flush=True)
        gate(f"r{i} {name} rc", r.returncode == 0)
        gate(f"r{i} {name} gen_sha pin", p["sha"] == "6f9867799d6f",
             p["sha"])
        if name == "cand":
            gate(f"r{i} counters 153/102",
                 (p["hits"], p["misses"]) == (153, 102),
                 f"{p['hits']}/{p['misses']}")
    # Adjacent paired ratios cand/ship: (1,0),(2,3),(5,4);
    # ship A/A: (3,0),(4,3) as spread control.
    def ratio(a, b, k):
        return res[a][k] / res[b][k]
    for k in ("dec", "pp"):
        pairs = [ratio(1, 0, k), ratio(2, 3, k), ratio(5, 4, k)]
        aa = [ratio(3, 0, k), ratio(4, 3, k)]
        print(f"paired cand/ship {k}: "
              f"{[round(v,4) for v in pairs]} "
              f"median={statistics.median(pairs):.4f} | "
              f"ship A/A {[round(v,4) for v in aa]} [VM t1]",
              flush=True)
    print(f"loadavg_end={os.getloadavg()}")
    print("ALL PASS" if not fails else f"FAILURES: {fails}")
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())
