#!/usr/bin/env python3
"""s144 paired [VM t1] bench: v17 base vs v18 fused gate+up.

pp128 gen128, repack mode (--chunk 128; decode is the claim,
prefill is the unchanged-path control) and optionally orig-drop
chunk64 (MODES=both; decode kernel identical, second sample).
Order rotates per round; paired same-round ratio is the claim
(parallel subagent contention on this VM makes absolutes move).
gen_sha must be single-valued 6f9867799d6f.
Env: CPU=3 ROUNDS=5 MODES=rep|both LOGTAG=
"""
import hashlib, os, resource, statistics, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
CPU = os.environ.get("CPU", "3"); ROUNDS = int(os.environ.get("ROUNDS", "5"))
MODES = os.environ.get("MODES", "rep"); LOGTAG = os.environ.get("LOGTAG", "")
ALL = {
 "v17rep": [os.path.join(HERE, "engine_v17_base"), "--chunk", "128"],
 "v18rep": [os.path.join(HERE, "engine_v18fg"), "--chunk", "128"],
 "v17orig": [os.path.join(HERE, "engine_v17_base"),
             "--prefill", "orig-drop", "--chunk", "64"],
 "v18orig": [os.path.join(HERE, "engine_v18fg"),
             "--prefill", "orig-drop", "--chunk", "64"],
}
CONT = {k: v for k, v in ALL.items() if MODES == "both" or k.endswith("rep")}

def one(argv):
    with open(argv[0], "w") as f:
        rc = subprocess.run(argv[1:], stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"rc={rc} rss_kb={resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}")
    return rc

def main():
    names = list(CONT); results = {}
    print(f"loadavg_start={os.getloadavg()} cpu={CPU} rounds={ROUNDS} modes={MODES} [VM t1]")
    csv = ",".join(open(os.path.join(HERE, "..", "engine-v17",
                                     "ids_pp128.txt")).read().split())
    assert len(csv.split(",")) == 128
    for rnd in range(1, ROUNDS + 1):
        print(f"loadavg_round{rnd}_start={os.getloadavg()}")
        for name in names[rnd - 1:] + names[:rnd - 1]:
            out = os.path.join(HERE, f"run_pp128gen128{LOGTAG}_{name}_{rnd}.txt")
            cmd = [sys.executable, os.path.abspath(__file__), "--one", out,
                   "taskset", "-c", CPU, CONT[name][0], MODEL,
                   "--ids", csv, "--gen", "128"] + CONT[name][1:]
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True)
            lines = open(out).read().splitlines()
            gen = [ln.split()[2] for ln in lines if ln.startswith("gen ")]
            gh = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
            pp = dec = None
            for ln in lines:
                if ln.startswith("timing "):
                    kv = dict(p.split("=", 1) for p in ln.split()[1:] if "=" in p)
                    pp = float(kv["prefill_tok_s"]); dec = float(kv["decode_tok_s"])
            rss = int(r.stdout.strip().split("rss_kb=")[1])
            results.setdefault(name, []).append((rnd, pp, dec, rss, gh))
            print(f"[round{rnd} {name}] {r.stdout.strip()} wall_s={time.time()-t0:.1f} "
                  f"gen_n={len(gen)} gen_sha={gh} pp={pp} dec={dec}")
            sys.stdout.flush()
    print(f"loadavg_end={os.getloadavg()}")
    print("\n== summary [VM t1]: tok/s median [range], paired ratio v18/v17 same mode+round")
    print(f"gen_sha set={sorted({v[4] for vs in results.values() for v in vs})}")
    for mode in ("rep", "orig"):
        if f"v17{mode}" not in results: continue
        base = {v[0]: v for v in results[f"v17{mode}"]}
        for name in (f"v17{mode}", f"v18{mode}"):
            vs = results[name]
            for i, lab in ((1, "pp"), (2, "dec")):
                vals = [v[i] for v in vs]
                ratios = [v[i] / base[v[0]][i] for v in vs]
                print(f"  {name:8s} {lab} {statistics.median(vals):6.2f} "
                      f"[{min(vals):.2f}-{max(vals):.2f}] paired median="
                      f"{statistics.median(ratios):.3f} ratios={[round(x,3) for x in ratios]}")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        sys.exit(one(sys.argv[2:]))
    main()
