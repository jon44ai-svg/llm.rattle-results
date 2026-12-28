#!/usr/bin/env python3
"""s473 confirm paired bench [VM t1] taskset -c 2.

Blocks [f16,f16,f32] x5; ABBA/BAAB rounds alternating.
pp128 gen128 chunk128. Append-only results.jsonl; rerun
resumes (skips completed mode/round/slot). Every run
gen_sha checked against shipped pin for its mode.
"""
import hashlib, json, math, os, re, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(ROOT, "engine-v17",
                                 "ids_pp128.txt")).read().split())
BINS = {"base": "/tmp/s473/engine_s473base",
        "cand": "/tmp/s473/engine_s473cand"}
PINS = {"f16": "4a9dee8c4031", "f32": "6f9867799d6f"}
CORE = os.environ.get("S473_CORE", "2")
OUT = os.path.join(HERE, "results.jsonl")

def run(name, kv):
    t0 = time.time()
    r = subprocess.run(["taskset", "-c", CORE, BINS[name], MODEL,
                        "--ids", IDS, "--gen", "128",
                        "--chunk", "128", "--kv", kv],
                       capture_output=True, text=True, timeout=1800)
    dec = re.search(r"decode_tok_s=([\d.]+)", r.stdout)
    pre = re.search(r"prefill_tok_s=([\d.]+)", r.stdout)
    ids = [ln.split()[2] for ln in r.stdout.splitlines()
           if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]
    assert r.returncode == 0 and dec and pre, \
        (name, kv, r.returncode, r.stdout[-800:], r.stderr[-400:])
    return {"decode": float(dec.group(1)),
            "prefill": float(pre.group(1)), "gen_sha": sha,
            "n_gen": len(ids), "wall_s": round(time.time() - t0, 2),
            "pin_ok": sha == PINS[kv]}

def load_done():
    done = {}
    if os.path.exists(OUT):
        for ln in open(OUT):
            if ln.strip():
                d = json.loads(ln)
                done[(d["kv"], d["round"], d["slot"])] = d
    return done

def main():
    done = load_done()
    print(f"s473 start loadavg={os.getloadavg()} core={CORE} "
          f"resumed={len(done)}", flush=True)
    seq = []
    for block in range(5):
        seq += [("f16", block * 2), ("f16", block * 2 + 1),
                ("f32", block)]
    for kv, rd in seq:
        order = (["base", "cand", "cand", "base"] if rd % 2 == 0
                 else ["cand", "base", "base", "cand"])
        for slot, name in enumerate(order):
            if (kv, rd, slot) in done:
                continue
            rec = {"kv": kv, "round": rd, "slot": slot,
                   "arm": name, "loadavg1": round(os.getloadavg()[0], 2)}
            rec.update(run(name, kv))
            with open(OUT, "a") as f:
                f.write(json.dumps(rec) + "\n")
            done[(kv, rd, slot)] = rec
            print(f"{kv} r{rd} s{slot} {name} dec={rec['decode']} "
                  f"pre={rec['prefill']} sha={rec['gen_sha']} "
                  f"pin_ok={rec['pin_ok']} wall={rec['wall_s']}s "
                  f"load1={rec['loadavg1']}", flush=True)
            if not rec["pin_ok"]:
                print("PIN MISMATCH - exactness failed", flush=True)
    summarize(done)

def summarize(done):
    print("\n== summary [VM t1] ==")
    med = {}
    for kv, rounds in (("f16", 10), ("f32", 5)):
        ratios, pratios = [], []
        for rd in range(rounds):
            vals = {"base": [], "cand": []}
            pvals = {"base": [], "cand": []}
            for slot in range(4):
                d = done[(kv, rd, slot)]
                vals[d["arm"]].append(d["decode"])
                pvals[d["arm"]].append(d["prefill"])
            ratios.append(statistics.mean(vals["cand"]) /
                          statistics.mean(vals["base"]))
            pratios.append(statistics.mean(pvals["cand"]) /
                           statistics.mean(pvals["base"]))
        med[kv] = statistics.median(ratios)
        geo = math.exp(statistics.mean(math.log(x) for x in ratios))
        base_dec = [d["decode"] for d in done.values()
                    if d["kv"] == kv and d["arm"] == "base"]
        cand_dec = [d["decode"] for d in done.values()
                    if d["kv"] == kv and d["arm"] == "cand"]
        print(f"kv={kv} decode round ratios="
              f"{[round(x, 4) for x in ratios]}")
        print(f"kv={kv} median={med[kv]:.4f} geomean={geo:.4f} "
              f"rounds>=1.005: {sum(x >= 1.005 for x in ratios)}/"
              f"{rounds} rounds<1.005: "
              f"{sum(x < 1.005 for x in ratios)}/{rounds} "
              f"rounds>=1.0: {sum(x >= 1.0 for x in ratios)}/{rounds}")
        print(f"kv={kv} absolutes median base="
              f"{statistics.median(base_dec):.2f} cand="
              f"{statistics.median(cand_dec):.2f} tok/s; "
              f"prefill median ratio="
              f"{statistics.median(pratios):.4f} "
              f"{[round(x, 4) for x in pratios]}")
    did = med["f16"] / med["f32"]
    pins = sum(d["pin_ok"] for d in done.values())
    print(f"DiD median_f16/median_f32 = {did:.4f}")
    print(f"pins ok {pins}/{len(done)}")
    n_ge = None
    print(f"loadavg end={os.getloadavg()}")

if __name__ == "__main__":
    main()
