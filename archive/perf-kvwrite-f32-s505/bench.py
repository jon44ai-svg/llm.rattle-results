#!/usr/bin/env python3
"""s505 engine control [VM t1] taskset -c 1: pp128 gen128
chunk128, f32 3 ABBA/BAAB rounds (12 runs) + f16 1 run per
binary. Every gen_sha checked vs shipped pin. d==128 path
untouched by candidate: ratio is layout/noise control (H5),
exactness is the gate (H2). Append-only results.jsonl."""
import hashlib, json, os, re, statistics, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(
    ROOT, "engine-v17", "ids_pp128.txt")).read().split())
BINS = {"base": "/tmp/s505/engine_s505base",
        "cand": "/tmp/s505/engine_s505cand"}
PINS = {"f32": "6f9867799d6f", "f16": "4a9dee8c4031"}
CORE = os.environ.get("S505_CORE", "1")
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
    return {"bin": name, "kv": kv, "decode": float(dec.group(1)),
            "prefill": float(pre.group(1)), "gen_sha": sha,
            "n_gen": len(ids), "wall_s": round(time.time() - t0, 2),
            "pin_ok": sha == PINS[kv],
            "load1": round(os.getloadavg()[0], 2)}

def main():
    print(f"s505 start loadavg={os.getloadavg()} core={CORE}",
          flush=True)
    rows = []
    seq = []
    for rd in range(3):
        order = (["base", "cand", "cand", "base"] if rd % 2 == 0
                 else ["cand", "base", "base", "cand"])
        seq += [(n, "f32", rd) for n in order]
    seq += [("base", "f16", 0), ("cand", "f16", 0)]
    with open(OUT, "a") as f:
        for name, kv, rd in seq:
            d = run(name, kv); d["round"] = rd
            f.write(json.dumps(d) + "\n"); f.flush()
            rows.append(d)
            print(d, flush=True)
    print(f"pins {sum(r['pin_ok'] for r in rows)}/{len(rows)}")
    for rd in range(3):
        b = [r["decode"] for r in rows
             if r["kv"] == "f32" and r["round"] == rd
             and r["bin"] == "base"]
        c = [r["decode"] for r in rows
             if r["kv"] == "f32" and r["round"] == rd
             and r["bin"] == "cand"]
        print(f"round {rd} decode base={b} cand={c} "
              f"ratio={statistics.mean(c)/statistics.mean(b):.4f}")

if __name__ == "__main__":
    main()
