#!/usr/bin/env python3
"""s572 bundle paired bench [VM t1] taskset -c 2.

Blocks [f16,f16,f32] x6: 12 f16 rounds (shipped/decode2/bundle
once each, 6 permutations x2) + 6 f32 rounds (bundle vs decode2
ABBA/BAAB). pp128 gen128 chunk128. Append-only results.jsonl;
rerun resumes. Memguard >=900 MiB MemAvailable, wait <=300 s.
"""
import hashlib, itertools, json, math, os, re, statistics
import subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(ROOT, "engine-v17",
                                 "ids_pp128.txt")).read().split())
BINS = {n: f"/tmp/s572/engine_s572{n}"
        for n in ("shipped", "decode2", "bundle")}
PINS = {"f16": "4a9dee8c4031", "f32": "6f9867799d6f"}
CORE = os.environ.get("S572_CORE", "2")
OUT = os.path.join(HERE, "results.jsonl")

def mem_avail_mib():
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1]) // 1024
    return 0

def run(name, kv):
    waited = 0
    while mem_avail_mib() < 900 and waited < 300:
        time.sleep(10); waited += 10
    if mem_avail_mib() < 900:
        return {"blocked": True, "mem_mib": mem_avail_mib()}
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
            "pin_ok": sha == PINS[kv], "mem_wait_s": waited}

def load_done():
    done = {}
    if os.path.exists(OUT):
        for ln in open(OUT):
            if ln.strip():
                d = json.loads(ln)
                if not d.get("blocked"):
                    done[(d["kv"], d["round"], d["slot"])] = d
    return done

def main():
    done = load_done()
    print(f"s572 start loadavg={os.getloadavg()} core={CORE} "
          f"resumed={len(done)}", flush=True)
    perms = list(itertools.permutations(BINS))
    seq = []
    for block in range(6):
        seq += [("f16", block * 2), ("f16", block * 2 + 1),
                ("f32", block)]
    for kv, rd in seq:
        if kv == "f16":
            order = list(perms[rd % 6])
        else:
            order = (["decode2", "bundle", "bundle", "decode2"]
                     if rd % 2 == 0 else
                     ["bundle", "decode2", "decode2", "bundle"])
        for slot, name in enumerate(order):
            if (kv, rd, slot) in done:
                continue
            rec = {"kv": kv, "round": rd, "slot": slot, "arm": name,
                   "loadavg1": round(os.getloadavg()[0], 2)}
            rec.update(run(name, kv))
            with open(OUT, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if rec.get("blocked"):
                print(f"{kv} r{rd} s{slot} {name} BLOCKED "
                      f"mem={rec['mem_mib']}MiB", flush=True)
                continue
            done[(kv, rd, slot)] = rec
            print(f"{kv} r{rd} s{slot} {name} dec={rec['decode']} "
                  f"pre={rec['prefill']} sha={rec['gen_sha']} "
                  f"pin_ok={rec['pin_ok']} wall={rec['wall_s']}s "
                  f"load1={rec['loadavg1']}", flush=True)
            if not rec["pin_ok"]:
                print("PIN MISMATCH - exactness failed", flush=True)
    summarize(done)

def ratios(done, kv, rounds, num, den, key="decode"):
    out = []
    for rd in range(rounds):
        vals = {}
        for (k, r, s), d in done.items():
            if k == kv and r == rd:
                vals.setdefault(d["arm"], []).append(d[key])
        if num in vals and den in vals:
            out.append(statistics.mean(vals[num]) /
                       statistics.mean(vals[den]))
    return out

def show(label, rs):
    if not rs:
        print(f"{label}: no complete rounds"); return None
    med = statistics.median(rs)
    geo = math.exp(statistics.mean(math.log(x) for x in rs))
    sd = (statistics.stdev([math.log(x) for x in rs])
          if len(rs) > 1 else 0.0)
    print(f"{label}: rounds={[round(x, 4) for x in rs]}")
    print(f"{label}: median={med:.4f} geomean={geo:.4f} "
          f"logSD={sd:.4f} >=1.005:{sum(x >= 1.005 for x in rs)}"
          f"/{len(rs)} <1.005:{sum(x < 1.005 for x in rs)}/{len(rs)} "
          f">=1.0:{sum(x >= 1.0 for x in rs)}/{len(rs)}")
    return med

def summarize(done):
    print("\n== summary [VM t1] ==")
    m_bd = show("f16 bundle/decode2 dec",
                ratios(done, "f16", 12, "bundle", "decode2"))
    m_bs = show("f16 bundle/shipped dec",
                ratios(done, "f16", 12, "bundle", "shipped"))
    m_ds = show("f16 decode2/shipped dec",
                ratios(done, "f16", 12, "decode2", "shipped"))
    m_f32 = show("f32 bundle/decode2 dec (control)",
                 ratios(done, "f32", 6, "bundle", "decode2"))
    show("f16 bundle/shipped prefill",
         ratios(done, "f16", 12, "bundle", "shipped", "prefill"))
    show("f16 bundle/decode2 prefill",
         ratios(done, "f16", 12, "bundle", "decode2", "prefill"))
    if m_bd and m_f32:
        print(f"DiD median_f16/median_f32 = {m_bd / m_f32:.4f}")
    for kv in ("f16", "f32"):
        for arm in BINS:
            v = [d["decode"] for d in done.values()
                 if d["kv"] == kv and d["arm"] == arm]
            if v:
                print(f"abs {kv} {arm} decode median="
                      f"{statistics.median(v):.2f} tok/s n={len(v)}")
    pins = sum(d["pin_ok"] for d in done.values())
    print(f"pins ok {pins}/{len(done)}")
    print(f"loadavg end={os.getloadavg()}")

if __name__ == "__main__":
    main()
