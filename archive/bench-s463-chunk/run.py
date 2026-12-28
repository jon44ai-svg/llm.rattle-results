#!/usr/bin/env python3
"""s463 chunk sweep: ship32/64/128 + var128/256, pp128 gen32 orig-drop,
[VM t1] taskset -c 3, 5 rounds rotation-interleaved. Hypotheses in README."""
import hashlib, json, os, re, statistics, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__)); WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(HERE, "..", "engine-v19-kvauto", "ids_pp128.txt")).read().split()
assert len(IDS) == 128
CSV = ",".join(IDS)
SHIP, VAR = "/tmp/s463/engine_ship", "/tmp/s463/engine_var"
ARMS = {"ship32": (SHIP, 32), "ship64": (SHIP, 64), "ship128": (SHIP, 128),
        "var128": (VAR, 128), "var256": (VAR, 256)}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""): h.update(blk)
    return h.hexdigest()
def parse(t):
    m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) prefill_tok_s=([\d.]+) "
                  r"decode_steps=(\d+) decode_s=([\d.]+) decode_tok_s=([\d.]+)", t)
    gen = [l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
    rss = re.findall(r"hwm_kb=(\d+)", t)
    chunks = [(int(a), int(b)) for a, b in
              re.findall(r"chunk pos=\d+ n=(\d+) t=(\d+) phase=prefill", t)]
    return {"pp": float(m.group(3)) if m else None,
            "tg": float(m.group(6)) if m else None,
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "gen_n": len(gen), "chunks": chunks,
            "peak_hwm_kb": max(map(int, rss)) if rss else None}
def run(tag, exe, chunk):
    cmd = [exe, MODEL, "--ids", CSV, "--gen", "32",
           "--prefill", "orig-drop", "--chunk", str(chunk)]
    out = os.path.join(HERE, f"run_{tag}.txt")
    l0 = open("/proc/loadavg").read().split()[:3]; t0 = time.time()
    with open(out, "w") as f:
        f.write("$ taskset -c 3 " + " ".join("<ids>" if c == CSV else c for c in cmd) + "\n"); f.flush()
        rc = subprocess.run(["taskset", "-c", "3"] + cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    r = parse(open(out).read())
    r.update(tag=tag, rc=rc, wall_s=round(time.time() - t0, 2), load_before=l0,
             load_after=open("/proc/loadavg").read().split()[:3],
             start_ist=time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(t0 + 7200)))
    print(json.dumps(r), flush=True); return r
meta = {"start_ist": time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200)),
        "model_sha256": sha(MODEL), "ship_sha256": sha(SHIP), "var_sha256": sha(VAR),
        "loadavg_start": open("/proc/loadavg").read().split()[:3]}
print(json.dumps(meta), flush=True)
names = list(ARMS); results = []
for i in range(5):
    order = names[i:] + names[:i]
    for pos, name in enumerate(order, 1):
        exe, chunk = ARMS[name]
        r = run(f"t1_r{i+1}p{pos}_{name}", exe, chunk)
        r.update(name=name, round=i + 1, pos=pos); results.append(r)
lines, summ = [], {"medians": {}, "ratios": {}}
med = {}
for name in names:
    rs = [r for r in results if r["name"] == name]; med[name] = {}
    for metric in ("pp", "tg", "peak_hwm_kb"):
        vals = [r[metric] for r in rs]; med[name][metric] = statistics.median(vals)
        summ["medians"][f"{name}_{metric}"] = {"vals": vals, "median": med[name][metric]}
        lines.append(f"[VM t1] {name} {metric}: vals={vals} median={med[name][metric]:.2f}")
def paired(a, b, metric):
    p = [round(next(r[metric] for r in results if r["name"] == a and r["round"] == i) /
               next(r[metric] for r in results if r["name"] == b and r["round"] == i), 4)
         for i in range(1, 6)]
    e = {"median_ratio": round(med[a][metric] / med[b][metric], 4), "paired": p,
         "paired_median": round(statistics.median(p), 4)}
    summ["ratios"][f"{a}/{b}_{metric}"] = e
    lines.append(f"[VM t1] ratio {a}/{b} {metric}: median={e['median_ratio']:.4f} "
                 f"paired={p} paired_median={e['paired_median']:.4f}")
for name in names:
    if name != "ship64":
        paired(name, "ship64", "pp"); paired(name, "ship64", "tg")
paired("var128", "ship128", "pp"); paired("var256", "var128", "pp")
lines.append(f"gen_sha all: {sorted({r['gen_sha'] for r in results})} gen_n={sorted({r['gen_n'] for r in results})}")
lines.append(f"chunks: { {n: next(r['chunks'] for r in results if r['name'] == n) for n in names} }")
lines.append(f"rcs: {sorted({r['rc'] for r in results})} load_before_1m: {[r['load_before'][0] for r in results]}")
meta["end_ist"] = time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200))
meta["loadavg_end"] = open("/proc/loadavg").read().split()[:3]
summary = "\n".join(lines); print(summary)
json.dump({"meta": meta, "runs": results, "summary": summ},
          open(os.path.join(HERE, "results.json"), "w"), indent=1)
open(os.path.join(HERE, "summary.txt"), "w").write(summary + "\n")
