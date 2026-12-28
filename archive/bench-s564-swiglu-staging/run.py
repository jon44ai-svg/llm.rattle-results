#!/usr/bin/env python3
"""s564 swiglu fuse quantize: ship/ftmp/fact, pp512 gen8 x11 rounds +
pp128 gen32 x5 rounds, orig-drop chunk64, [VM t1] taskset -c 3,
rotation-interleaved. Hypotheses in README (committed before build)."""
import hashlib, json, os, re, statistics, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS128 = open(os.path.join(HERE, "..", "engine-v19-kvauto", "ids_pp128.txt")).read().split()
assert len(IDS128) == 128
# argv: pp512_rounds pp128_rounds (default pre-registered 11 5 for s564;
# s466 plan was 7 5, aborted under load; 11 rounds for sub-1% resolution)
R512 = int(sys.argv[1]) if len(sys.argv) > 1 else 11
R128 = int(sys.argv[2]) if len(sys.argv) > 2 else 5
WORKLOADS = {"pp512": (",".join(IDS128 * 4), 8, R512),
             "pp128": (",".join(IDS128), 32, R128)}
ARMS = ["ship", "ftmp", "fact"]
EXE = {a: f"/tmp/s564/engine_{a}" for a in ARMS}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""): h.update(blk)
    return h.hexdigest()
def parse(t):
    m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) prefill_tok_s=([\d.]+) "
                  r"decode_steps=(\d+) decode_s=([\d.]+) decode_tok_s=([\d.]+)", t)
    q = re.search(r"quant calls=(\d+) blocks=(\d+) total_ms=([\d.]+)", t)
    gen = [l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
    rss = re.findall(r"hwm_kb=(\d+)", t)
    chunks = [(int(a), int(b)) for a, b in
              re.findall(r"chunk pos=\d+ n=(\d+) t=(\d+) phase=prefill", t)]
    return {"pp": float(m.group(3)) if m else None,
            "tg": float(m.group(6)) if m else None,
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "gen_n": len(gen), "chunks": chunks,
            "quant_calls": int(q.group(1)) if q else None,
            "quant_blocks": int(q.group(2)) if q else None,
            "quant_ms": float(q.group(3)) if q else None,
            "peak_hwm_kb": max(map(int, rss)) if rss else None}
def run(tag, exe, csv, gen):
    cmd = [exe, MODEL, "--ids", csv, "--gen", str(gen),
           "--prefill", "orig-drop", "--chunk", "64"]
    out = os.path.join(HERE, f"run_{tag}.txt")
    l0 = open("/proc/loadavg").read().split()[:3]; t0 = time.time()
    with open(out, "w") as f:
        f.write("$ taskset -c 3 " + " ".join("<ids>" if c == csv else c for c in cmd) + "\n"); f.flush()
        rc = subprocess.run(["taskset", "-c", "3"] + cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    r = parse(open(out).read())
    r.update(tag=tag, rc=rc, wall_s=round(time.time() - t0, 2), load_before=l0,
             load_after=open("/proc/loadavg").read().split()[:3],
             start_ist=time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(t0 + 7200)))
    print(json.dumps(r), flush=True); return r
meta = {"start_ist": time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200)),
        "model_sha256": sha(MODEL),
        "exe_sha256": {a: sha(EXE[a]) for a in ARMS},
        "loadavg_start": open("/proc/loadavg").read().split()[:3]}
print(json.dumps(meta), flush=True)
results = []
for wl, (csv, gen, rounds) in WORKLOADS.items():
    for i in range(rounds):
        order = ARMS[i % 3:] + ARMS[:i % 3]
        for pos, name in enumerate(order, 1):
            r = run(f"{wl}_t1_r{i+1}p{pos}_{name}", EXE[name], csv, gen)
            r.update(name=name, workload=wl, round=i + 1, pos=pos)
            results.append(r)
lines, summ = [], {"medians": {}, "ratios": {}}
for wl, (csv, gen, rounds) in WORKLOADS.items():
    if rounds == 0:
        continue
    med = {}
    for name in ARMS:
        rs = [r for r in results if r["name"] == name and r["workload"] == wl]
        med[name] = {}
        for metric in ("pp", "tg", "quant_ms", "peak_hwm_kb"):
            vals = [r[metric] for r in rs if r[metric] is not None]  # s564: OOM-killed runs; med[name][metric] = statistics.median(vals)
            summ["medians"][f"{wl}_{name}_{metric}"] = {"vals": vals, "median": med[name][metric]}
            lines.append(f"[VM t1] {wl} {name} {metric}: vals={vals} median={med[name][metric]:.4f}")
    def paired(a, b, metric):
        p = [round(next(r[metric] for r in results if r["name"] == a and r["workload"] == wl and r["round"] == i) /
                   next(r[metric] for r in results if r["name"] == b and r["workload"] == wl and r["round"] == i), 4)
             for i in range(1, rounds + 1)]
        e = {"median_ratio": round(med[a][metric] / med[b][metric], 4), "paired": p,
             "paired_median": round(statistics.median(p), 4),
             "paired_spread": round(max(p) - min(p), 4),
             "rounds_gt1": sum(1 for x in p if x > 1.0)}
        summ["ratios"][f"{wl}_{a}/{b}_{metric}"] = e
        lines.append(f"[VM t1] {wl} ratio {a}/{b} {metric}: median={e['median_ratio']:.4f} "
                     f"paired={p} paired_median={e['paired_median']:.4f} "
                     f"spread={e['paired_spread']:.4f} gt1={e['rounds_gt1']}/{rounds}")
    for name in ("ftmp", "fact"):
        paired(name, "ship", "pp"); paired(name, "ship", "tg")
    paired("fact", "ftmp", "pp")
    rs = [r for r in results if r["workload"] == wl]
    lines.append(f"{wl} gen_sha all: {sorted({r['gen_sha'] for r in rs})} "
                 f"gen_n={sorted({r['gen_n'] for r in rs})} "
                 f"quant_calls={ {n: sorted({r['quant_calls'] for r in rs if r['name'] == n}) for n in ARMS} } "
                 f"quant_blocks={ {n: sorted({r['quant_blocks'] for r in rs if r['name'] == n}) for n in ARMS} }")
lines.append(f"rcs: {sorted({r['rc'] for r in results})} "
             f"load_before_1m: {[r['load_before'][0] for r in results]}")
meta["end_ist"] = time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200))
meta["loadavg_end"] = open("/proc/loadavg").read().split()[:3]
summary = "\n".join(lines); print(summary)
json.dump({"meta": meta, "runs": results, "summary": summ},
          open(os.path.join(HERE, "results.json"), "w"), indent=1)
open(os.path.join(HERE, "summary.txt"), "w").write(summary + "\n")
