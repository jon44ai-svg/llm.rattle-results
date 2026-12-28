#!/usr/bin/env python3
"""s497 residual+norm fusion: ship/fscal/fsimd. Identity pp128 gen32
1/arm, perf ids8 gen128 R rounds rotation-interleaved, orig-drop
chunk64, [VM t1] taskset -c 3. Hypotheses in README (pre-committed).
argv: rounds (default 5)."""
import hashlib, json, os, re, statistics, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS128 = open(os.path.join(HERE, "..", "engine-v19-kvauto", "ids_pp128.txt")).read().split()
assert len(IDS128) == 128
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
ARMS = ["ship", "fscal", "fsimd"]
EXE = {a: f"/tmp/s497/engine_{a}" for a in ARMS}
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
    return {"pp": float(m.group(3)) if m else None,
            "tg": float(m.group(6)) if m else None,
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "gen_n": len(gen),
            "quant_calls": int(q.group(1)) if q else None,
            "quant_blocks": int(q.group(2)) if q else None}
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
             load_after=open("/proc/loadavg").read().split()[:3])
    print(json.dumps(r), flush=True); return r
meta = {"model_sha256": sha(MODEL), "exe_sha256": {a: sha(EXE[a]) for a in ARMS},
        "loadavg_start": open("/proc/loadavg").read().split()[:3], "rounds": ROUNDS}
print(json.dumps(meta), flush=True)
results = []
for name in ARMS:  # identity pp128 gen32
    r = run(f"pp128_t1_{name}", EXE[name], ",".join(IDS128), 32)
    r.update(name=name, workload="pp128gen32", round=0); results.append(r)
csv8 = ",".join(IDS128[:8])
for i in range(ROUNDS):
    order = ARMS[i % 3:] + ARMS[:i % 3]
    for pos, name in enumerate(order, 1):
        r = run(f"ids8gen128_t1_r{i+1}p{pos}_{name}", EXE[name], csv8, 128)
        r.update(name=name, workload="ids8gen128", round=i + 1, pos=pos)
        results.append(r)
lines, summ = [], {"medians": {}, "ratios": {}}
for wl in ("pp128gen32", "ids8gen128"):
    rs = [r for r in results if r["workload"] == wl]
    lines.append(f"{wl} gen_sha all: {sorted({r['gen_sha'] for r in rs})} "
                 f"gen_n={sorted({r['gen_n'] for r in rs})} "
                 f"quant_calls={ {n: sorted({r['quant_calls'] for r in rs if r['name'] == n}) for n in ARMS} } "
                 f"quant_blocks={ {n: sorted({r['quant_blocks'] for r in rs if r['name'] == n}) for n in ARMS} }")
    for name in ARMS:
        for metric in ("pp", "tg"):
            vals = [r[metric] for r in rs if r["name"] == name]
            med = statistics.median(vals)
            summ["medians"][f"{wl}_{name}_{metric}"] = {"vals": vals, "median": med}
            lines.append(f"[VM t1] {wl} {name} {metric}: vals={vals} median={med:.4f}")
    if wl == "ids8gen128":
        for name in ("fscal", "fsimd"):
            for metric in ("tg", "pp"):
                p = [round(next(r[metric] for r in rs if r["name"] == name and r["round"] == i) /
                           next(r[metric] for r in rs if r["name"] == "ship" and r["round"] == i), 4)
                     for i in range(1, ROUNDS + 1)]
                e = {"paired": p, "paired_median": round(statistics.median(p), 4),
                     "paired_spread": round(max(p) - min(p), 4),
                     "rounds_gt1": sum(1 for x in p if x > 1.0)}
                summ["ratios"][f"{name}/ship_{metric}"] = e
                lines.append(f"[VM t1] {wl} ratio {name}/ship {metric}: paired={p} "
                             f"paired_median={e['paired_median']:.4f} spread={e['paired_spread']:.4f} "
                             f"gt1={e['rounds_gt1']}/{ROUNDS}")
        p = [round(next(r["tg"] for r in rs if r["name"] == "fsimd" and r["round"] == i) /
                   next(r["tg"] for r in rs if r["name"] == "fscal" and r["round"] == i), 4)
             for i in range(1, ROUNDS + 1)]
        lines.append(f"[VM t1] {wl} ratio fsimd/fscal tg: paired={p} "
                     f"paired_median={statistics.median(p):.4f}")
lines.append(f"rcs: {sorted({r['rc'] for r in results})} "
             f"load_before_1m: {[r['load_before'][0] for r in results]}")
meta["loadavg_end"] = open("/proc/loadavg").read().split()[:3]
summary = "\n".join(lines); print(summary)
json.dump({"meta": meta, "runs": results, "summary": summ},
          open(os.path.join(HERE, "results.json"), "w"), indent=1)
open(os.path.join(HERE, "summary.txt"), "w").write(summary + "\n")
