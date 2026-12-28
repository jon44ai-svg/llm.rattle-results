#!/usr/bin/env python3
"""s496 decode swiglu fuse quantize: ship/dfact/dftmp, pp128
gen128 x5 rounds, orig-drop chunk64, [VM t1] taskset -c 3,
rotation-interleaved. Hypotheses in README (before build).
Abort rule H5: after round 2, paired decode spread >0.05 and
load1m>3 -> stop, inconclusive speed."""
import hashlib, json, os, re, statistics, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS128 = open(os.path.join(HERE, "..", "engine-v19-kvauto", "ids_pp128.txt")).read().split()
assert len(IDS128) == 128
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
ARMS = ["ship", "dfact", "dftmp"]
EXE = {a: f"/tmp/s496/engine_{a}" for a in ARMS}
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
            "quant_blocks": int(q.group(2)) if q else None,
            "quant_ms": float(q.group(3)) if q else None}
def run(tag, exe):
    csv = ",".join(IDS128)
    cmd = [exe, MODEL, "--ids", csv, "--gen", "128",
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
        "loadavg_start": open("/proc/loadavg").read().split()[:3]}
print(json.dumps(meta), flush=True)
results, aborted = [], False
for i in range(ROUNDS):
    order = ARMS[i % 3:] + ARMS[:i % 3]
    for pos, name in enumerate(order, 1):
        r = run(f"pp128gen128_t1_r{i+1}p{pos}_{name}", EXE[name])
        r.update(name=name, round=i + 1, pos=pos); results.append(r)
    if i == 1 and ROUNDS > 2:  # H5 abort check after round 2
        spreads = []
        for a in ("dfact", "dftmp"):
            p = [next(r["tg"] for r in results if r["name"] == a and r["round"] == k) /
                 next(r["tg"] for r in results if r["name"] == "ship" and r["round"] == k)
                 for k in (1, 2)]
            spreads.append(max(p) - min(p))
        load1 = float(open("/proc/loadavg").read().split()[0])
        print(f"H5 check spreads={spreads} load1m={load1}", flush=True)
        if max(spreads) > 0.05 and load1 > 3:
            aborted = True; print("H5 ABORT: inconclusive speed", flush=True); break
done_rounds = sorted({r["round"] for r in results})
lines, summ = [], {"aborted_h5": aborted, "rounds_done": done_rounds}
for name in ARMS:
    rs = [r for r in results if r["name"] == name]
    for metric in ("pp", "tg"):
        vals = [r[metric] for r in rs]
        lines.append(f"[VM t1] {name} {metric}: vals={vals} median={statistics.median(vals):.4f}")
for a in ("dfact", "dftmp"):
    for metric in ("tg", "pp"):
        p = [round(next(r[metric] for r in results if r["name"] == a and r["round"] == k) /
                   next(r[metric] for r in results if r["name"] == "ship" and r["round"] == k), 4)
             for k in done_rounds]
        e = {"paired": p, "paired_median": round(statistics.median(p), 4),
             "spread": round(max(p) - min(p), 4), "gt1": sum(1 for x in p if x > 1.0)}
        summ[f"{a}/ship_{metric}"] = e
        lines.append(f"[VM t1] ratio {a}/ship {metric}: paired={p} median={e['paired_median']:.4f} "
                     f"spread={e['spread']:.4f} gt1={e['gt1']}/{len(p)}")
lines.append(f"gen_sha all: {sorted({r['gen_sha'] for r in results})} gen_n={sorted({r['gen_n'] for r in results})} "
             f"quant_calls={{ {', '.join(repr(n)+': '+str(sorted({r['quant_calls'] for r in results if r['name']==n})) for n in ARMS)} }} "
             f"quant_blocks={{ {', '.join(repr(n)+': '+str(sorted({r['quant_blocks'] for r in results if r['name']==n})) for n in ARMS)} }}")
lines.append(f"rcs: {sorted({r['rc'] for r in results})} aborted_h5={aborted} "
             f"load_before_1m: {[r['load_before'][0] for r in results]}")
summary = "\n".join(lines); print(summary)
json.dump({"meta": meta, "runs": results, "summary": summ},
          open(os.path.join(HERE, "results.json"), "w"), indent=1)
open(os.path.join(HERE, "summary.txt"), "w").write(summary + "\n")
