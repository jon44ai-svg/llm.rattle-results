#!/usr/bin/env python3
"""s460 run3 [VM t1]: child CPU-time paired, pp256 gen2,
9 rounds rotated. Steal-invariant ranking under contention."""
import hashlib, json, os, re, resource, statistics, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(HERE, "..", "engine-v19-kvauto", "ids_pp128.txt")).read().split()
CSV = ",".join(IDS * 2); RS = [1, 2, 4, 8, 16]
def cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime
def run(tag, R):
    out = os.path.join(HERE, f"run3_{tag}.txt")
    l0 = open("/proc/loadavg").read().split()[:3]
    cmd = [f"/tmp/s460/engine_n{R}", MODEL, "--ids", CSV, "--gen", "2",
           "--prefill", "orig-drop", "--chunk", "64"]
    c0, t0 = cpu(), time.time()
    with open(out, "w") as f:
        rc = subprocess.run(["taskset", "-c", "3"] + cmd,
                            stdout=f, stderr=subprocess.STDOUT).returncode
    dcpu, dwall = cpu() - c0, time.time() - t0
    t = open(out).read()
    m = re.search(r"prefill_tok_s=([\d.]+)", t)
    gen = [l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
    r = {"pp_wall": float(m.group(1)), "cpu_s": round(dcpu, 3),
         "wall_s": round(dwall, 3), "gen": gen, "tag": tag, "rc": rc,
         "load_before": l0}
    print(json.dumps(r), flush=True); return r
res = []
for i in range(9):
    order = RS[i % 5:] + RS[:i % 5]
    if i >= 5:
        order = list(reversed(order))
    for pos, R in enumerate(order):
        r = run(f"r{i+1}_n{R}", R); r.update(R=R, round=i + 1, pos=pos); res.append(r)
lines = []
for R in RS:
    vals = [r["cpu_s"] for r in res if r["R"] == R]
    lines.append(f"[VM t1] run3 n{R} cpu_s vals={vals} median={statistics.median(vals):.3f}")
for R in RS:
    paired = [round(next(r["cpu_s"] for r in res if r["R"] == R and r["round"] == i) /
                    next(r["cpu_s"] for r in res if r["R"] == 8 and r["round"] == i), 4)
              for i in range(1, 10)]
    lines.append(f"[VM t1] run3 cpu ratio n{R}/n8 paired={paired} paired_median={statistics.median(paired):.4f} "
                 f"mean={statistics.mean(paired):.4f} min={min(paired)} max={max(paired)}")
lines.append(f"gen_sets={sorted({tuple(r['gen']) for r in res})} load1={[r['load_before'][0] for r in res]}")
s = "\n".join(lines); print(s)
open(os.path.join(HERE, "summary3.txt"), "w").write(s + "\n")
json.dump({"runs": res}, open(os.path.join(HERE, "results3.json"), "w"), indent=1)
