#!/usr/bin/env python3
"""s460 retry run2 [VM t1]: R=1/2/4/8/16, pp128 gen32 orig-drop
chunk64, taskset -c 2, 10 rounds rotated+reversed, paired vs R=8.
Hypotheses: README 'Retry hypotheses' (written before run)."""
import hashlib, json, os, re, statistics, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(HERE, "..", "engine-v19-kvauto", "ids_pp128.txt")).read().split()
assert len(IDS) == 128
CSV = ",".join(IDS)
RS = [1, 2, 4, 8, 16]
def parse(t):
    m = re.search(r"prefill_tok_s=([\d.]+).*decode_tok_s=([\d.]+)", t)
    gen = [l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
    return {"pp": float(m.group(1)), "tg": float(m.group(2)),
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "ngen": len(gen)}
res = []
for i in range(10):
    order = RS[i % 5:] + RS[:i % 5]
    if i % 2 == 1:
        order = order[::-1]
    for R in order:
        tag = f"run2_r{i+1}_n{R}"
        out = os.path.join(HERE, f"{tag}.txt")
        l0 = open("/proc/loadavg").read().split()[:3]
        t0 = time.time()
        with open(out, "w") as f:
            rc = subprocess.run(["taskset", "-c", "2", f"/tmp/s460/engine_n{R}",
                                 MODEL, "--ids", CSV, "--gen", "32",
                                 "--prefill", "orig-drop", "--chunk", "64"],
                                stdout=f, stderr=subprocess.STDOUT).returncode
        r = parse(open(out).read())
        r.update(tag=tag, R=R, round=i + 1, rc=rc, load_before=l0,
                 wall_s=round(time.time() - t0, 1))
        res.append(r); print(json.dumps(r), flush=True)
lines = []
for R in RS:
    for metric in ("pp", "tg"):
        vals = [r[metric] for r in res if r["R"] == R]
        lines.append(f"[VM t1] run2 n{R} {metric} vals={vals} median={statistics.median(vals):.2f}")
for R in RS:
    for metric in ("pp", "tg"):
        paired = [round(next(r[metric] for r in res if r["R"] == R and r["round"] == i) /
                        next(r[metric] for r in res if r["R"] == 8 and r["round"] == i), 4)
                  for i in range(1, 11)]
        lines.append(f"[VM t1] run2 ratio n{R}/n8 {metric} paired={paired} "
                     f"paired_median={statistics.median(paired):.4f}")
lines.append(f"gen_sha={sorted({r['gen_sha'] for r in res})} ngen={sorted({r['ngen'] for r in res})} "
             f"rc={sorted({r['rc'] for r in res})} load1={[r['load_before'][0] for r in res]}")
s = "\n".join(lines); print(s)
open(os.path.join(HERE, "summary2.txt"), "w").write(s + "\n")
json.dump({"runs": res}, open(os.path.join(HERE, "results2.json"), "w"), indent=1)
