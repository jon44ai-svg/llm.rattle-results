#!/usr/bin/env python3
"""s460 paired sweep [VM t1]: R=1/2/4/8/16, pp128 gen128
orig-drop chunk64, taskset -c 3, 5 rounds rotated order,
paired vs R=8 same round. Paris verify first."""
import hashlib, json, os, re, statistics, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(HERE, "..", "engine-v19-kvauto", "ids_pp128.txt")).read().split()
assert len(IDS) == 128
CSV = ",".join(IDS)
RS = [1, 2, 4, 8, 16]
def cmd(R, verify=False):
    base = [f"/tmp/s460/engine_n{R}", MODEL]
    if verify:
        return base + ["--prompt", "What is the capital of France?",
                       "--gen", "32", "--prefill", "orig-drop"]
    return base + ["--ids", CSV, "--gen", "128",
                   "--prefill", "orig-drop", "--chunk", "64"]
def parse(t):
    m = re.search(r"prefill_tok_s=([\d.]+).*decode_tok_s=([\d.]+)", t)
    gen = [l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
    return {"pp": float(m.group(1)), "tg": float(m.group(2)),
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "ngen": len(gen), "paris": "Paris" in t}
def run(tag, c):
    out = os.path.join(HERE, f"run_{tag}.txt")
    l0 = open("/proc/loadavg").read().split()[:3]
    with open(out, "w") as f:
        rc = subprocess.run(["taskset", "-c", "3"] + c,
                            stdout=f, stderr=subprocess.STDOUT).returncode
    r = parse(open(out).read()); r.update(tag=tag, rc=rc, load_before=l0)
    print(json.dumps(r), flush=True); return r
verify = [dict(run(f"verify_n{R}", cmd(R, True)), R=R) for R in RS]
res = []
for i in range(5):
    order = RS[i:] + RS[:i]  # rotate: each R once per position
    for R in order:
        r = run(f"r{i+1}_n{R}", cmd(R)); r.update(R=R, round=i + 1); res.append(r)
lines = []
for R in RS:
    for metric in ("pp", "tg"):
        vals = [r[metric] for r in res if r["R"] == R]
        lines.append(f"[VM t1] n{R} {metric} vals={vals} median={statistics.median(vals):.2f}")
for R in RS:
    for metric in ("pp", "tg"):
        paired = [round(next(r[metric] for r in res if r["R"] == R and r["round"] == i) /
                        next(r[metric] for r in res if r["R"] == 8 and r["round"] == i), 4)
                  for i in range(1, 6)]
        lines.append(f"[VM t1] ratio n{R}/n8 {metric} paired={paired} paired_median={statistics.median(paired):.4f}")
lines.append(f"gen_sha={sorted({r['gen_sha'] for r in res})} ngen={sorted({r['ngen'] for r in res})} "
             f"paris={[v['paris'] for v in verify]} verify_sha={[v['gen_sha'] for v in verify]} "
             f"load1={[r['load_before'][0] for r in res]}")
s = "\n".join(lines); print(s)
open(os.path.join(HERE, "summary.txt"), "w").write(s + "\n")
json.dump({"verify": verify, "runs": res}, open(os.path.join(HERE, "results.json"), "w"), indent=1)
