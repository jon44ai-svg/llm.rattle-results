#!/usr/bin/env python3
import hashlib, json, os, re, statistics, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(os.path.dirname(HERE), "engine-v19-kvauto/ids_pp128.txt")).read().split()
CSV = ",".join(IDS[:16])  # pp16, addendum 2
BIN = {"A": "/tmp/s570-ship/engine_s570ship", "B": "/tmp/s570-q6/engine_s570q6",
       "A2": "/tmp/s570-ship/engine_s570ship"}
CMDS = {n: [b, MODEL, "--ids", CSV, "--gen", "32", "--prefill", "orig-drop", "--chunk", "64"]
        for n, b in BIN.items()}

def parse(t):
    m = re.search(r"prefill_tok_s=([\d.]+).*decode_tok_s=([\d.]+)", t)
    gen = [l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
    return {"pp": float(m.group(1)), "tg": float(m.group(2)),
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "paris": "Paris" in t, "ngen": len(gen)}

def run(tag, cmd):
    out = os.path.join(HERE, f"run_{tag}.txt")
    l0 = open("/proc/loadavg").read().split()[:3]
    with open(out, "w") as f:
        rc = subprocess.run(["taskset", "-c", "3"] + cmd, stdout=f,
                            stderr=subprocess.STDOUT).returncode
    r = parse(open(out).read()); r.update(tag=tag, rc=rc, load_before=l0)
    print(json.dumps(r), flush=True); return r

verify = [run(f"verify_{n}", [BIN[n], MODEL, "--prompt",
          "What is the capital of France?", "--gen", "32", "--prefill", "orig-drop"])
          for n in ("A", "B")]
res = []
orders = [["A", "B", "A2"], ["B", "A2", "A"], ["A2", "A", "B"]]
for i in range(6):
    for name in orders[i % 3]:
        r = run(f"r{i+1}_{name}", CMDS[name]); r.update(name=name, round=i + 1); res.append(r)

def paired(num, den, metric):
    return [round(next(r[metric] for r in res if r["name"] == num and r["round"] == i) /
                  next(r[metric] for r in res if r["name"] == den and r["round"] == i), 4)
            for i in range(1, 7)]

lines = []
for name in BIN:
    for metric in ("pp", "tg"):
        vals = [r[metric] for r in res if r["name"] == name]
        lines.append(f"[VM t1] {name} {metric} vals={vals} median={statistics.median(vals):.2f}")
for num, den in (("B", "A"), ("A2", "A"), ("B", "A2")):
    for metric in ("tg", "pp"):
        p = paired(num, den, metric)
        lines.append(f"[VM t1] ratio {num}/{den} {metric} paired={p} "
                     f"paired_median={statistics.median(p):.4f} "
                     f"wins={sum(1 for x in p if x > 1)}/6")
lines.append(f"gen_sha={sorted({r['gen_sha'] for r in res})} rc={sorted({r['rc'] for r in res})} "
             f"paris_verify={[v['paris'] for v in verify]} "
             f"load1m={[r['load_before'][0] for r in res]}")
s = "\n".join(lines); print(s)
open(os.path.join(HERE, "summary.txt"), "w").write(s + "\n")
json.dump({"verify": verify, "runs": res}, open(os.path.join(HERE, "results.json"), "w"), indent=1)
