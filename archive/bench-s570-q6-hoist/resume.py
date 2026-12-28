#!/usr/bin/env python3
"""s570 resume after OOM kill in r2_A2: run missing tags only, retry x3,
then summary over all runs (session1 from run.log + resumed)."""
import hashlib, json, os, re, statistics, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__)); WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(os.path.dirname(HERE), "engine-v19-kvauto/ids_pp128.txt")).read().split()
CSV = ",".join(IDS[:16])
BIN = {"A": "/tmp/s570-ship/engine_s570ship", "B": "/tmp/s570-q6/engine_s570q6",
       "A2": "/tmp/s570-ship/engine_s570ship"}
ORDERS = [["A", "B", "A2"], ["B", "A2", "A"], ["A2", "A", "B"]]

def parse(t):
    m = re.search(r"prefill_tok_s=([\d.]+).*decode_tok_s=([\d.]+)", t)
    if not m: return None
    gen = [l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
    return {"pp": float(m.group(1)), "tg": float(m.group(2)),
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "paris": "Paris" in t, "ngen": len(gen)}

done = {}
for line in open(os.path.join(HERE, "run.log")):
    line = line.strip()
    if line.startswith("{"):
        r = json.loads(line); done[r["tag"]] = r
print(f"resuming: {sorted(done)}", flush=True)

def run(tag, cmd):
    for attempt in range(1, 4):
        out = os.path.join(HERE, f"run_{tag}.txt")
        l0 = open("/proc/loadavg").read().split()[:3]
        with open(out, "w") as f:
            rc = subprocess.run(["taskset", "-c", "3"] + cmd, stdout=f,
                                stderr=subprocess.STDOUT).returncode
        r = parse(open(out).read())
        if r and rc == 0:
            r.update(tag=tag, rc=rc, load_before=l0, attempt=attempt, resumed=True)
            print(json.dumps(r), flush=True); return r
        print(f"{tag} attempt {attempt} failed rc={rc}, retry in 20s", flush=True)
        time.sleep(20)
    raise SystemExit(f"{tag} failed 3 attempts")

res = []
for i in range(6):
    for name in ORDERS[i % 3]:
        tag = f"r{i+1}_{name}"
        if tag in done:
            r = done[tag]
        else:
            r = run(tag, [BIN[name], MODEL, "--ids", CSV, "--gen", "32",
                          "--prefill", "orig-drop", "--chunk", "64"])
        r.update(name=name, round=i + 1); res.append(r)
verify = [done["verify_A"], done["verify_B"]]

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
