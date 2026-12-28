#!/usr/bin/env python3
# s565 paired bench: candidate q8transpose vs shipped, [VM t1]
import hashlib, json, os, re, statistics, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__)); WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(HERE, "../engine-v19-kvauto/ids_pp128.txt")).read().split()
CSV = ",".join(IDS); CSV97 = ",".join(IDS[:97])
BIN = {"shipped": "/tmp/s565/engine_shipped", "cand": "/tmp/s565/engine_q8transpose"}
def cmd(name, ids, gen):
    return [BIN[name], MODEL, "--ids", ids, "--gen", str(gen),
            "--prefill", "orig-drop", "--chunk", "64"]
def parse(t):
    m = re.search(r"prefill_tok_s=([\d.]+).*decode_tok_s=([\d.]+)", t)
    gen = [l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
    q = re.search(r"ns_per_block=([\d.]+)", t)
    return {"pp": float(m.group(1)), "tg": float(m.group(2)),
            "quant_ns_blk": float(q.group(1)) if q else None,
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "paris": "Paris" in t}
def run(tag, c):
    # load gate: overnight waves share 4 cores; a 0.7% effect needs
    # load1 < 5. Wait up to 15 min per run, then run anyway (labelled).
    waited = 0
    while float(open("/proc/loadavg").read().split()[0]) >= 5.0 and waited < 900:
        time.sleep(15); waited += 15
    out = os.path.join(HERE, f"run_{tag}.txt")
    l0 = open("/proc/loadavg").read().split()[:3]
    with open(out, "w") as f:
        rc = subprocess.run(["taskset", "-c", "1"] + c, stdout=f,
                            stderr=subprocess.STDOUT).returncode
    try:
        r = parse(open(out).read())
    except Exception:
        print(f"retry {tag} rc={rc}", flush=True); time.sleep(20); return run(tag, c)
    r.update(tag=tag, rc=rc, load_before=l0)
    print(json.dumps(r), flush=True); return r
verify = []
for name in BIN:
    verify.append(run(f"verify_{name}",
        [BIN[name], MODEL, "--prompt", "What is the capital of France?",
         "--gen", "32", "--prefill", "orig-drop"]))
    v = run(f"pad97_{name}", cmd(name, CSV97, 8)); v["name"] = name; verify.append(v)
res = []
for i in range(9):
    order = ["shipped", "cand"] if i % 2 == 0 else ["cand", "shipped"]
    for name in order:
        r = run(f"r{i+1}_{name}", cmd(name, CSV, 32))
        r.update(name=name, round=i + 1); res.append(r)
lines = []
for name in BIN:
    for metric in ("pp", "tg"):
        vals = [r[metric] for r in res if r["name"] == name]
        lines.append(f"[VM t1] {name} {metric} vals={vals} median={statistics.median(vals):.2f}")
for metric in ("pp", "tg", "quant_ns_blk"):
    paired = [round(next(r[metric] for r in res if r["name"] == "cand" and r["round"] == i) /
                    next(r[metric] for r in res if r["name"] == "shipped" and r["round"] == i), 4)
              for i in range(1, 10)]
    lines.append(f"[VM t1] ratio cand/shipped {metric} paired={paired} paired_median={statistics.median(paired):.4f}")
lines.append(f"gen_sha={sorted({r['gen_sha'] for r in res})} "
             f"verify_sha={[v['gen_sha'] for v in verify]} paris={[v['paris'] for v in verify]} "
             f"load={[r['load_before'][0] for r in res]}")
s = "\n".join(lines); print(s)
open(os.path.join(HERE, "summary.txt"), "w").write(s + "\n")
json.dump({"verify": verify, "runs": res}, open(os.path.join(HERE, "results.json"), "w"), indent=1)
