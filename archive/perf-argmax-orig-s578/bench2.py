#!/usr/bin/env python3
"""s578 round2: re-run OOM-killed verifies + 20x-head probe paired.
Hypotheses H6/H7 in README addendum, pre-registered."""
import hashlib, json, os, re, statistics, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(HERE, "..", "engine-v19-kvauto",
                        "ids_pp128.txt")).read().split()
OD = ["--prefill", "orig-drop", "--chunk", "64"]

def parse(t):
    m = re.search(r"prefill_s=([\d.]+).*?decode_tok_s=([\d.]+)", t)
    gen = [l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
    return {"pp_s": float(m.group(1)) if m else None,
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "gen_n": len(gen), "paris": "Paris" in t}

def run(tag, exe, args):
    out = os.path.join(HERE, f"run_{tag}.txt")
    for attempt in (1, 2):
        t0 = time.time()
        with open(out, "w") as f:
            f.write(f"$ taskset -c 3 {exe} <model> ... attempt{attempt}\n")
            f.flush()
            rc = subprocess.run(["taskset", "-c", "3", exe, MODEL] + args,
                                stdout=f, stderr=subprocess.STDOUT).returncode
        r = parse(open(out).read())
        r.update(tag=tag, rc=rc, attempt=attempt,
                 wall_s=round(time.time() - t0, 2),
                 load_before=open("/proc/loadavg").read().split()[:3])
        print(json.dumps(r), flush=True)
        if rc == 0:
            return r
    return r

BASE, CAND = "/tmp/s578/engine_s578base", "/tmp/s578/engine_s578cand"
verify = {}
for tag, exe, args in [
    ("verify_pp128gen128_base", BASE,
     ["--ids", ",".join(IDS), "--gen", "128"] + OD),
    ("verify_paris32_base", BASE,
     ["--prompt", "What is the capital of France?", "--gen", "32",
      "--prefill", "orig-drop"]),
    ("verify_paris32_cand", CAND,
     ["--prompt", "What is the capital of France?", "--gen", "32",
      "--prefill", "orig-drop"]),
    ("verify_temp07_cand", CAND,
     ["--ids", ",".join(IDS[:16]), "--gen", "32", "--temp", "0.7",
      "--seed", "42"] + OD),
]:
    verify[tag] = run(tag, exe, args)

EXE = {"base": "/tmp/s578/engine_s578baseprobe",
       "cand": "/tmp/s578/engine_s578candprobe",
       "baseAA": "/tmp/s578/engine_s578baseprobe"}
args = ["--ids", ",".join(IDS[:16]), "--gen", "1"] + OD
names = ["base", "cand", "baseAA"]
results = []
for rnd in range(1, 6):
    order = names[rnd % 3:] + names[:rnd % 3]
    for pos, name in enumerate(order, 1):
        r = run(f"probe_pp16_r{rnd}p{pos}_{name}", EXE[name], args)
        r.update(name=name, round=rnd)
        results.append(r)

lines = [f"verify {k} rc={v['rc']} gen_sha={v['gen_sha']} "
         f"paris={v['paris']}" for k, v in verify.items()]
for who in ("cand", "baseAA"):
    ratios, deltas = [], []
    for rnd in range(1, 6):
        b = [r for r in results if r["round"] == rnd
             and r["name"] == "base"][0]
        c = [r for r in results if r["round"] == rnd
             and r["name"] == who][0]
        ratios.append(round(c["pp_s"] / b["pp_s"], 4))
        deltas.append(round((c["pp_s"] - b["pp_s"]) * 1000 / 20, 1))
    lines.append(f"[VM t1] probe pp16 {who}/base paired={ratios} "
                 f"median={statistics.median(ratios):.4f} "
                 f"per-head delta_ms contended={deltas} "
                 f"median={statistics.median(deltas)}")
lines.append("probe gen_shas=" +
             str(sorted(set(r["gen_sha"] for r in results))))
open(os.path.join(HERE, "summary2.txt"), "w").write("\n".join(lines) + "\n")
open(os.path.join(HERE, "results2.json"), "w").write(
    json.dumps({"verify": verify, "probe": results}, indent=1))
print("\n".join(lines))
