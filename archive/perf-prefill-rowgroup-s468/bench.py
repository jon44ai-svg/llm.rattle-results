#!/usr/bin/env python3
"""s468 paired sweep [VM t1]: exactness pp128/gen128, then rotation-
interleaved pp128/gen32 rounds, taskset -c 3, orig-drop chunk64.
Paired ratio per round vs ship same round; median+range."""
import hashlib, json, os, re, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(REPO, "engine-v17/ids_pp128.txt")).read().split())
ARMS = ["ship", "g32", "g64", "g128", "gall"]
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
PIN = "6f9867799d6f"


def run(a, gen):
    cmd = ["taskset", "-c", "3", f"/tmp/s468/engine_{a}", MODEL,
           "--ids", IDS, "--gen", str(gen),
           "--prefill", "orig-drop", "--chunk", "64"]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    wall = time.time() - t0
    assert p.returncode == 0, (a, p.returncode, p.stdout[-2000:], p.stderr[-2000:])
    m = re.search(r"prefill_tok_s=([\d.]+).*?decode_tok_s=([\d.]+)", p.stdout)
    assert m, p.stdout[-2000:]
    gen_ids = [ln.split()[2] for ln in p.stdout.splitlines() if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(gen_ids).encode()).hexdigest()[:12]
    return dict(arm=a, prefill=float(m.group(1)), decode=float(m.group(2)),
                sha=sha, n_gen=len(gen_ids), wall_s=round(wall, 2),
                load1=round(os.getloadavg()[0], 2))


print(f"loadavg={os.getloadavg()} rounds={ROUNDS} [VM t1] taskset -c 3", flush=True)
exact = {}
for a in ARMS:
    e = run(a, 128)
    exact[a] = e
    print(f"exact {a} gen_sha={e['sha']} pin={PIN} match={e['sha']==PIN} "
          f"prefill={e['prefill']} decode={e['decode']} wall={e['wall_s']} "
          f"load={e['load1']}", flush=True)

rows = []
for rnd in range(1, ROUNDS + 1):
    k = rnd % len(ARMS)
    order = ARMS[k:] + ARMS[:k]
    for a in order:
        res = run(a, 32)
        res["round"] = rnd
        rows.append(res)
        print(f"r{rnd} {a} prefill={res['prefill']} decode={res['decode']} "
              f"sha32={res['sha']} wall={res['wall_s']} load={res['load1']}",
              flush=True)

summary = {"exact": exact, "rows": rows, "loadavg_end": os.getloadavg()}
for metric in ("prefill", "decode"):
    for a in ARMS:
        vals = [x[metric] for x in rows if x["arm"] == a]
        summary[f"{metric}_{a}"] = dict(median=statistics.median(vals),
                                        min=min(vals), max=max(vals), vals=vals)
    for a in ARMS[1:]:
        paired = []
        for rnd in range(1, ROUNDS + 1):
            base = [x[metric] for x in rows if x["round"] == rnd and x["arm"] == "ship"][0]
            cand = [x[metric] for x in rows if x["round"] == rnd and x["arm"] == a][0]
            paired.append(round(cand / base, 4))
        summary[f"{metric}_paired_{a}_vs_ship"] = dict(
            median=round(statistics.median(paired), 4),
            min=min(paired), max=max(paired), vals=paired)

print(json.dumps(summary, indent=1))
with open(os.path.join(HERE, "results.json"), "w") as f:
    json.dump(summary, f, indent=1)
ok = all(exact[a]["sha"] == PIN for a in ARMS)
sha32 = {x["sha"] for x in rows}
print(f"EXACT_ALL={ok} sha32_set={sha32}")
sys.exit(0 if ok and len(sha32) == 1 else 1)
