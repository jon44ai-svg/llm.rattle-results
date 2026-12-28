#!/usr/bin/env python3
"""s531 A/A addendum: auto0 vs t4. Hypotheses in README.md (committed first)."""
import hashlib, json, os, re, statistics, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(HERE, "..", "engine-v19-kvauto", "ids_pp128.txt")).read().split()
CSV = ",".join(IDS)
EXE = os.environ.get("EXE", "/tmp/s531/engine_v19kvauto")
ARMS = {"auto": "0", "t4": "4"}
PAIRS = 8

def run(tag, arm):
    cmd = [EXE, MODEL, "--ids", CSV, "--gen", "16", "--prefill", "repack",
           "--chunk", "128", "--load-threads", ARMS[arm]]
    out = os.path.join(HERE, f"aa_{tag}.txt")
    l0 = open("/proc/loadavg").read().split()[:3]; t0 = time.time()
    with open(out, "w") as f:
        f.write("$ " + " ".join("<ids>" if c == CSV else c for c in cmd) + "\n"); f.flush()
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    txt = open(out).read()
    w = re.search(r"load_threads=(\d+).*?fallback=(\d+).*?repack_s=([\d.]+) load_s=([\d.]+)", txt)
    gen = [l.split()[2] for l in txt.splitlines() if l.startswith("gen ")]
    r = {"tag": tag, "arm": arm, "rc": rc, "wall_s": round(time.time() - t0, 3),
         "load_threads": int(w.group(1)) if w else None,
         "fallback": int(w.group(2)) if w else None,
         "repack_s": float(w.group(3)) if w else None,
         "load_s": float(w.group(4)) if w else None,
         "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12] if gen else None,
         "load_before": l0}
    print(json.dumps(r), flush=True)
    return r

results = []
for i in range(PAIRS):
    order = ["auto", "t4"] if i % 2 == 0 else ["t4", "auto"]  # ABBA/BAAB
    for pos, arm in enumerate(order, 1):
        r = run(f"p{i+1}o{pos}_{arm}", arm); r.update(pair=i + 1, pos=pos)
        results.append(r)
ratios = []
for i in range(1, PAIRS + 1):
    a = [r["load_s"] for r in results if r["pair"] == i and r["arm"] == "auto"][0]
    b = [r["load_s"] for r in results if r["pair"] == i and r["arm"] == "t4"][0]
    ratios.append(round(a / b, 4))
summary = {"paired_auto_t4_load_s": {"pairs": ratios,
                                     "median": round(statistics.median(ratios), 4),
                                     "auto_slower_pairs": sum(1 for x in ratios if x > 1.0)},
           "median_load_s": {a: statistics.median([r["load_s"] for r in results if r["arm"] == a])
                             for a in ARMS},
           "gen_shas": sorted({r["gen_sha"] for r in results}),
           "loadavg1m_before": [float(r["load_before"][0]) for r in results]}
with open(os.path.join(HERE, "results_aa.json"), "w") as f:
    json.dump({"summary": summary, "results": results}, f, indent=1)
print(json.dumps(summary, indent=1))
