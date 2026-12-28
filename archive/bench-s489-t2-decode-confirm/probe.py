#!/usr/bin/env python3
"""s489 short probe: E t1/t2 pp128 gen32, 8 rounds AB/BA.
Hypotheses P1-P3 in README amendment, committed before run."""
import hashlib, json, os, re, statistics, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__)); WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(HERE, "..", "engine-v19-kvauto", "ids_pp128.txt")).read().split())
E = "/tmp/s489/engine_v19kvautothreaded"
PIN = {1: "3", 2: "2-3"}
def run(tag, t):
    cmd = [E, MODEL, "--ids", IDS, "--gen", "32", "--prefill", "orig-drop",
           "--chunk", "64", "--load-threads", "1", "--threads", str(t)]
    out = os.path.join(HERE, f"probe_{tag}.txt")
    l0 = open("/proc/loadavg").read().split()[:3]; t0 = time.time()
    with open(out, "w") as f:
        f.write(f"$ taskset -c {PIN[t]} " + " ".join("<ids>" if c == IDS else c for c in cmd) + "\n"); f.flush()
        rc = subprocess.run(["taskset", "-c", PIN[t]] + cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    txt = open(out).read()
    m = re.search(r"prefill_tok_s=([\d.]+).*decode_tok_s=([\d.]+)", txt)
    gen = [l.split()[2] for l in txt.splitlines() if l.startswith("gen ")]
    dec = next((l for l in txt.splitlines() if l.startswith("pool decode")), "")
    dm = re.search(r"dispatch_us_per_call=([\d.]+) wait_us_per_call=([\d.]+)", dec)
    r = {"tag": tag, "t": t, "rc": rc, "pp": float(m.group(1)), "tg": float(m.group(2)),
         "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12], "gen_n": len(gen),
         "dec_dispatch_us": float(dm.group(1)) if dm else None,
         "dec_wait_us": float(dm.group(2)) if dm else None,
         "wall_s": round(time.time() - t0, 2), "load_before": l0}
    print(json.dumps(r), flush=True); return r
results = []
for i in range(8):
    order = (1, 2) if i % 2 == 0 else (2, 1)
    for pos, t in enumerate(order, 1):
        r = run(f"r{i+1}p{pos}_E_t{t}", t); r["round"] = i + 1; results.append(r)
lines = []
for metric in ("pp", "tg"):
    paired = []
    for i in range(1, 9):
        a = next(r[metric] for r in results if r["round"] == i and r["t"] == 1)
        b = next(r[metric] for r in results if r["round"] == i and r["t"] == 2)
        paired.append(round(b / a, 4))
    lines.append(f"[VM paired contended] E_t2/E_t1 {metric}: paired={paired} "
                 f"paired_median={statistics.median(paired):.4f} rounds_gt1={sum(p>1 for p in paired)}/8")
for t in (1, 2):
    for metric in ("pp", "tg", "dec_dispatch_us", "dec_wait_us"):
        vals = [r[metric] for r in results if r["t"] == t and r[metric] is not None]
        lines.append(f"[VM E_t{t}] {metric}: vals={vals} median={statistics.median(vals):.2f}")
lines.append(f"gen_sha: {sorted({r['gen_sha'] for r in results})} gen_n={sorted({r['gen_n'] for r in results})} rc={sorted({r['rc'] for r in results})}")
lines.append(f"load_before_1m: {[r['load_before'][0] for r in results]}")
s = "\n".join(lines); print(s)
open(os.path.join(HERE, "probe-summary.txt"), "w").write(s + "\n")
json.dump(results, open(os.path.join(HERE, "probe-results.json"), "w"), indent=1)
