#!/usr/bin/env python3
"""s489 t2 decode confirm [VM quota-bound]: E threaded candidate vs
G ggml b13368, t1/t2 only, pp128/gen128, 6 rounds order-rotated,
nested taskset. Hypotheses pre-registered in README.md (committed
first). Paired per-round ratios are the claim."""
import hashlib, json, os, re, statistics, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__)); WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(HERE, "..", "engine-v19-kvauto", "ids_pp128.txt")).read().split())
assert len(IDS.split(",")) == 128
E = "/tmp/s489/engine_v19kvautothreaded"
BENCH = os.path.join(WS, "llm-test-vm/llama-b13368/llama-b13368/llama-bench")
PIN = {1: "3", 2: "2-3"}
ARMS = {}
for t in (1, 2):
    ARMS[f"E_t{t}"] = (PIN[t], [E, MODEL, "--ids", IDS, "--gen", "128",
                       "--prefill", "orig-drop", "--chunk", "64",
                       "--load-threads", "1", "--threads", str(t)])
    ARMS[f"G_t{t}"] = (PIN[t], [BENCH, "-m", MODEL, "-p", "128", "-n", "128",
                       "-r", "1", "-t", str(t), "-ngl", "0"])
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""): h.update(blk)
    return h.hexdigest()
def parse_e(txt):
    m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) prefill_tok_s=([\d.]+) decode_steps=(\d+) decode_s=([\d.]+) decode_tok_s=([\d.]+)", txt)
    gen = [l.split()[2] for l in txt.splitlines() if l.startswith("gen ")]
    pool = [l for l in txt.splitlines() if l.startswith("pool ")]
    dec = next((l for l in pool if l.startswith("pool decode")), "")
    dm = re.search(r"dispatch_us_per_call=([\d.]+) wait_us_per_call=([\d.]+)", dec)
    return {"pp": float(m.group(3)) if m else None, "tg": float(m.group(6)) if m else None,
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "gen_n": len(gen), "pool": pool,
            "dec_dispatch_us": float(dm.group(1)) if dm else None,
            "dec_wait_us": float(dm.group(2)) if dm else None}
def parse_g(txt):
    pp = re.search(r"\|\s*pp128\s*\|\s*([\d.]+)\s*±", txt); tg = re.search(r"\|\s*tg128\s*\|\s*([\d.]+)\s*±", txt)
    be = re.search(r"loaded CPU backend from (\S+)", txt); bd = re.search(r"build: (\S+ \(\d+\))", txt)
    return {"pp": float(pp.group(1)) if pp else None, "tg": float(tg.group(1)) if tg else None,
            "backend": os.path.basename(be.group(1)) if be else None,
            "build": bd.group(1) if bd else None}
def run(tag, pin, cmd, parse):
    out = os.path.join(HERE, f"run_{tag}.txt")
    l0 = open("/proc/loadavg").read().split()[:3]; t0 = time.time()
    with open(out, "w") as f:
        f.write(f"$ taskset -c {pin} " + " ".join("<ids>" if c == IDS else c for c in cmd) + "\n"); f.flush()
        rc = subprocess.run(["taskset", "-c", pin] + cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    r = parse(open(out).read())
    r.update(tag=tag, rc=rc, wall_s=round(time.time() - t0, 2), load_before=l0,
             load_after=open("/proc/loadavg").read().split()[:3],
             start_ist=time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(t0 + 7200)))
    print(json.dumps({k: v for k, v in r.items() if k != "pool"}), flush=True)
    return r
meta = {"start_ist": time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200)),
        "branch": "quill/s489", "model_sha256": sha(MODEL), "E_sha256": sha(E),
        "nproc": os.cpu_count(), "loadavg_start": open("/proc/loadavg").read().split()[:3],
        "quota_caveat": "VM ~1.5-CPU shared quota, 4 vCPU visible; t2 partially fits, not unquota'd"}
print(json.dumps(meta), flush=True)
names = list(ARMS)  # E_t1 G_t1 E_t2 G_t2
results = []
for i in range(6):
    order = names[i % 4:] + names[:i % 4]
    for pos, name in enumerate(order, 1):
        pin, cmd = ARMS[name]
        r = run(f"r{i+1}p{pos}_{name}", pin, cmd, parse_g if name.startswith("G") else parse_e)
        r.update(name=name, round=i + 1, pos=pos); results.append(r)
def get(name, rnd, metric):
    return next(r[metric] for r in results if r["name"] == name and r["round"] == rnd)
lines = []; summ = {"medians": {}, "paired": {}}
for name in names:
    for metric in ("pp", "tg"):
        vals = [r[metric] for r in results if r["name"] == name]
        med = statistics.median(vals)
        summ["medians"][f"{name}_{metric}"] = {"vals": vals, "median": med}
        lines.append(f"[VM {name}] {metric}: vals={vals} median={med:.2f}")
PAIRS = [(f"{c}_t2/{c}_t1", f"{c}_t2", f"{c}_t1") for c in "EG"] + \
        [(f"E/G_t{t}", f"E_t{t}", f"G_t{t}") for t in (1, 2)]
for label, num, den in PAIRS:
    for metric in ("pp", "tg"):
        paired = [round(get(num, i, metric) / get(den, i, metric), 4) for i in range(1, 7)]
        pm = round(statistics.median(paired), 4)
        summ["paired"][f"{label}_{metric}"] = {"paired": paired, "paired_median": pm,
            "min": min(paired), "max": max(paired)}
        lines.append(f"[VM paired] {label} {metric}: paired={paired} paired_median={pm:.4f}")
for name in ("E_t1", "E_t2"):
    for metric in ("dec_dispatch_us", "dec_wait_us"):
        vals = [r[metric] for r in results if r["name"] == name and r[metric] is not None]
        if vals:
            lines.append(f"[VM {name}] {metric}: vals={vals} median={statistics.median(vals):.2f}")
lines.append(f"gen_sha E: {sorted({r['gen_sha'] for r in results if 'gen_sha' in r})} gen_n={sorted({r['gen_n'] for r in results if 'gen_n' in r})} rc={sorted({r['rc'] for r in results})}")
lines.append(f"load_before_1m: {[r['load_before'][0] for r in results]}")
meta["end_ist"] = time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200))
meta["loadavg_end"] = open("/proc/loadavg").read().split()[:3]
summary = "\n".join(lines); print(summary)
json.dump({"meta": meta, "runs": results, "summary": summ},
          open(os.path.join(HERE, "results.json"), "w"), indent=1)
open(os.path.join(HERE, "summary.txt"), "w").write(summary + "\n")
