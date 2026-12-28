#!/usr/bin/env python3
"""s490 t2 prefill confirm [VM quota-bound]: threaded candidate t1 vs t2,
pp128/gen128, 7 rounds ABBA order, nested taskset, quiet-wait <=480s for
load1<=1.5. Hypotheses pre-registered in README.md (committed first)."""
import hashlib, json, os, re, statistics, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__)); WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(HERE, "../engine-v19-kvauto/ids_pp128.txt")).read().split())
assert len(IDS.split(",")) == 128
E = "/tmp/s490/engine_v19kvautothreaded"
PIN = {1: "3", 2: "2-3"}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""): h.update(blk)
    return h.hexdigest()
def load1(): return float(open("/proc/loadavg").read().split()[0])
def parse_e(txt):
    m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) prefill_tok_s=([\d.]+) decode_steps=(\d+) decode_s=([\d.]+) decode_tok_s=([\d.]+)", txt)
    gen = [l.split()[2] for l in txt.splitlines() if l.startswith("gen ")]
    pool = [l for l in txt.splitlines() if l.startswith("pool ")]
    return {"pp": float(m.group(3)) if m else None, "tg": float(m.group(6)) if m else None,
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "gen_n": len(gen), "pool": pool}
meta = {"branch": "quill/s490", "model_sha256": sha(MODEL), "E_sha256": sha(E),
        "nproc": os.cpu_count(), "loadavg_start": open("/proc/loadavg").read().split()[:3],
        "quota_caveat": "VM ~1.5-CPU shared quota, 4 vCPU visible; not unquota'd"}
def siblings():
    out = subprocess.run(["ps","-eo","args"],capture_output=True,text=True).stdout
    return sum(1 for l in out.splitlines() if ("engine_v19" in l or "llama-bench" in l) and "ps -eo" not in l)
waited = 0; calm = 0
while waited < 3600:
    ok = siblings() == 0 and load1() <= 1.2
    calm = calm + 1 if ok else 0
    print(f"quiet-wait load1={load1():.2f} siblings={siblings()} calm={calm} waited={waited}s", flush=True)
    if calm >= 2: break
    time.sleep(20); waited += 20
meta["quiet_wait_s"] = waited; meta["load1_after_wait"] = load1()
meta["start_ist"] = time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200))
print(json.dumps(meta), flush=True)
results = []
for rnd in range(1, 8):
    pw = 0
    while siblings() > 0 and pw < 600:
        print(f"round{rnd} pause siblings={siblings()} load1={load1():.2f}", flush=True)
        time.sleep(15); pw += 15
    order = [1, 2] if rnd % 2 == 1 else [2, 1]
    for pos, t in enumerate(order, 1):
        cmd = [E, MODEL, "--ids", IDS, "--gen", "128", "--prefill", "orig-drop",
               "--chunk", "64", "--load-threads", "1", "--threads", str(t)]
        tag = f"r{rnd}p{pos}_E_t{t}"; out = os.path.join(HERE, f"run_{tag}.txt")
        l0 = open("/proc/loadavg").read().split()[:3]; t0 = time.time()
        with open(out, "w") as f:
            f.write(f"$ taskset -c {PIN[t]} " + " ".join("<ids>" if c == IDS else c for c in cmd) + "\n"); f.flush()
            rc = subprocess.run(["taskset", "-c", PIN[t]] + cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        r = parse_e(open(out).read())
        r.update(tag=tag, name=f"E_t{t}", round=rnd, pos=pos, rc=rc,
                 wall_s=round(time.time() - t0, 2), load_before=l0,
                 load_after=open("/proc/loadavg").read().split()[:3])
        results.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "pool"}), flush=True)
def get(name, rnd, metric):
    return next(r[metric] for r in results if r["name"] == name and r["round"] == rnd)
lines = []; summ = {"medians": {}, "paired": {}}
for name in ("E_t1", "E_t2"):
    for metric in ("pp", "tg"):
        vals = [r[metric] for r in results if r["name"] == name]
        med = statistics.median(vals)
        summ["medians"][f"{name}_{metric}"] = {"vals": vals, "median": med}
        lines.append(f"[VM {name}] {metric}: vals={vals} median={med:.2f}")
for metric in ("pp", "tg"):
    paired = [round(get("E_t2", i, metric) / get("E_t1", i, metric), 4) for i in range(1, 8)]
    pm = round(statistics.median(paired), 4)
    summ["paired"][f"E_t2/E_t1_{metric}"] = {"paired": paired, "paired_median": pm,
        "min": min(paired), "max": max(paired)}
    lines.append(f"[VM paired] E_t2/E_t1 {metric}: paired={paired} paired_median={pm:.4f}")
loads = [float(r["load_before"][0]) for r in results]
summ["load_before_1m"] = loads; summ["load_before_1m_median"] = statistics.median(loads)
lines.append(f"gen_sha E: {sorted({r['gen_sha'] for r in results})} gen_n={sorted({r['gen_n'] for r in results})} rc={sorted({r['rc'] for r in results})}")
lines.append(f"load_before_1m: {loads} median={statistics.median(loads):.2f} quiet_wait_s={waited}")
meta["end_ist"] = time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200))
meta["loadavg_end"] = open("/proc/loadavg").read().split()[:3]
summary = "\n".join(lines); print(summary)
json.dump({"meta": meta, "runs": results, "summary": summ},
          open(os.path.join(HERE, "results.json"), "w"), indent=1)
open(os.path.join(HERE, "summary.txt"), "w").write(summary + "\n")
