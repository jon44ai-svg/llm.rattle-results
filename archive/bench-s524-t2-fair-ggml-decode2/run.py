#!/usr/bin/env python3
"""s524 t2 fair ggml decode2/threaded: S shipped t1 / D decode2 t1 /
T threaded t2 / G ggml t2, pp128/gen128, 5r rotated, load-gated.
Hypotheses pre-registered in README.md. Paired ratios are the claim."""
import hashlib, json, os, re, statistics, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__)); WS = os.path.expanduser("~/workspace")
REPO = os.path.dirname(HERE)
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(REPO, "engine-v19-kvauto/ids_pp128.txt")).read().split())
assert len(IDS.split(",")) == 128
BENCH = os.path.join(WS, "llm-test-vm/llama-b13368/llama-b13368/llama-bench")
def eng(exe, extra): return [exe, MODEL, "--ids", IDS, "--gen", "128",
    "--prefill", "orig-drop", "--chunk", "64", "--load-threads", "1"] + extra
ARMS = {
 "S_t1": ("3", eng("/tmp/s524/engine_v19kvauto", [])),
 "D_t1": ("3", eng("/tmp/s524/engine_decode2", [])),
 "T_t2": ("2-3", eng("/tmp/s524/engine_v19kvautothreaded", ["--threads", "2"])),
 "G_t2": ("2-3", [BENCH, "-m", MODEL, "-p", "128", "-n", "128", "-r", "1", "-t", "2", "-ngl", "0"]),
}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""): h.update(blk)
    return h.hexdigest()
def load1(): return float(open("/proc/loadavg").read().split()[0])
def mem_avail_mb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable:"): return int(l.split()[1]) // 1024
    return 0
def wait_gate(thresh, cap_s, label, mem_mb=2000):
    t0 = time.time()
    while (load1() >= thresh or mem_avail_mb() < mem_mb) and time.time() - t0 < cap_s:
        print(f"gate {label}: load1={load1():.2f} thresh={thresh} mem_avail={mem_avail_mb()}MB>={mem_mb} waited {int(time.time()-t0)}s", flush=True)
        time.sleep(15)
    ok = load1() < thresh and mem_avail_mb() >= mem_mb
    print(f"gate {label}: load1={load1():.2f} mem_avail={mem_avail_mb()}MB ok={ok} waited={int(time.time()-t0)}s", flush=True)
    g = {"label": label, "thresh": thresh, "mem_mb": mem_mb, "ok": ok,
         "waited_s": int(time.time() - t0), "load1": load1(), "mem_avail_mb": mem_avail_mb()}
    if not ok:
        json.dump({"aborted_gate": g}, open(os.path.join(HERE, "aborted-gate.json"), "w"), indent=1)
        raise SystemExit(f"gate timeout {label}: inconclusive, no contended run")
    return g
def parse_e(txt):
    m = re.search(r"prefill_tok_s=([\d.]+).*decode_tok_s=([\d.]+)", txt)
    gen = [l.split()[2] for l in txt.splitlines() if l.startswith("gen ")]
    pool = [l for l in txt.splitlines() if l.startswith("pool ")]
    return {"pp": float(m.group(1)) if m else None, "tg": float(m.group(2)) if m else None,
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "gen_n": len(gen), "pool": pool}
def parse_g(txt):
    pp = re.search(r"\|\s*pp128\s*\|\s*([\d.]+)\s*±", txt); tg = re.search(r"\|\s*tg128\s*\|\s*([\d.]+)\s*±", txt)
    bd = re.search(r"build: (\S+ \(\d+\))", txt)
    return {"pp": float(pp.group(1)) if pp else None, "tg": float(tg.group(1)) if tg else None,
            "build": bd.group(1) if bd else None}
def run(tag, pin, cmd, parse):
    out = os.path.join(HERE, f"run_{tag}.txt"); l0 = open("/proc/loadavg").read().split()[:3]; t0 = time.time()
    with open(out, "w") as f:
        f.write(f"$ taskset -c {pin} " + " ".join("<ids>" if c == IDS else c for c in cmd) + "\n"); f.flush()
        rc = subprocess.run(["taskset", "-c", pin] + cmd, stdout=f, stderr=subprocess.STDOUT, timeout=900).returncode
    r = parse(open(out).read())
    r.update(tag=tag, rc=rc, wall_s=round(time.time() - t0, 2), load_before=l0,
             load_after=open("/proc/loadavg").read().split()[:3])
    print(json.dumps({k: v for k, v in r.items() if k != "pool"}), flush=True); return r
meta = {"start_ist": time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200)),
        "branch": "quill/s524", "model_sha256": sha(MODEL),
        "bin_sha256": {n: sha(c[1][0]) for n, c in ARMS.items() if n != "G_t2"},
        "loadavg_start": open("/proc/loadavg").read().split()[:3]}
print(json.dumps(meta), flush=True)
gates = [wait_gate(1.8, int(os.environ.get("S524_WAIT_S", "1500")), "round1")]
names = list(ARMS); results = []
for i in range(5):
    if i: gates.append(wait_gate(2.5, 900, f"round{i+1}"))
    order = names[i % 4:] + names[:i % 4]
    for pos, name in enumerate(order, 1):
        if i or pos > 1: gates.append(wait_gate(99.0, 900, f"mem_r{i+1}p{pos}_{name}"))
        pin, cmd = ARMS[name]
        r = run(f"r{i+1}p{pos}_{name}", pin, cmd, parse_g if name == "G_t2" else parse_e)
        r.update(name=name, round=i + 1, pos=pos); results.append(r)
def get(name, rnd, metric):
    return next(r[metric] for r in results if r["name"] == name and r["round"] == rnd)
lines = []; summ = {"medians": {}, "paired": {}}
for name in names:
    for metric in ("pp", "tg"):
        vals = [r[metric] for r in results if r["name"] == name]
        med = statistics.median(vals); summ["medians"][f"{name}_{metric}"] = {"vals": vals, "median": med}
        lines.append(f"[VM {name}] {metric}: vals={vals} median={med:.2f}")
PAIRS = [("D/S", "D_t1", "S_t1"), ("T/S", "T_t2", "S_t1"), ("T/G", "T_t2", "G_t2"), ("D/G", "D_t1", "G_t2")]
for label, num, den in PAIRS:
    for metric in ("pp", "tg"):
        paired = [round(get(num, i, metric) / get(den, i, metric), 4) for i in range(1, 6)]
        pm = round(statistics.median(paired), 4)
        summ["paired"][f"{label}_{metric}"] = {"paired": paired, "paired_median": pm}
        lines.append(f"[VM paired] {label} {metric}: paired={paired} paired_median={pm:.4f}")
for metric in ("pp", "tg"):
    est = round(summ["paired"][f"D/S_{metric}"]["paired_median"] * summ["paired"][f"T/G_{metric}"]["paired_median"], 4)
    summ[f"combined_est_{metric}"] = est
    lines.append(f"[VM est] combined (D/S)x(T/G) {metric}: {est:.4f} (estimate, no combined engine)")
lines.append(f"gen_sha engine: {sorted({r['gen_sha'] for r in results if 'gen_sha' in r})} gen_n={sorted({r['gen_n'] for r in results if 'gen_n' in r})} rc={sorted({r['rc'] for r in results})}")
lines.append(f"gates: {gates}")
lines.append(f"load_before_1m: {[r['load_before'][0] for r in results]}")
meta["end_ist"] = time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200))
meta["loadavg_end"] = open("/proc/loadavg").read().split()[:3]
summary = "\n".join(lines); print(summary)
json.dump({"meta": meta, "gates": gates, "runs": results, "summary": summ},
          open(os.path.join(HERE, "results.json"), "w"), indent=1)
open(os.path.join(HERE, "summary.txt"), "w").write(summary + "\n")
