#!/usr/bin/env python3
"""s522: decode ctx512 fair. A shipped kvauto (512 ids, gen64) vs
C ggml b13368 tg64@depth512, t1 taskset3, 5r AB/BA. Hypotheses in README."""
import hashlib, json, os, re, statistics, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__)); WS = os.path.expanduser("~/workspace")
ROOT = os.path.dirname(HERE)
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(ROOT, "engine-v19-kvauto/ids_pp128.txt")).read().split()
assert len(IDS) == 128
CSV = ",".join(IDS * 4)  # 512 prompt ids
A = "/tmp/s522/engine_v19kvauto"
BENCH = os.path.join(WS, "llm-test-vm/llama-b13368/llama-b13368/llama-bench")
CMDS = {"A_kvauto": [A, MODEL, "--ids", CSV, "--gen", "64",
                     "--prefill", "orig-drop", "--chunk", "64"],
        "C_ggml": [BENCH, "-m", MODEL, "-pg", "512,64",
                   "-r", "1", "-t", "1", "-ngl", "0"]}
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''): h.update(blk)
    return h.hexdigest()
def parse_e(t):
    m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) prefill_tok_s=([\d.]+) "
                  r"decode_steps=(\d+) decode_s=([\d.]+) decode_tok_s=([\d.]+)", t)
    gen = [l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
    rss = re.findall(r"hwm_kb=(\d+)", t)
    return {"pp": float(m.group(3)) if m else None, "tg": float(m.group(6)) if m else None,
            "decode_steps": int(m.group(4)) if m else None,
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "gen_n": len(gen), "peak_hwm_kb": max(map(int, rss)) if rss else None,
            "paris": "Paris" in t}
def parse_g(t):
    tg = re.search(r"tg64\s*\|\s*([\d.]+)\s*±", t)
    pp = re.search(r"pp512\s*\|\s*([\d.]+)\s*±", t)
    be = re.search(r"loaded CPU backend from (\S+)", t)
    bd = re.search(r"build: (\S+ \(\d+\))", t)
    return {"tg": float(tg.group(1)) if tg else None, "pp": float(pp.group(1)) if pp else None,
            "backend": os.path.basename(be.group(1)) if be else None,
            "build": bd.group(1) if bd else None}
def run(tag, cmd, parse):
    out = os.path.join(HERE, f"run_{tag}.txt")
    l0 = open("/proc/loadavg").read().split()[:3]; t0 = time.time()
    with open(out, "w") as f:
        f.write("$ taskset -c 3 " + " ".join("<ids512>" if c == CSV else c for c in cmd) + "\n"); f.flush()
        rc = subprocess.run(["taskset", "-c", "3"] + cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    r = parse(open(out).read())
    r.update(tag=tag, rc=rc, wall_s=round(time.time() - t0, 2), load_before=l0,
             load_after=open("/proc/loadavg").read().split()[:3],
             start_ist=time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(t0 + 7200)))
    print(json.dumps(r), flush=True); return r
meta = {"start_ist": time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200)),
        "model_sha256": sha(MODEL), "A_sha256": sha(A),
        "engine_rt_sha256": sha(os.path.join(ROOT, "engine-v19-kvauto/engine.rt")),
        "loadavg_start": open("/proc/loadavg").read().split()[:3]}
print(json.dumps(meta), flush=True)
verify = run("verify_A_paris", [A, MODEL, "--prompt", "What is the capital of France?",
                                "--gen", "32", "--prefill", "orig-drop"], parse_e)
results = []
for i in range(5):
    order = ["A_kvauto", "C_ggml"] if i % 2 == 0 else ["C_ggml", "A_kvauto"]
    for pos, name in enumerate(order, 1):
        r = run(f"t1_r{i+1}p{pos}_{name}", CMDS[name],
                parse_g if name == "C_ggml" else parse_e)
        r.update(name=name, round=i + 1, pos=pos); results.append(r)
lines = []; summ = {"medians": {}, "ratios": {}}
for name in CMDS:
    vals = [r["tg"] for r in results if r["name"] == name]
    summ["medians"][f"{name}_tg"] = {"vals": vals, "median": statistics.median(vals)}
    lines.append(f"[VM t1] {name} tg@ctx512: vals={vals} median={statistics.median(vals):.2f}")
for name in CMDS:
    vals = [r["pp"] for r in results if r["name"] == name]
    lines.append(f"[VM t1] {name} pp512: vals={vals} median={statistics.median(vals):.2f}")
paired_pp = [round(next(r["pp"] for r in results if r["name"] == "A_kvauto" and r["round"] == i) /
                next(r["pp"] for r in results if r["name"] == "C_ggml" and r["round"] == i), 4)
          for i in range(1, 6)]
summ["ratios"]["A/C_pp"] = {"paired": paired_pp, "paired_median": round(statistics.median(paired_pp), 4)}
lines.append(f"[VM t1] ratio A/C pp512: paired={paired_pp} paired_median={statistics.median(paired_pp):.4f}")
paired = [round(next(r["tg"] for r in results if r["name"] == "A_kvauto" and r["round"] == i) /
                next(r["tg"] for r in results if r["name"] == "C_ggml" and r["round"] == i), 4)
          for i in range(1, 6)]
summ["ratios"]["A/C_tg"] = {"paired": paired, "paired_median": round(statistics.median(paired), 4)}
lines.append(f"[VM t1] ratio A/C tg@ctx512: paired={paired} paired_median={statistics.median(paired):.4f}")
lines.append(f"A gen_sha={sorted({r['gen_sha'] for r in results if 'gen_sha' in r})} "
             f"decode_steps={[r.get('decode_steps') for r in results if r['name']=='A_kvauto']} "
             f"paris_verify={verify['paris']}")
lines.append(f"load_before_1m: {[r['load_before'][0] for r in results]}")
meta["end_ist"] = time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200))
meta["loadavg_end"] = open("/proc/loadavg").read().split()[:3]
summary = "\n".join(lines); print(summary)
json.dump({"meta": meta, "verify": verify, "runs": results, "summary": summ},
          open(os.path.join(HERE, "results.json"), "w"), indent=1)
open(os.path.join(HERE, "summary.txt"), "w").write(summary + "\n")
