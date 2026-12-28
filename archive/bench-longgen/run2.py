#!/usr/bin/env python3
"""bench-longgen s432 run2: raw enumeration sustained gate [VM t1].
Rerun hypotheses R1-R5 in README.md, committed before this run.
Fixes run.py wall quantization (0.2s poll, 10s sampling)."""
import hashlib, json, os, re, statistics, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
EXE = "/tmp/bench6/engine_v19kvauto"
PROMPT = "\n".join(str(i) for i in range(1, 51)) + "\n"
BASE = [EXE, MODEL, "--prefill", "repack", "--chunk", "64",
        "--raw", "--prompt", PROMPT]
ARMS = [("S3_short_raw", BASE + ["--gen", "128", "--kv", "f16"], 700),
        ("L3_long_raw", BASE + ["--gen", "4096", "--kv", "auto"], 1050)]

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()

def loadavg():
    return [float(x) for x in open("/proc/loadavg").read().split()[:3]]

def memavail_mb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024

def ist(t=None):
    return time.strftime("%Y-%m-%dT%H:%M:%S+02:00",
                         time.gmtime((t or time.time()) + 7200))

def gate(need_mb, tag, log):
    t0 = time.time()
    while True:
        avail, load1 = memavail_mb(), loadavg()[0]
        if (avail >= need_mb and load1 < 2.0) or \
                time.time() - t0 > 600:
            log.append({"tag": tag, "need_mb": need_mb,
                        "avail_mb": avail, "load1": load1,
                        "waited_s": round(time.time() - t0, 1),
                        "at": ist()})
            print(f"gate {tag}: avail={avail}MB load1={load1} "
                  f"waited={time.time()-t0:.0f}s", flush=True)
            return
        time.sleep(5)

def parse(t):
    m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) "
                  r"prefill_tok_s=([\d.]+) decode_steps=(\d+) "
                  r"decode_s=([\d.]+) decode_tok_s=([\d.]+) "
                  r"total_s=([\d.]+)", t)
    gen = [int(l.split()[2]) for l in t.splitlines()
           if l.startswith("gen ")]
    steps = [float(x) for x in
             re.findall(r"phase=decode ms=([\d.]+)", t)]
    kv = re.search(r"kv=(f32|f16) kv_auto=(\S+)", t)
    pl = re.search(r"prompt_len=(\d+) gen_count=(\d+)", t)
    rss = re.findall(r"hwm_kb=(\d+)", t)
    r = {"gen_ids": gen, "gen_n": len(gen),
         "gen_sha": hashlib.sha256(
             ",".join(map(str, gen)).encode()).hexdigest()[:12],
         "kv": kv.group(1) if kv else None,
         "kv_auto": kv.group(2) if kv else None,
         "prompt_len": int(pl.group(1)) if pl else None,
         "gen_count": int(pl.group(2)) if pl else None,
         "peak_hwm_kb": max(map(int, rss)) if rss else None,
         "eos_stop": bool(gen and gen[-1] in (151645, 151643))}
    if m:
        r.update(prefill_tokens=int(m.group(1)),
                 prefill_s=float(m.group(2)),
                 prefill_tok_s=float(m.group(3)),
                 decode_steps=int(m.group(4)),
                 decode_s=float(m.group(5)),
                 decode_tok_s=float(m.group(6)),
                 total_s=float(m.group(7)))
    if len(steps) >= 384:
        n = len(steps)
        for name, seg in [("first128", steps[:128]),
                          ("mid128", steps[n//2-64:n//2+64]),
                          ("last128", steps[-128:])]:
            r[f"step_ms_{name}_median"] = round(
                statistics.median(seg), 2)
    return r

def run(tag, cmd, need_mb, gates):
    gate(need_mb, tag, gates)
    out = os.path.join(HERE, f"run_{tag}.txt")
    rec = {"tag": tag, "start_ist": ist(),
           "load_before": loadavg(),
           "memavail_before_mb": memavail_mb(), "samples": []}
    t0 = time.time()
    last_sample = 0.0
    with open(out, "w") as f:
        f.write("$ taskset -c 3 " + " ".join(
            "<raw-enum-1..50>" if c == PROMPT else c
            for c in cmd) + "\n")
        f.flush()
        p = subprocess.Popen(["taskset", "-c", "3"] + cmd,
                             stdout=f, stderr=subprocess.STDOUT)
        while p.poll() is None:
            now = time.time() - t0
            if now - last_sample >= 10:
                rec["samples"].append(
                    {"t_s": round(now), "load1": loadavg()[0],
                     "memavail_mb": memavail_mb()})
                last_sample = now
            time.sleep(0.2)
        rec["rc"] = p.returncode
    rec["wall_s"] = round(time.time() - t0, 2)
    rec["load_after"] = loadavg()
    rec["memavail_after_mb"] = memavail_mb()
    rec.update(parse(open(out).read()))
    rec["e2e_gen_tok_s"] = round(rec["gen_n"] / rec["wall_s"], 2)
    loads = [s["load1"] for s in rec["samples"]]
    rec["sampled_load1_min"] = min(loads) if loads else None
    rec["sampled_load1_max"] = max(loads) if loads else None
    print(json.dumps({k: v for k, v in rec.items()
                      if k not in ("gen_ids", "samples")}),
          flush=True)
    return rec

meta = {"start_ist": ist(), "exe_sha256": sha(EXE),
        "model_sha256": sha(MODEL), "prompt": "raw 1..50 lines",
        "loadavg_start": loadavg(),
        "memavail_start_mb": memavail_mb()}
print(json.dumps(meta), flush=True)
gates, results = [], []
for tag, cmd, need in ARMS:
    results.append(run(tag, cmd, need, gates))
by = {r["tag"]: r for r in results}
checks = {
    "L3_prefix_eq_S3": by["L3_long_raw"]["gen_ids"][:128]
        == by["S3_short_raw"]["gen_ids"],
    "L3_gate_wall_ge_120": by["L3_long_raw"]["wall_s"] >= 120,
    "L3_gate_decode_ge_120":
        by["L3_long_raw"].get("decode_s", 0) >= 120,
    "L3_gen_n": by["L3_long_raw"]["gen_n"],
}
lines = []
for r in results:
    lines.append(
        f"[VM t1] {r['tag']}: wall={r['wall_s']}s rc={r['rc']} "
        f"prompt_len={r['prompt_len']} gen_n={r['gen_n']}/"
        f"{r['gen_count']} kv={r['kv']} kv_auto={r['kv_auto']} "
        f"pp={r.get('prefill_tok_s')} dec={r.get('decode_tok_s')} "
        f"e2e={r['e2e_gen_tok_s']} tok/s decode_s={r.get('decode_s')} "
        f"gen_sha={r['gen_sha']} eos_stop={r['eos_stop']} "
        f"hwm_kb={r['peak_hwm_kb']} load_before={r['load_before']} "
        f"load_after={r['load_after']} sampled_load1="
        f"{r['sampled_load1_min']}..{r['sampled_load1_max']}")
    if "step_ms_first128_median" in r:
        lines.append(
            f"[VM t1] {r['tag']} step_ms median first128="
            f"{r['step_ms_first128_median']} mid128="
            f"{r['step_ms_mid128_median']} last128="
            f"{r['step_ms_last128_median']}")
lines.append(f"checks: {json.dumps(checks)}")
summary = "\n".join(lines)
print(summary, flush=True)
meta["end_ist"] = ist()
json.dump({"meta": meta, "gates": gates, "runs": results,
           "checks": checks},
          open(os.path.join(HERE, "results2.json"), "w"), indent=1)
open(os.path.join(HERE, "summary2.txt"), "w").write(summary + "\n")
