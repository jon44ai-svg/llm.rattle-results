#!/usr/bin/env python3
"""bench-longgen s432: minutes-long whole-model gate [VM t1].
Hypotheses pre-registered in README.md (committed before any run).
Arms S1/S2 short f16, L1 long_count gen4096 --kv auto (gate),
L2 long_pp128 gen4096 --kv auto (EOS-truncation check)."""
import hashlib, json, os, re, statistics, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
EXE = "/tmp/bench6/engine_v19kvauto"
IDS = open(os.path.join(HERE, "..", "engine-v19-kvauto",
                        "ids_pp128.txt")).read().split()
assert len(IDS) == 128
CSV = ",".join(IDS)
PROMPT = ("Count upward from 1 to 5000. Write exactly one integer "
          "per line, in order, with no other text. Do not stop, "
          "skip, summarize, or conclude until you reach 5000.")
BASE = [EXE, MODEL, "--prefill", "repack", "--chunk", "64"]
ARMS = [
    ("S1_short_count", BASE + ["--prompt", PROMPT, "--gen", "128",
                               "--kv", "f16"], 700),
    ("S2_short_pp128", BASE + ["--ids", CSV, "--gen", "128",
                               "--kv", "f16"], 700),
    ("L1_long_count", BASE + ["--prompt", PROMPT, "--gen", "4096",
                              "--kv", "auto"], 1050),
    ("L2_long_pp128", BASE + ["--ids", CSV, "--gen", "4096",
                              "--kv", "auto"], 1050),
]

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
    return None

def ist(t=None):
    return time.strftime("%Y-%m-%dT%H:%M:%S+02:00",
                         time.gmtime((t or time.time()) + 7200))

def memguard(need_mb, tag, log):
    t0 = time.time()
    while True:
        avail = memavail_mb()
        if avail >= need_mb or time.time() - t0 > 600:
            log.append({"tag": tag, "need_mb": need_mb,
                        "avail_mb": avail,
                        "waited_s": round(time.time() - t0, 1),
                        "at": ist()})
            print(f"memguard {tag}: avail={avail}MB need={need_mb}MB "
                  f"waited={time.time()-t0:.0f}s", flush=True)
            return avail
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

def run(tag, cmd, need_mb, guards):
    memguard(need_mb, tag, guards)
    out = os.path.join(HERE, f"run_{tag}.txt")
    rec = {"tag": tag, "start_ist": ist(),
           "load_before": loadavg(),
           "memavail_before_mb": memavail_mb(), "samples": []}
    t0 = time.time()
    with open(out, "w") as f:
        f.write("$ taskset -c 3 " + " ".join(
            "<ids>" if c == CSV else c for c in cmd) + "\n")
        f.flush()
        p = subprocess.Popen(["taskset", "-c", "3"] + cmd,
                             stdout=f, stderr=subprocess.STDOUT)
        while p.poll() is None:
            if time.time() - t0 > 20:
                rec["samples"].append(
                    {"t_s": round(time.time() - t0),
                     "load1": loadavg()[0],
                     "memavail_mb": memavail_mb()})
            time.sleep(10)
        rec["rc"] = p.returncode
    rec["wall_s"] = round(time.time() - t0, 2)
    rec["load_after"] = loadavg()
    rec["memavail_after_mb"] = memavail_mb()
    rec.update(parse(open(out).read()))
    if rec["wall_s"] > 0:
        rec["e2e_gen_tok_s"] = round(rec["gen_n"] / rec["wall_s"], 2)
    print(json.dumps({k: v for k, v in rec.items()
                      if k not in ("gen_ids", "samples")}),
          flush=True)
    return rec

meta = {"start_ist": ist(), "exe": EXE, "exe_sha256": sha(EXE),
        "model_sha256": sha(MODEL), "prompt": PROMPT,
        "loadavg_start": loadavg(),
        "memavail_start_mb": memavail_mb()}
print(json.dumps(meta), flush=True)
guards, results = [], []
for tag, cmd, need in ARMS:
    results.append(run(tag, cmd, need, guards))
by = {r["tag"]: r for r in results}
checks = {
    "L1_prefix_eq_S1": by["L1_long_count"]["gen_ids"][:128]
        == by["S1_short_count"]["gen_ids"],
    "L2_prefix_eq_S2": by["L2_long_pp128"]["gen_ids"][:128]
        == by["S2_short_pp128"]["gen_ids"],
    "S2_gen_sha": by["S2_short_pp128"]["gen_sha"],
    "L1_gate_wall_ge_120": by["L1_long_count"]["wall_s"] >= 120,
    "L1_gate_decode_ge_120":
        by["L1_long_count"].get("decode_s", 0) >= 120,
}
f32_ids=[int(l.split()[2]) for l in open(os.path.join(
    HERE,"..","bench-fair6","run_t1_r1p1_A_kvauto.txt"))
    if l.startswith("gen ")]
def first_div(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y: return i
    return None
checks["f32_pin_gen_n"]=len(f32_ids)
checks["S2_first_div_vs_f32"]=first_div(
    by["S2_short_pp128"]["gen_ids"],f32_ids)
checks["L2_first_div_vs_f32"]=first_div(
    by["L2_long_pp128"]["gen_ids"],f32_ids)
lines = []
for r in results:
    lines.append(
        f"[VM t1] {r['tag']}: wall={r['wall_s']}s rc={r['rc']} "
        f"prompt_len={r['prompt_len']} gen_n={r['gen_n']}/"
        f"{r['gen_count']} kv={r['kv']} kv_auto={r['kv_auto']} "
        f"pp={r.get('prefill_tok_s')} dec={r.get('decode_tok_s')} "
        f"e2e={r.get('e2e_gen_tok_s')} tok/s "
        f"decode_s={r.get('decode_s')} gen_sha={r['gen_sha']} "
        f"eos_stop={r['eos_stop']} hwm_kb={r['peak_hwm_kb']} "
        f"load_before={r['load_before']} load_after={r['load_after']}")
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
json.dump({"meta": meta, "memguards": guards, "runs": results,
           "checks": checks},
          open(os.path.join(HERE, "results.json"), "w"), indent=1)
open(os.path.join(HERE, "summary.txt"), "w").write(summary + "\n")
