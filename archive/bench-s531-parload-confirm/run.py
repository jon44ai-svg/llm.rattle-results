#!/usr/bin/env python3
"""s531 loader parallel load confirm. Hypotheses in README.md (committed first)."""
import hashlib, json, os, re, statistics, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(HERE, "..", "engine-v19-kvauto", "ids_pp128.txt")).read().split()
assert len(IDS) == 128
CSV = ",".join(IDS)
EXE = os.environ.get("EXE", "/tmp/s531/engine_v19kvauto")
ARMS = {f"t{t}": ["--prefill", "repack", "--chunk", "128",
                  "--load-threads", str(t)] for t in (1, 3, 4)}
ARMS["auto"] = ["--prefill", "repack", "--chunk", "128", "--load-threads", "0"]
ROUNDS = 6

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()

def parse(t):
    w = re.search(r"weights mode=(\S+) load_threads=(\d+) q4_tensors=(\d+) q6_tensors=(\d+) "
                  r"fallback=(\d+) orig_bytes=(\d+) repacked_bytes=(\d+) fallback_bytes=(\d+) "
                  r"arena_bytes=(\d+) resident_bytes=(\d+) repack_s=([\d.]+) load_s=([\d.]+)", t)
    rss = {s: (int(a), int(b)) for s, a, b in
           re.findall(r"rss stage=(\w+) rss_kb=(\d+) hwm_kb=(\d+)", t)}
    gen = [l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
    return {"mode": w.group(1) if w else None,
            "load_threads": int(w.group(2)) if w else None,
            "q4": int(w.group(3)) if w else None,
            "q6": int(w.group(4)) if w else None,
            "fallback": int(w.group(5)) if w else None,
            "arena_bytes": int(w.group(9)) if w else None,
            "repack_s": float(w.group(11)) if w else None,
            "load_s": float(w.group(12)) if w else None,
            "peak_hwm_kb": max((v[1] for v in rss.values()), default=None),
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12] if gen else None,
            "gen_n": len(gen)}

def run(tag, extra):
    cmd = [EXE, MODEL, "--ids", CSV, "--gen", "16"] + extra
    out = os.path.join(HERE, f"run_{tag}.txt")
    l0 = open("/proc/loadavg").read().split()[:3]; t0 = time.time()
    with open(out, "w") as f:
        f.write("$ " + " ".join("<ids>" if c == CSV else c for c in cmd) + "\n")
        f.flush()
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    txt = open(out).read()
    r = parse(txt)
    r.update(tag=tag, rc=rc, wall_s=round(time.time() - t0, 3),
             load_before=l0, load_after=open("/proc/loadavg").read().split()[:3],
             guard_msg=[l for l in txt.splitlines() if "load-threads" in l][:2])
    print(json.dumps(r), flush=True)
    return r

meta = {"git_head": subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"],
                                   capture_output=True, text=True).stdout.strip(),
        "exe": EXE, "exe_sha256": sha(EXE), "exe_bytes": os.path.getsize(EXE),
        "model_sha256": sha(MODEL),
        "loadavg_start": open("/proc/loadavg").read().split()[:3]}
print(json.dumps(meta), flush=True)
warmup = run("warmup_auto", ARMS["auto"])
names = list(ARMS)
results = []
for i in range(ROUNDS):
    order = names[i % len(names):] + names[:i % len(names)]
    for pos, name in enumerate(order, 1):
        r = run(f"r{i+1}p{pos}_{name}", ARMS[name])
        r.update(round=i + 1, pos=pos, arm=name); results.append(r)
orig = [run(f"orig_t{t}", ["--prefill", "orig-drop", "--load-threads", str(t)])
        for t in (1, 4)]
guards = [run(f"guard_{v}", ["--prefill", "repack", "--load-threads", v])
          for v in ("9", "abc")]

def med(arm, key):
    return statistics.median([r[key] for r in results if r["arm"] == arm])

def paired(num, den, key="load_s"):
    rs = []
    for i in range(1, ROUNDS + 1):
        a = [r[key] for r in results if r["arm"] == num and r["round"] == i][0]
        b = [r[key] for r in results if r["arm"] == den and r["round"] == i][0]
        rs.append(round(a / b, 4))
    return {"rounds": rs, "median": round(statistics.median(rs), 4),
            "rounds_below_1": sum(1 for x in rs if x < 1.0)}

summary = {"meta": meta, "warmup": warmup,
           "median_load_s": {a: med(a, "load_s") for a in names},
           "median_repack_s": {a: med(a, "repack_s") for a in names},
           "median_hwm_kb": {a: med(a, "peak_hwm_kb") for a in names},
           "paired_load_s": {f"{n}/{d}": paired(n, d) for n, d in
                             [("t3", "t1"), ("t4", "t1"), ("auto", "t1"),
                              ("auto", "t4"), ("t4", "t3")]},
           "gen_shas": sorted({r["gen_sha"] for r in results + [warmup] + orig}),
           "orig": orig, "guards": guards,
           "loadavg1m_before": [float(r["load_before"][0]) for r in results]}
with open(os.path.join(HERE, "results.json"), "w") as f:
    json.dump({"summary": summary, "results": results}, f, indent=1)
with open(os.path.join(HERE, "summary.txt"), "w") as f:
    f.write(json.dumps(summary, indent=1) + "\n")
print(json.dumps(summary, indent=1))
