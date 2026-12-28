#!/usr/bin/env python3
"""s484 orig-drop load overlap probe. Hypotheses in README.md (committed first)."""
import hashlib, json, os, re, statistics, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(HERE, "..", "engine-v19-kvauto", "ids_pp128.txt")).read().split()
assert len(IDS) == 128
CSV = ",".join(IDS)
EXE = os.environ.get("EXE", "/tmp/s458/engine_v19kvauto")
ARMS = {
    "A_orig_t1": ["--prefill", "orig-drop", "--chunk", "64", "--load-threads", "1"],
    "B_orig_t4": ["--prefill", "orig-drop", "--chunk", "64", "--load-threads", "4"],
    "C_rep_t1": ["--prefill", "repack", "--chunk", "128", "--load-threads", "1"],
    "D_rep_t4": ["--prefill", "repack", "--chunk", "128", "--load-threads", "4"],
}

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()

def parse(t):
    w = re.search(r"weights mode=(\S+) load_threads=(\d+).*?fallback=(\d+) orig_bytes=(\d+) "
                  r"repacked_bytes=(\d+) fallback_bytes=(\d+) arena_bytes=(\d+) "
                  r"resident_bytes=(\d+) repack_s=([\d.]+) load_s=([\d.]+)", t)
    rss = {s: (int(a), int(b)) for s, a, b in
           re.findall(r"rss stage=(\w+) rss_kb=(\d+) hwm_kb=(\d+)", t)}
    gen = [l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
    return {"mode": w.group(1) if w else None,
            "load_threads": int(w.group(2)) if w else None,
            "fallback": int(w.group(3)) if w else None,
            "arena_bytes": int(w.group(7)) if w else None,
            "repack_s": float(w.group(9)) if w else None,
            "load_s": float(w.group(10)) if w else None,
            "peak_hwm_kb": max((v[1] for v in rss.values()), default=None),
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "gen_n": len(gen)}

def run(tag, arm):
    cmd = [EXE, MODEL, "--ids", CSV, "--gen", "16"] + ARMS[arm]
    out = os.path.join(HERE, f"run_{tag}.txt")
    l0 = open("/proc/loadavg").read().split()[:3]; t0 = time.time()
    with open(out, "w") as f:
        f.write("$ " + " ".join("<ids>" if c == CSV else c for c in cmd) + "\n")
        f.flush()
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    r = parse(open(out).read())
    r.update(tag=tag, arm=arm, rc=rc, wall_s=round(time.time() - t0, 3),
             load_before=l0, load_after=open("/proc/loadavg").read().split()[:3])
    print(json.dumps(r), flush=True)
    return r

meta = {"git_head": subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"],
                                   capture_output=True, text=True).stdout.strip(),
        "exe": EXE, "exe_sha256": sha(EXE), "model_sha256": sha(MODEL),
        "loadavg_start": open("/proc/loadavg").read().split()[:3]}
print(json.dumps(meta), flush=True)
names = list(ARMS)
results = []
for i in range(4):
    order = names[i:] + names[:i]  # rotate start arm each round
    for pos, name in enumerate(order, 1):
        r = run(f"r{i+1}p{pos}_{name}", name)
        r.update(round=i + 1, pos=pos); results.append(r)

def med(arm, key):
    return statistics.median([r[key] for r in results if r["arm"] == arm])

def paired(num, den, key="load_s"):
    rs = []
    for i in range(1, 5):
        a = [r[key] for r in results if r["arm"] == num and r["round"] == i][0]
        b = [r[key] for r in results if r["arm"] == den and r["round"] == i][0]
        rs.append(round(a / b, 4))
    return {"rounds": rs, "median": round(statistics.median(rs), 4)}

summ = {"meta": meta,
        "medians": {a: {k: med(a, k) for k in ("load_s", "repack_s", "wall_s", "peak_hwm_kb")}
                    for a in names},
        "arena_share_A": round(statistics.median(
            [(r["load_s"] - r["repack_s"]) / r["load_s"]
             for r in results if r["arm"] == "A_orig_t1"]), 4),
        "paired_load_s": {"B/A": paired("B_orig_t4", "A_orig_t1"),
                          "D/C": paired("D_rep_t4", "C_rep_t1"),
                          "A/D": paired("A_orig_t1", "D_rep_t4"),
                          "A/C": paired("A_orig_t1", "C_rep_t1")},
        "gen_shas": sorted({r["gen_sha"] for r in results}),
        "results": results}
json.dump(summ, open(os.path.join(HERE, "results.json"), "w"), indent=1)
print(json.dumps({k: summ[k] for k in ("medians", "arena_share_A", "paired_load_s", "gen_shas")}, indent=1))
