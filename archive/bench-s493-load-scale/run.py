#!/usr/bin/env python3
"""s493 thread load parallel scale bench. Hypotheses in README.md (committed first)."""
import hashlib, json, os, re, statistics, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(HERE, "..", "engine-v19-kvauto", "ids_pp128.txt")).read().split()
assert len(IDS) == 128
CSV = ",".join(IDS)
EXE = os.environ.get("EXE", "/tmp/s458/engine_v19kvauto")
THREADS = [1, 2, 3, 4, 6, 8]
ARMS = {f"t{t}": ["--prefill", "repack", "--chunk", "128",
                  "--load-threads", str(t)] for t in THREADS}
ROUNDS = 6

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
    load_s = float(w.group(10)) if w else None
    repack_s = float(w.group(9)) if w else None
    return {"mode": w.group(1) if w else None,
            "load_threads": int(w.group(2)) if w else None,
            "fallback": int(w.group(3)) if w else None,
            "repack_s": repack_s, "load_s": load_s,
            "residual_s": round(load_s - repack_s, 3) if w else None,
            "peak_hwm_kb": max((v[1] for v in rss.values()), default=None),
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "gen_n": len(gen)}

def run(tag, extra):
    cmd = [EXE, MODEL, "--ids", CSV, "--gen", "16"] + extra
    out = os.path.join(HERE, f"run_{tag}.txt")
    l0 = open("/proc/loadavg").read().split()[:3]; t0 = time.time()
    with open(out, "w") as f:
        f.write("$ " + " ".join("<ids>" if c == CSV else c for c in cmd) + "\n")
        f.flush()
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    r = parse(open(out).read())
    r.update(tag=tag, rc=rc, wall_s=round(time.time() - t0, 3),
             load_before=l0, load_after=open("/proc/loadavg").read().split()[:3])
    print(json.dumps(r), flush=True)
    return r

meta = {"git_head": subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"],
                                   capture_output=True, text=True).stdout.strip(),
        "exe": EXE, "exe_sha256": sha(EXE), "model_sha256": sha(MODEL),
        "loadavg_start": open("/proc/loadavg").read().split()[:3]}
print(json.dumps(meta), flush=True)
warmup = run("warmup_auto", ["--prefill", "repack", "--chunk", "128",
                             "--load-threads", "0"])
names = list(ARMS)
results = []
for i in range(ROUNDS):
    order = names[i:] + names[:i]  # rotate: full position balance over 6 rounds
    for pos, name in enumerate(order, 1):
        r = run(f"r{i+1}p{pos}_{name}", ARMS[name])
        r.update(round=i + 1, pos=pos, arm=name); results.append(r)

def med(arm, key):
    return statistics.median([r[key] for r in results if r["arm"] == arm])

def paired(num, den, key="load_s"):
    rs = []
    for i in range(1, ROUNDS + 1):
        a = [r[key] for r in results if r["arm"] == num and r["round"] == i][0]
        b = [r[key] for r in results if r["arm"] == den and r["round"] == i][0]
        rs.append(round(a / b, 4))
    return {"rounds": rs, "median": round(statistics.median(rs), 4)}

summ = {"meta": meta, "warmup_auto": warmup,
        "medians": {a: {k: med(a, k) for k in
                        ("load_s", "repack_s", "residual_s", "wall_s", "peak_hwm_kb")}
                    for a in names},
        "repack_share_median": {a: round(statistics.median(
            [r["repack_s"] / r["load_s"] for r in results if r["arm"] == a]), 4)
            for a in names},
        "paired_load_s": {f"{a}/t1": paired(a, "t1") for a in names[1:]},
        "paired_load_s_extra": {"t4/t2": paired("t4", "t2"),
                                "t6/t4": paired("t6", "t4"),
                                "t8/t4": paired("t8", "t4"),
                                "t3/t2": paired("t3", "t2")},
        "paired_residual_s": {"t8/t1": paired("t8", "t1", "residual_s"),
                              "t4/t1": paired("t4", "t1", "residual_s")},
        "hwm_t8_minus_t1_kb": med("t8", "peak_hwm_kb") - med("t1", "peak_hwm_kb"),
        "gen_shas": sorted({r["gen_sha"] for r in results} | {warmup["gen_sha"]}),
        "loadavg1m_gt2_runs": sum(1 for r in results
                                  if float(r["load_before"][0]) > 2.0),
        "results": results}
json.dump(summ, open(os.path.join(HERE, "results.json"), "w"), indent=1)
print(json.dumps({k: summ[k] for k in
                  ("medians", "repack_share_median", "paired_load_s",
                   "paired_load_s_extra", "paired_residual_s",
                   "hwm_t8_minus_t1_kb", "gen_shas", "loadavg1m_gt2_runs")},
                 indent=1))
