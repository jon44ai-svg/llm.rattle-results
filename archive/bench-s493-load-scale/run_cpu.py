#!/usr/bin/env python3
"""s493 CPU-work addendum. Hypotheses in README.md (committed first)."""
import hashlib, json, os, re, resource, statistics, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
EXE = os.environ.get("EXE", "/tmp/s458/engine_v19kvauto")
THREADS = [1, 2, 3, 4, 6, 8]
ARMS = {f"t{t}": ["--prefill", "repack", "--chunk", "128",
                  "--load-threads", str(t)] for t in THREADS}
ROUNDS = 4

def parse(t):
    w = re.search(r"load_threads=(\d+).*?fallback=(\d+).*?repack_s=([\d.]+) load_s=([\d.]+)", t)
    rss = [int(b) for a, b in re.findall(r"rss stage=\w+ rss_kb=(\d+) hwm_kb=(\d+)", t)]
    gen = [l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
    return {"load_threads": int(w.group(1)) if w else None,
            "fallback": int(w.group(2)) if w else None,
            "repack_s": float(w.group(3)) if w else None,
            "load_s": float(w.group(4)) if w else None,
            "peak_hwm_kb": max(rss, default=None),
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "gen_n": len(gen)}

def run(tag, arm):
    cmd = [EXE, MODEL, "--ids", "151644", "--gen", "1"] + ARMS[arm]
    out = os.path.join(HERE, f"cpu_{tag}.txt")
    l0 = open("/proc/loadavg").read().split()[:3]
    u0 = resource.getrusage(resource.RUSAGE_CHILDREN); t0 = time.time()
    with open(out, "w") as f:
        f.write("$ " + " ".join(cmd) + "\n"); f.flush()
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    u1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    r = parse(open(out).read())
    user = u1.ru_utime - u0.ru_utime; sys_ = u1.ru_stime - u0.ru_stime
    r.update(tag=tag, arm=arm, rc=rc, wall_s=round(time.time() - t0, 3),
             user_s=round(user, 3), sys_s=round(sys_, 3),
             cpu_s=round(user + sys_, 3),
             sys_share=round(sys_ / (user + sys_), 4) if user + sys_ else None,
             load_before=l0)
    print(json.dumps(r), flush=True)
    return r

names = list(reversed(list(ARMS)))  # reverse rotation vs session 1
results = []
for i in range(ROUNDS):
    order = names[i:] + names[:i]
    for pos, name in enumerate(order, 1):
        r = run(f"r{i+1}p{pos}_{name}", name)
        r.update(round=i + 1, pos=pos); results.append(r)

def med(arm, key):
    return statistics.median([r[key] for r in results if r["arm"] == arm])

def paired(num, den, key):
    rs = []
    for i in range(1, ROUNDS + 1):
        a = [r[key] for r in results if r["arm"] == num and r["round"] == i][0]
        b = [r[key] for r in results if r["arm"] == den and r["round"] == i][0]
        rs.append(round(a / b, 4))
    return {"rounds": rs, "median": round(statistics.median(rs), 4)}

summ = {"medians": {a: {k: med(a, k) for k in
                        ("load_s", "repack_s", "wall_s", "user_s", "sys_s",
                         "cpu_s", "sys_share", "peak_hwm_kb")} for a in ARMS},
        "paired_cpu_s": {f"{a}/t1": paired(a, "t1", "cpu_s") for a in list(ARMS)[1:]},
        "paired_load_s": {f"{a}/t1": paired(a, "t1", "load_s") for a in list(ARMS)[1:]},
        "paired_load_s_extra": {"t4/t2": paired("t4", "t2", "load_s"),
                                "t6/t4": paired("t6", "t4", "load_s"),
                                "t8/t4": paired("t8", "t4", "load_s")},
        "gen_shas": sorted({r["gen_sha"] for r in results}),
        "results": results}
json.dump(summ, open(os.path.join(HERE, "results_cpu.json"), "w"), indent=1)
print(json.dumps({k: summ[k] for k in
                  ("medians", "paired_cpu_s", "paired_load_s",
                   "paired_load_s_extra", "gen_shas")}, indent=1))
