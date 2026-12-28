#!/usr/bin/env python3
"""s452 bench-loadmode: kvauto orig-drop vs repack RSS+speed [VM t1].
Hypotheses pre-registered in README.md (committed before runs)."""
import hashlib, json, os, re, statistics, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(HERE, "..", "engine-v19-kvauto", "ids_pp128.txt")).read().split()
assert len(IDS) == 128
CSV = ",".join(IDS)
EXE = os.environ.get("EXE", "/tmp/s452/engine_v19kvauto")
ARMS = {"A_orig64": ["--prefill", "orig-drop", "--chunk", "64"],
        "B_rep128": ["--prefill", "repack", "--chunk", "128"],
        "C_rep64": ["--prefill", "repack", "--chunk", "64"]}

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()

def parse(t):
    m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) prefill_tok_s=([\d.]+) "
                  r"decode_steps=(\d+) decode_s=([\d.]+) decode_tok_s=([\d.]+)", t)
    w = re.search(r"weights mode=(\S+) load_threads=(\d+).*?fallback=(\d+) orig_bytes=(\d+) "
                  r"repacked_bytes=(\d+) fallback_bytes=(\d+) arena_bytes=(\d+) "
                  r"resident_bytes=(\d+) repack_s=([\d.]+) load_s=([\d.]+)", t)
    rss = {s: (int(a), int(b)) for s, a, b in
           re.findall(r"rss stage=(\w+) rss_kb=(\d+) hwm_kb=(\d+)", t)}
    gen = [l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
    return {"pp": float(m.group(3)) if m else None,
            "tg": float(m.group(6)) if m else None,
            "mode": w.group(1) if w else None,
            "load_threads": int(w.group(2)) if w else None,
            "fallback": int(w.group(3)) if w else None,
            "arena_bytes": int(w.group(7)) if w else None,
            "resident_bytes": int(w.group(8)) if w else None,
            "repack_s": float(w.group(9)) if w else None,
            "load_s": float(w.group(10)) if w else None,
            "rss": {k: {"rss_kb": v[0], "hwm_kb": v[1]} for k, v in rss.items()},
            "peak_hwm_kb": max((v[1] for v in rss.values()), default=None),
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "gen_n": len(gen)}

def run(tag, arm, gen):
    cmd = [EXE, MODEL, "--ids", CSV, "--gen", str(gen)] + ARMS[arm]
    out = os.path.join(HERE, f"run_{tag}.txt")
    l0 = open("/proc/loadavg").read().split()[:3]; t0 = time.time()
    with open(out, "w") as f:
        f.write("$ taskset -c 3 " + " ".join("<ids>" if c == CSV else c for c in cmd) + "\n")
        f.flush()
        rc = subprocess.run(["taskset", "-c", "3"] + cmd, stdout=f,
                            stderr=subprocess.STDOUT).returncode
    r = parse(open(out).read())
    r.update(tag=tag, arm=arm, gen=gen, rc=rc, wall_s=round(time.time() - t0, 2),
             load_before=l0, load_after=open("/proc/loadavg").read().split()[:3],
             start_ist=time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(t0 + 7200)))
    print(json.dumps(r), flush=True)
    return r

meta = {"start_ist": time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200)),
        "git_head": subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"],
                                   capture_output=True, text=True).stdout.strip(),
        "model_sha256": sha(MODEL), "exe": EXE, "exe_sha256": sha(EXE),
        "loadavg_start": open("/proc/loadavg").read().split()[:3]}
print(json.dumps(meta), flush=True)
names = list(ARMS)
results = []
for i in range(5):
    order = names[i % 3:] + names[:i % 3]
    for pos, name in enumerate(order, 1):
        r = run(f"t1_r{i+1}p{pos}_{name}", name, 128)
        r.update(round=i + 1, pos=pos); results.append(r)
gen32 = [run("t1_gen32_B_rep128", "B_rep128", 32),
         run("t1_gen32_A_orig64", "A_orig64", 32)]

lines, summ = [], {"medians": {}, "paired": {}}
def med(arm, key, rs=results):
    return statistics.median([r[key] for r in rs if r["arm"] == arm])
for arm in names:
    for metric in ("pp", "tg", "peak_hwm_kb", "load_s", "repack_s", "wall_s"):
        vals = [r[metric] for r in results if r["arm"] == arm]
        summ["medians"][f"{arm}_{metric}"] = {"vals": vals, "median": med(arm, metric)}
        lines.append(f"[VM t1] {arm} {metric}: vals={vals} median={med(arm, metric)}")
for num, den in [("A_orig64", "B_rep128"), ("C_rep64", "B_rep128"), ("A_orig64", "C_rep64")]:
    for metric in ("pp", "tg", "peak_hwm_kb", "load_s"):
        paired = [round(next(r[metric] for r in results if r["arm"] == num and r["round"] == i) /
                        next(r[metric] for r in results if r["arm"] == den and r["round"] == i), 4)
                  for i in range(1, 6)]
        e = {"paired": paired, "paired_median": round(statistics.median(paired), 4)}
        summ["paired"][f"{num}/{den}_{metric}"] = e
        lines.append(f"[VM t1] ratio {num}/{den} {metric}: paired={paired} paired_median={e['paired_median']}")
diffs = [next(r["peak_hwm_kb"] for r in results if r["arm"] == "A_orig64" and r["round"] == i) -
         next(r["peak_hwm_kb"] for r in results if r["arm"] == "B_rep128" and r["round"] == i)
         for i in range(1, 6)]
lines.append(f"[VM t1] peak_hwm A-B diff KiB: paired={diffs} median={statistics.median(diffs)}")
lines.append(f"gen_sha gen128: {sorted({r['gen_sha'] for r in results})} "
             f"gen32: {[(r['arm'], r['gen_sha'], r['peak_hwm_kb']) for r in gen32]}")
lines.append(f"A after_prefill rss_kb med={statistics.median([r['rss']['after_prefill']['rss_kb'] for r in results if r['arm']=='A_orig64'])} "
             f"B end rss_kb med={statistics.median([r['rss']['end']['rss_kb'] for r in results if r['arm']=='B_rep128'])}")
lines.append(f"load_before_1m: {[r['load_before'][0] for r in results]}")
meta["end_ist"] = time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200))
meta["loadavg_end"] = open("/proc/loadavg").read().split()[:3]
summary = "\n".join(lines); print(summary)
json.dump({"meta": meta, "runs": results, "gen32": gen32, "summary": summ},
          open(os.path.join(HERE, "results.json"), "w"), indent=1)
open(os.path.join(HERE, "summary.txt"), "w").write(summary + "\n")
