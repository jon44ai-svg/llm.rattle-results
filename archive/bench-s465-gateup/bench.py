#!/usr/bin/env python3
"""s465 paired bench [VM t1]: exactness pp128/gen128 orig-drop +
repack gen32 fallback per arm, then 7 rotation rounds pp128/gen32
orig-drop chunk64 taskset -c 3. Paired ratio per round vs ship."""
import hashlib, json, os, re, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(REPO, "engine-v19-kvauto/ids_pp128.txt")).read().split())
ARMS = ["ship", "quad", "inner"]
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 7


def run(arm, gen, mode):
    cmd = ["taskset", "-c", "3", f"/tmp/s465/engine_{arm}", MODEL,
           "--ids", IDS, "--gen", str(gen),
           "--prefill", mode, "--chunk", "64"]
    load0 = open("/proc/loadavg").read().split()[:3]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    wall = time.time() - t0
    assert p.returncode == 0, (arm, gen, mode, p.returncode,
                               p.stdout[-2000:], p.stderr[-2000:])
    m = re.search(r"prefill_tok_s=([\d.]+).*?decode_tok_s=([\d.]+)", p.stdout)
    assert m, p.stdout[-2000:]
    gen_ids = [ln.split()[2] for ln in p.stdout.splitlines()
               if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(gen_ids).encode()).hexdigest()[:12]
    rss = re.findall(r"hwm_kb=(\d+)", p.stdout)
    return dict(arm=arm, gen=gen, mode=mode, prefill=float(m.group(1)),
                decode=float(m.group(2)), sha=sha, n_gen=len(gen_ids),
                wall_s=round(wall, 2), load_before=load0,
                load_after=open("/proc/loadavg").read().split()[:3],
                peak_hwm_kb=max(map(int, rss)) if rss else None)


meta = dict(start_ist=time.strftime("%Y-%m-%dT%H:%M:%S+02:00",
                                   time.gmtime(time.time() + 7200)),
            loadavg_start=open("/proc/loadavg").read().split()[:3])
print(json.dumps(meta), flush=True)
exact = []
for arm in ARMS:
    for gen, mode in ((128, "orig-drop"), (32, "repack")):
        r = run(arm, gen, mode); exact.append(r)
        print("exact", json.dumps(r), flush=True)
results = []
for i in range(ROUNDS):
    order = ARMS[i % 3:] + ARMS[:i % 3]
    for pos, arm in enumerate(order, 1):
        r = run(arm, 32, "orig-drop")
        r.update(round=i + 1, pos=pos); results.append(r)
        print(json.dumps(r), flush=True)

lines, summ = [], {"medians": {}, "ratios": {}}
for arm in ARMS:
    rs = [r for r in results if r["arm"] == arm]
    for metric in ("prefill", "decode", "peak_hwm_kb"):
        vals = [r[metric] for r in rs]
        summ["medians"][f"{arm}_{metric}"] = {
            "vals": vals, "median": statistics.median(vals)}
        lines.append(f"[VM t1] {arm} {metric}: vals={vals} "
                     f"median={statistics.median(vals):.2f}")
for arm in ("quad", "inner"):
    for metric in ("prefill", "decode"):
        paired = [round(next(r[metric] for r in results
                             if r["arm"] == arm and r["round"] == i) /
                        next(r[metric] for r in results
                             if r["arm"] == "ship" and r["round"] == i), 4)
                  for i in range(1, ROUNDS + 1)]
        summ["ratios"][f"{arm}/ship_{metric}"] = {
            "paired": paired, "paired_median": round(statistics.median(paired), 4)}
        lines.append(f"[VM t1] ratio {arm}/ship {metric}: paired={paired} "
                     f"paired_median={statistics.median(paired):.4f}")
lines.append(f"exact: {[(r['arm'], r['gen'], r['mode'], r['sha']) for r in exact]}")
lines.append(f"bench gen_sha all: {sorted({r['sha'] for r in results})}")
lines.append(f"load_before_1m: {[r['load_before'][0] for r in results]}")
meta["end_ist"] = time.strftime("%Y-%m-%dT%H:%M:%S+02:00",
                                time.gmtime(time.time() + 7200))
meta["loadavg_end"] = open("/proc/loadavg").read().split()[:3]
summary = "\n".join(lines); print(summary)
json.dump({"meta": meta, "exact": exact, "runs": results, "summary": summ},
          open(os.path.join(HERE, "results.json"), "w"), indent=1)
open(os.path.join(HERE, "summary.txt"), "w").write(summary + "\n")
