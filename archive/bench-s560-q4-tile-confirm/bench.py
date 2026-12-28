#!/usr/bin/env python3
"""s560 paired sweep [VM t1]: exactness pp128/gen128, then Latin-square
interleaved pp128/gen32 rounds, taskset -c 3, orig-drop chunk64.
Paired ratio per round vs n4 same round; median+range."""
import hashlib, json, os, re, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(REPO, "engine-v17/ids_pp128.txt")).read().split())
TILES = [4, 8, 16]
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 7
PIN = "6f9867799d6f"


def run(r, gen):
    cmd = ["taskset", "-c", "3", f"/tmp/s560/engine_n{r}", MODEL,
           "--ids", IDS, "--gen", str(gen),
           "--prefill", "orig-drop", "--chunk", "64"]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    wall = time.time() - t0
    assert p.returncode == 0, (r, p.returncode, p.stdout[-2000:], p.stderr[-2000:])
    m = re.search(r"prefill_tok_s=([\d.]+).*?decode_tok_s=([\d.]+)", p.stdout)
    assert m, p.stdout[-2000:]
    gen_ids = [ln.split()[2] for ln in p.stdout.splitlines() if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(gen_ids).encode()).hexdigest()[:12]
    return dict(tile=r, prefill=float(m.group(1)), decode=float(m.group(2)),
                sha=sha, n_gen=len(gen_ids), wall_s=round(wall, 2))


print(f"loadavg={os.getloadavg()} rounds={ROUNDS} [VM t1] taskset -c 3", flush=True)
exact = {}
for r in TILES:
    e = run(r, 128)
    exact[r] = e
    print(f"exact n{r} gen_sha={e['sha']} pin={PIN} match={e['sha']==PIN} "
          f"prefill={e['prefill']} decode={e['decode']} wall={e['wall_s']}", flush=True)

for r in TILES:  # warmup, discarded
    w = run(r, 32)
    print(f"warmup n{r} prefill={w['prefill']} decode={w['decode']}", flush=True)

rows = []
for rnd in range(1, ROUNDS + 1):
    order = TILES[rnd % 3:] + TILES[:rnd % 3]
    for r in order:
        res = run(r, 32)
        res["round"] = rnd
        rows.append(res)
        print(f"r{rnd} n{r} prefill={res['prefill']} decode={res['decode']} "
              f"sha32={res['sha']} wall={res['wall_s']} load={os.getloadavg()[0]:.2f}",
              flush=True)

summary = {"exact": exact, "rows": rows, "loadavg_end": os.getloadavg()}
for metric in ("prefill", "decode"):
    for r in TILES:
        vals = [x[metric] for x in rows if x["tile"] == r]
        summary[f"{metric}_n{r}"] = dict(median=statistics.median(vals),
                                         min=min(vals), max=max(vals), vals=vals)
    for r in (8, 16):
        paired = []
        for rnd in range(1, ROUNDS + 1):
            base = [x[metric] for x in rows if x["round"] == rnd and x["tile"] == 4][0]
            cand = [x[metric] for x in rows if x["round"] == rnd and x["tile"] == r][0]
            paired.append(round(cand / base, 4))
        summary[f"{metric}_paired_n{r}_vs_n4"] = dict(
            median=round(statistics.median(paired), 4),
            min=min(paired), max=max(paired), vals=paired)
    paired168 = []
    for rnd in range(1, ROUNDS + 1):
        a = [x[metric] for x in rows if x["round"] == rnd and x["tile"] == 8][0]
        b = [x[metric] for x in rows if x["round"] == rnd and x["tile"] == 16][0]
        paired168.append(round(b / a, 4))
    summary[f"{metric}_paired_n16_vs_n8"] = dict(
        median=round(statistics.median(paired168), 4),
        min=min(paired168), max=max(paired168), vals=paired168)

print(json.dumps(summary, indent=1))
with open(os.path.join(HERE, "results.json"), "w") as f:
    json.dump(summary, f, indent=1)
ok = all(exact[r]["sha"] == PIN for r in TILES)
print(f"EXACT_ALL={ok}")
sys.exit(0 if ok else 1)
