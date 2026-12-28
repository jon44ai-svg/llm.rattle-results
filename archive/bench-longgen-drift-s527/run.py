#!/usr/bin/env python3
"""s527: 12x identical S3 arm back-to-back, fixed-ctx drift [VM t1].
Hypotheses in README.md, committed before this run."""
import hashlib, json, os, re, statistics, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
EXE = "/tmp/bench6/engine_v19kvauto"
PROMPT = "\n".join(str(i) for i in range(1, 51)) + "\n"
CMD = ["taskset", "-c", "3", EXE, MODEL, "--prefill", "repack",
       "--chunk", "64", "--raw", "--prompt", PROMPT,
       "--gen", "128", "--kv", "f16"]
N = 12

def load1():
    return float(open("/proc/loadavg").read().split()[0])

def memavail_mb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024

def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()

# start gate <=240s
t0 = time.time()
while not (load1() < 3.0 and memavail_mb() >= 700):
    if time.time() - t0 > 240:
        break
    time.sleep(5)
gate = {"waited_s": round(time.time() - t0, 1), "load1": load1(),
        "memavail_mb": memavail_mb()}
print("gate", json.dumps(gate), flush=True)

meta = {"exe_sha256": sha_file(EXE), "model_sha256": sha_file(MODEL),
        "gate": gate, "n": N}
rows = []
for i in range(N):
    rec = {"i": i, "load1_before": load1(),
           "memavail_before_mb": memavail_mb()}
    t0 = time.time()
    out = subprocess.run(CMD, capture_output=True, text=True)
    rec["wall_s"] = round(time.time() - t0, 2)
    rec["rc"] = out.returncode
    rec["load1_after"] = load1()
    with open(os.path.join(HERE, f"run_{i:02d}.txt"), "w") as f:
        f.write(out.stdout + out.stderr)
    m = re.search(r"prefill_tok_s=([\d.]+) decode_steps=(\d+) "
                  r"decode_s=([\d.]+) decode_tok_s=([\d.]+)", out.stdout)
    gen = [int(l.split()[2]) for l in out.stdout.splitlines()
           if l.startswith("gen ")]
    rec["gen_n"] = len(gen)
    rec["gen_sha"] = hashlib.sha256(
        ",".join(map(str, gen)).encode()).hexdigest()[:12]
    if m:
        rec.update(prefill_tok_s=float(m.group(1)),
                   decode_s=float(m.group(3)),
                   decode_tok_s=float(m.group(4)))
    rows.append(rec)
    print(json.dumps(rec), flush=True)

def slope_pct(vals):
    n = len(vals); xs = list(range(n))
    mx, my = statistics.mean(xs), statistics.mean(vals)
    s = sum((x - mx) * (y - my) for x, y in zip(xs, vals)) / \
        sum((x - mx) ** 2 for x in xs)
    return round(100 * s / my, 3)

dec = [r["decode_tok_s"] for r in rows]
pp = [r["prefill_tok_s"] for r in rows]
loads = [r["load1_before"] for r in rows] + [rows[-1]["load1_after"]]
summary = {
    "meta": meta, "rows": rows,
    "decode_median": round(statistics.median(dec), 2),
    "decode_first3_median": round(statistics.median(dec[:3]), 2),
    "decode_last3_median": round(statistics.median(dec[-3:]), 2),
    "decode_ratio_last3_first3": round(
        statistics.median(dec[-3:]) / statistics.median(dec[:3]), 4),
    "decode_slope_pct_per_repeat": slope_pct(dec),
    "decode_cv_pct": round(100 * statistics.pstdev(dec) /
                           statistics.mean(dec), 2),
    "prefill_ratio_last3_first3": round(
        statistics.median(pp[-3:]) / statistics.median(pp[:3]), 4),
    "prefill_slope_pct_per_repeat": slope_pct(pp),
    "load1_min": min(loads), "load1_max": max(loads),
    "load1_range": round(max(loads) - min(loads), 2),
    "all_sha_pin": all(r["gen_sha"] == "fdd7fe93de17" for r in rows),
    "all_rc0_gen128": all(r["rc"] == 0 and r["gen_n"] == 128
                          for r in rows),
    "total_wall_s": round(sum(r["wall_s"] for r in rows), 1),
}
with open(os.path.join(HERE, "results.json"), "w") as f:
    json.dump(summary, f, indent=1)
print(json.dumps({k: v for k, v in summary.items()
                  if k not in ("rows", "meta")}, indent=1))
