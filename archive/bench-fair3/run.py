#!/usr/bin/env python3
"""Fair interleaved bench v11 vs ggml prebuilt [VM t1] (2026-12-27).

3 contenders x 3 rounds, Latin-square order (each in each position once):
  R1: ggml, v11orig, v11rep
  R2: v11orig, v11rep, ggml
  R3: v11rep, ggml, v11orig
All pinned taskset -c 1, t1 (per task; same CPU as engine-v11's own bench).
  ggml:    llama-bench b13368 -p 128 -n 128 -r 1 -t 1 -ngl 0
  v11orig: engine_v11 --ids <ids_pp128.csv> --gen 128 --prefill orig-drop --chunk 64
  v11rep:  engine_v11 --ids <ids_pp128.csv> --gen 128 --chunk 128  (default repack)
v11 configs are exactly engine-v11/bench.py's v11orig/v11rep.
Same model file all runs. Per run: wall, loadavg before/after,
/proc/stat cpu1 + all-cpu steal delta (steal% of elapsed jiffies).
Raw logs run_r<round>p<pos>_<name>.txt; results.json; summary.txt.
Engine gen_sha must be 6f9867799d6f (v11 bench value).
"""
import hashlib, json, os, re, statistics, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.expanduser(
    "~/workspace/llm-rattle-tier0/engine-v11/ids_pp128.txt")).read().split()
assert len(IDS) == 128, len(IDS)
CSV = ",".join(IDS)
CPU = "1"
ENGINE = os.path.expanduser("~/workspace/llm-rattle-tier0/engine-v11/engine_v11")

CMDS = {
    "ggml": ["taskset", "-c", CPU,
             os.path.expanduser("~/workspace/tools/llama.cpp-prebuilt/llama-b13368/llama-bench"),
             "-m", MODEL, "-p", "128", "-n", "128", "-r", "1", "-t", "1", "-ngl", "0"],
    "v11orig": ["taskset", "-c", CPU, ENGINE, MODEL,
                "--ids", CSV, "--gen", "128", "--prefill", "orig-drop", "--chunk", "64"],
    "v11rep": ["taskset", "-c", CPU, ENGINE, MODEL,
               "--ids", CSV, "--gen", "128", "--chunk", "128"],
}
ORDER = [["ggml", "v11orig", "v11rep"],
         ["v11orig", "v11rep", "ggml"],
         ["v11rep", "ggml", "v11orig"]]


def stat():
    d = {}
    for ln in open("/proc/stat"):
        p = ln.split()
        if p[0] in ("cpu", "cpu" + CPU):
            v = list(map(int, p[1:]))
            d[p[0]] = {"total": sum(v), "steal": v[7]}
    return d


def loadavg():
    return open("/proc/loadavg").read().split()[:3]


def parse(name, text):
    if name.startswith("v11"):
        m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) prefill_tok_s=([\d.]+) "
                      r"decode_steps=(\d+) decode_s=([\d.]+) decode_tok_s=([\d.]+)", text)
        w = re.search(r"weights mode=(\S+).*repack_s=([\d.]+) load_s=([\d.]+)", text)
        rss = re.findall(r"rss stage=\S+ rss_kb=(\d+) hwm_kb=(\d+)", text)
        gen = [ln.split()[2] for ln in text.splitlines() if ln.startswith("gen ")]
        return {"pp": float(m.group(3)), "tg": float(m.group(6)),
                "pp_s": float(m.group(2)), "tg_s": float(m.group(5)),
                "decode_steps": int(m.group(4)),
                "mode": w.group(1) if w else None,
                "repack_s": float(w.group(2)) if w else None,
                "load_s": float(w.group(3)) if w else None,
                "peak_hwm_kb": max(int(h) for _, h in rss) if rss else None,
                "gen_n": len(gen),
                "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]}
    pp = re.search(r"\|\s*pp128\s*\|\s*([\d.]+)\s*±", text)
    tg = re.search(r"\|\s*tg128\s*\|\s*([\d.]+)\s*±", text)
    be = re.search(r"loaded CPU backend from (\S+)", text)
    bd = re.search(r"build: (\S+ \(\d+\))", text)
    return {"pp": float(pp.group(1)), "tg": float(tg.group(1)),
            "backend": os.path.basename(be.group(1)) if be else None,
            "build": bd.group(1) if bd else None}


def shown_cmd(name):
    cmd = list(CMDS[name])
    if name.startswith("v11"):
        cmd[cmd.index(CSV)] = "<ids_pp128.csv>"
    return " ".join(cmd)


def run(name, rnd, pos):
    tag = f"r{rnd}p{pos}_{name}"
    out = os.path.join(HERE, f"run_{tag}.txt")
    s0, l0, t0 = stat(), loadavg(), time.time()
    with open(out, "w") as f:
        f.write("$ " + shown_cmd(name) + "\n")
        f.flush()
        rc = subprocess.run(CMDS[name], stdout=f, stderr=subprocess.STDOUT).returncode
    wall = time.time() - t0
    s1, l1 = stat(), loadavg()
    res = parse(name, open(out).read())
    for key, label in (("cpu" + CPU, "cpu1"), ("cpu", "allcpu")):
        dtot = s1[key]["total"] - s0[key]["total"]
        dsteal = s1[key]["steal"] - s0[key]["steal"]
        res[f"steal_{label}_pct"] = round(100.0 * dsteal / dtot, 2) if dtot else None
        res[f"steal_{label}_jiffies"] = dsteal
        res[f"total_{label}_jiffies"] = dtot
    res.update({"name": name, "round": rnd, "pos": pos, "tag": tag, "rc": rc,
                "wall_s": round(wall, 2), "load_before": l0, "load_after": l1,
                "start": time.strftime("%H:%M:%S", time.localtime(t0))})
    print(json.dumps(res), flush=True)
    return res


def main():
    print(f"start {time.strftime('%Y-%m-%d %H:%M:%S %Z')} loadavg={loadavg()}", flush=True)
    results = []
    for i, order in enumerate(ORDER, 1):
        for pos, name in enumerate(order, 1):
            results.append(run(name, i, pos))
    print(f"end {time.strftime('%Y-%m-%d %H:%M:%S %Z')} loadavg={loadavg()}", flush=True)
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    lines, med = [], {}
    for name in ("ggml", "v11orig", "v11rep"):
        rs = sorted([r for r in results if r["name"] == name], key=lambda r: r["round"])
        med[name] = {}
        for metric in ("pp", "tg"):
            vals = [r[metric] for r in rs]
            med[name][metric] = statistics.median(vals)
            lines.append(f"{name} {metric}: vals_by_round={vals} "
                         f"median={med[name][metric]:.2f} best={max(vals):.2f} min={min(vals):.2f}")
    for name in ("v11orig", "v11rep"):
        for metric in ("pp", "tg"):
            paired = []
            for rnd in (1, 2, 3):
                a = next(r[metric] for r in results if r["name"] == name and r["round"] == rnd)
                b = next(r[metric] for r in results if r["name"] == "ggml" and r["round"] == rnd)
                paired.append(round(a / b, 4))
            lines.append(f"ratio {name}/ggml {metric}: median_ratio={med[name][metric]/med['ggml'][metric]:.4f} "
                         f"paired_by_round={paired} paired_median={statistics.median(paired):.4f} "
                         f"ggml_lead_x={med['ggml'][metric]/med[name][metric]:.3f}")
    for metric in ("pp", "tg"):
        lines.append(f"ratio v11orig/v11rep {metric}: "
                     f"median_ratio={med['v11orig'][metric]/med['v11rep'][metric]:.4f}")
    lines.append(f"steal_cpu1_pct: {[r['steal_cpu1_pct'] for r in results]}")
    lines.append(f"load_before_1m: {[r['load_before'][0] for r in results]}")
    summary = "\n".join(lines)
    print(summary)
    open(os.path.join(HERE, "summary.txt"), "w").write(summary + "\n")


if __name__ == "__main__":
    main()
