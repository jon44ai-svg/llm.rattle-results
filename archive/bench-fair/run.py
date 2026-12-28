#!/usr/bin/env python3
"""Fair interleaved bench [VM t1] + prebuilt [VM t4].

3 rounds, Latin-square order so each engine occupies each position once:
  R1: prebuilt, engine-repack, source
  R2: engine-repack, source, prebuilt
  R3: source, prebuilt, engine-repack
Then prebuilt t4 x2.
t1 runs pinned taskset -c 0; t4 taskset -c 0-3.
Per run: wall time, loadavg before/after, /proc/stat cpu0+all steal jiffies
delta (steal% of elapsed jiffies on cpu0 for t1; all-cpu for t4).
Raw logs saved next to this script; summary printed + summary.txt.
"""
import os, re, subprocess, sys, time, statistics, json

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.expanduser(
    "~/workspace/llm-rattle-tier0/engine-repack/ids_pp128.txt")).read().split()
assert len(IDS) == 128, len(IDS)
CSV = ",".join(IDS)

CMDS = {
    "prebuilt": ["taskset", "-c", "0",
                 os.path.expanduser("~/workspace/tools/llama.cpp-prebuilt/llama-b13368/llama-bench"),
                 "-m", MODEL, "-p", "128", "-n", "128", "-r", "1", "-t", "1", "-ngl", "0"],
    "source": ["taskset", "-c", "0",
               os.path.expanduser("~/workspace/llama.cpp/build-perf/bin/llama-bench"),
               "-m", MODEL, "-p", "128", "-n", "128", "-r", "1", "-t", "1", "-ngl", "0"],
    "engine": ["taskset", "-c", "0",
               os.path.expanduser("~/workspace/llm-rattle-tier0/engine-repack/engine_repack"),
               MODEL, CSV, "128"],
    "prebuilt_t4": ["taskset", "-c", "0-3",
                    os.path.expanduser("~/workspace/tools/llama.cpp-prebuilt/llama-b13368/llama-bench"),
                    "-m", MODEL, "-p", "128", "-n", "128", "-r", "1", "-t", "4", "-ngl", "0"],
}
ORDER = [["prebuilt", "engine", "source"],
         ["engine", "source", "prebuilt"],
         ["source", "prebuilt", "engine"]]

def stat():
    d = {}
    for ln in open("/proc/stat"):
        p = ln.split()
        if p[0] in ("cpu", "cpu0"):
            v = list(map(int, p[1:]))
            d[p[0]] = {"total": sum(v), "steal": v[7]}  # user nice sys idle iowait irq softirq steal
    return d

def loadavg():
    return open("/proc/loadavg").read().split()[:3]

def parse(name, text):
    if name == "engine":
        m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) prefill_tok_s=([\d.]+) "
                      r"decode_steps=(\d+) decode_s=([\d.]+) decode_tok_s=([\d.]+)", text)
        c = re.search(r"checksum (\S+)", text)
        r = re.search(r"repack_s=([\d.]+) load_plus_repack_s=([\d.]+)", text)
        return {"pp": float(m.group(3)), "tg": float(m.group(6)),
                "pp_s": float(m.group(2)), "tg_s": float(m.group(5)),
                "decode_steps": int(m.group(4)),
                "checksum": c.group(1) if c else None,
                "repack_s": float(r.group(1)) if r else None,
                "load_plus_repack_s": float(r.group(2)) if r else None}
    pp = re.search(r"\|\s*pp128\s*\|\s*([\d.]+)\s*±", text)
    tg = re.search(r"\|\s*tg128\s*\|\s*([\d.]+)\s*±", text)
    return {"pp": float(pp.group(1)), "tg": float(tg.group(1))}

def run(name, tag):
    cmd = CMDS[name]
    out = os.path.join(HERE, f"run_{tag}.txt")
    s0, l0, t0 = stat(), loadavg(), time.time()
    with open(out, "w") as f:
        f.write("$ " + " ".join(cmd if name != "engine" else cmd[:4] + ["<ids_pp128.csv>", "128"]) + "\n")
        f.flush()
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    wall = time.time() - t0
    s1, l1 = stat(), loadavg()
    text = open(out).read()
    res = parse(name, text)
    key = "cpu" if name.endswith("_t4") else "cpu0"
    dtot = s1[key]["total"] - s0[key]["total"]
    dsteal = s1[key]["steal"] - s0[key]["steal"]
    res.update({"name": name, "tag": tag, "rc": rc, "wall_s": round(wall, 2),
                "load_before": l0, "load_after": l1,
                "steal_jiffies": dsteal, "total_jiffies": dtot,
                "steal_pct": round(100.0 * dsteal / dtot, 2) if dtot else None,
                "steal_scope": key,
                "start": time.strftime("%H:%M:%S", time.localtime(t0))})
    print(json.dumps(res), flush=True)
    return res

def main():
    print(f"start {time.strftime('%Y-%m-%d %H:%M:%S %Z')} loadavg={loadavg()}", flush=True)
    results = []
    for i, order in enumerate(ORDER, 1):
        for pos, name in enumerate(order, 1):
            results.append(run(name, f"r{i}p{pos}_{name}"))
    for i in (1, 2):
        results.append(run("prebuilt_t4", f"t4_{i}_prebuilt"))
    print(f"end {time.strftime('%Y-%m-%d %H:%M:%S %Z')} loadavg={loadavg()}", flush=True)
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    lines = []
    for name in ("prebuilt", "engine", "source", "prebuilt_t4"):
        rs = [r for r in results if r["name"] == name]
        for metric in ("pp", "tg"):
            vals = [r[metric] for r in rs]
            lines.append(f"{name} {metric}: vals={vals} median={statistics.median(vals):.2f} "
                         f"best={max(vals):.2f} min={min(vals):.2f}")
    summary = "\n".join(lines)
    print(summary)
    open(os.path.join(HERE, "summary.txt"), "w").write(summary + "\n")

if __name__ == "__main__":
    main()
