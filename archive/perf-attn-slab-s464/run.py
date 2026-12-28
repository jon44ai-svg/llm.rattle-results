#!/usr/bin/env python3
"""s464 pp512 paired bench [VM t1]: A ship vs B kvouter vs C bq2,
taskset -c 3, 5 rounds rotation-interleaved. Verify per arm first:
Q1 Paris, pp128 gen_sha 6f9867799d6f. Hypotheses in README.md
(committed before build/run)."""
import hashlib, json, os, re, statistics, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
BINS = {k: f"/tmp/s464/engine_{v}" for k, v in
        (("A", "ship"), ("B", "kvouter"), ("C", "bq2"))}
IDS512 = open(os.path.join(HERE, "..", "archive/bench-pp512",
                           "ids_pp512.txt")).read().split()
IDS128 = open(os.path.join(HERE, "..", "engine-v19-kvauto",
                           "ids_pp128.txt")).read().split()
assert len(IDS512) == 512 and IDS512 == IDS128 * 4
CSV512, CSV128 = ",".join(IDS512), ",".join(IDS128)
ROUNDS = 5
ORDER = [["A", "B", "C"], ["B", "C", "A"], ["C", "A", "B"],
         ["A", "C", "B"], ["B", "A", "C"]]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def stat():
    d = {}
    for ln in open("/proc/stat"):
        p = ln.split()
        if p[0] in ("cpu", "cpu3"):
            v = list(map(int, p[1:]))
            d[p[0]] = {"total": sum(v), "steal": v[7]}
    return d


def loadavg():
    return open("/proc/loadavg").read().split()[:3]


def parse(text):
    m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) "
                  r"prefill_tok_s=([\d.]+) decode_steps=(\d+) "
                  r"decode_s=([\d.]+) decode_tok_s=([\d.]+)", text)
    w = re.search(r"weights mode=(\S+).*?fallback=(\d+)", text)
    rss = re.findall(r"rss stage=\S+ rss_kb=(\d+) hwm_kb=(\d+)", text)
    gen = [ln.split()[2] for ln in text.splitlines()
           if ln.startswith("gen ")]
    banner = next((ln for ln in text.splitlines()
                   if ln.startswith("v19-")), None)
    return {"pp": float(m.group(3)) if m else None,
            "tg": float(m.group(6)) if m else None,
            "prefill_tokens": int(m.group(1)) if m else None,
            "decode_steps": int(m.group(4)) if m else None,
            "mode": w.group(1) if w else None,
            "fallback": int(w.group(2)) if w else None,
            "peak_hwm_kb": max(int(h) for _, h in rss) if rss else None,
            "gen_n": len(gen),
            "gen_sha": hashlib.sha256(
                ",".join(gen).encode()).hexdigest()[:12],
            "banner": banner, "paris": "Paris" in text}


def shown(cmd):
    cmd = list(cmd)
    for csv, tag in ((CSV512, "<ids_pp512.csv>"),
                     (CSV128, "<ids_pp128.csv>")):
        if csv in cmd:
            cmd[cmd.index(csv)] = tag
    return " ".join(cmd)


def run_one(tag, cmd):
    out = os.path.join(HERE, f"run_{tag}.txt")
    full = ["taskset", "-c", "3"] + cmd
    s0, l0, t0 = stat(), loadavg(), time.time()
    with open(out, "w") as f:
        f.write("$ " + shown(full) + "\n")
        f.flush()
        rc = subprocess.run(full, stdout=f,
                            stderr=subprocess.STDOUT).returncode
    wall = time.time() - t0
    s1, l1 = stat(), loadavg()
    res = parse(open(out).read())
    for key in s0:
        label = "allcpu" if key == "cpu" else key
        dtot = s1[key]["total"] - s0[key]["total"]
        dst = s1[key]["steal"] - s0[key]["steal"]
        res[f"steal_{label}_pct"] = round(100.0 * dst / dtot, 2) \
            if dtot else None
    res.update({"tag": tag, "rc": rc, "wall_s": round(wall, 2),
                "load_before": l0, "load_after": l1,
                "cmd": shown(full),
                "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                           time.gmtime(t0))})
    print(json.dumps({k: v for k, v in res.items() if k != "cmd"}),
          flush=True)
    return res


def bench_cmd(name):
    return [BINS[name], MODEL, "--ids", CSV512, "--gen", "32",
            "--prefill", "orig-drop", "--chunk", "64"]


def main():
    meta = {"start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                       time.gmtime()),
            "rounds": ROUNDS, "model": MODEL,
            "model_sha256": sha256(MODEL),
            "bins": BINS,
            "bin_sha256": {k: sha256(v) for k, v in BINS.items()},
            "cpu_model": next((ln.split(":", 1)[1].strip()
                               for ln in open("/proc/cpuinfo")
                               if ln.startswith("model name")), None),
            "nproc": os.cpu_count(), "loadavg_start": loadavg()}
    print(json.dumps(meta), flush=True)
    verify = {}
    for name in "ABC":
        q1 = run_one(f"verify_{name}_q1",
                     [BINS[name], MODEL, "--prompt",
                      "What is the capital of France?", "--gen", "32",
                      "--prefill", "orig-drop"])
        pp = run_one(f"verify_{name}_pp128",
                     [BINS[name], MODEL, "--ids", CSV128, "--gen",
                      "128", "--prefill", "orig-drop", "--chunk", "64"])
        ok = (q1["rc"] == 0 and q1["paris"] and pp["rc"] == 0
              and pp["gen_sha"] == "6f9867799d6f"
              and pp["fallback"] == 0)
        verify[name] = {"q1": q1, "pp128": pp, "pass": ok}
        print(f"verify {name}: pass={ok} paris={q1['paris']} "
              f"pp128_sha={pp['gen_sha']}", flush=True)
    if not all(v["pass"] for v in verify.values()):
        with open(os.path.join(HERE, "results.json"), "w") as f:
            json.dump({"meta": meta, "verify": verify}, f, indent=1)
        raise SystemExit("VERIFY FAILED - bench not run")
    results = []
    for rnd in range(1, ROUNDS + 1):
        for pos, name in enumerate(ORDER[rnd - 1], 1):
            r = run_one(f"r{rnd}p{pos}_{name}", bench_cmd(name))
            r.update({"round": rnd, "pos": pos, "name": name})
            results.append(r)
    lines, summ = [], {"medians": {}, "ratios": {}}
    for name in "ABC":
        rs = sorted([r for r in results if r["name"] == name],
                    key=lambda r: r["round"])
        for metric in ("pp", "tg"):
            vals = [r[metric] for r in rs]
            med = statistics.median(vals)
            summ["medians"][f"{name}_{metric}"] = {
                "vals_by_round": vals, "median": med,
                "min": min(vals), "max": max(vals),
                "spread_pct": round(100 * (max(vals) - min(vals))
                                    / med, 1)}
            lines.append(f"[VM t1] {name} {metric}: "
                         f"vals_by_round={vals} median={med:.2f} "
                         f"range={min(vals):.2f}-{max(vals):.2f} "
                         f"spread={summ['medians'][f'{name}_{metric}']['spread_pct']}%")
    for name in "BC":
        for metric in ("pp", "tg"):
            paired = []
            for rnd in range(1, ROUNDS + 1):
                x = next(r[metric] for r in results
                         if r["name"] == name and r["round"] == rnd)
                a = next(r[metric] for r in results
                         if r["name"] == "A" and r["round"] == rnd)
                paired.append(round(x / a, 4))
            pm = statistics.median(paired)
            summ["ratios"][f"{name}/A_{metric}"] = {
                "paired_by_round": paired,
                "paired_median": round(pm, 4),
                "paired_spread_pct": round(
                    100 * (max(paired) - min(paired)) / pm, 1)}
            e = summ["ratios"][f"{name}/A_{metric}"]
            lines.append(f"[VM t1] ratio {name}/A {metric}: "
                         f"paired_by_round={paired} "
                         f"paired_median={e['paired_median']:.4f} "
                         f"paired_spread={e['paired_spread_pct']}%")
    for k in ("steal_cpu3_pct", "steal_allcpu_pct"):
        summ[k] = [r[k] for r in results]
        lines.append(f"[VM t1] {k}: {summ[k]}")
    loads = [r["load_before"][0] for r in results]
    summ["load_before_1m"] = loads
    lines.append(f"[VM t1] load_before_1m: {loads}")
    shas = sorted({r["gen_sha"] for r in results})
    summ["gen_sha_set"] = shas
    summ["fallback_set"] = sorted({r["fallback"] for r in results})
    summ["prefill_tokens_set"] = sorted(
        {r["prefill_tokens"] for r in results})
    summ["rc_set"] = sorted({r["rc"] for r in results})
    lines.append(f"[VM t1] gen_sha set: {shas} "
                 f"fallback={summ['fallback_set']} "
                 f"prefill_tokens={summ['prefill_tokens_set']} "
                 f"rc={summ['rc_set']}")
    meta["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta["loadavg_end"] = loadavg()
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump({"meta": meta, "verify": verify,
                   "results": results, "summary": summ}, f, indent=1)
    with open(os.path.join(HERE, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
