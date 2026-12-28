#!/usr/bin/env python3
"""s520 pp256 fair bench [VM t1]: A=shipped engine-v19-kvauto,
D=engine-v19-kvauto-decode2 (both /tmp/s520/, orig-drop chunk64,
--gen 128) vs C=ggml llama-bench b13368 -p256 -n128 -t1, all
taskset -c 3, 5 rounds cyclic A,D,C/D,C,A/C,A,D. Verify both
engines Paris 1b5d1aac0789 + pp128 6f9867799d6f first.
Hypotheses in README.md (committed before build/run)."""
import hashlib, json, os, re, statistics, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
BINS = {"A": "/tmp/s520/engine_v19kvauto",
        "D": "/tmp/s520/engine_decode2"}
C_BIN = os.path.join(WS, "llm-test-vm/llama-b13368/llama-b13368/llama-bench")
IDS256 = open(os.path.join(HERE, "ids_pp256.txt")).read().split()
IDS128 = open(os.path.join(HERE, "..", "engine-v19-kvauto",
                           "ids_pp128.txt")).read().split()
assert len(IDS256) == 256 and IDS256 == IDS128 * 2
CSV256, CSV128 = ",".join(IDS256), ",".join(IDS128)
ROUNDS = 5
ORDERS = [["A", "D", "C"], ["D", "C", "A"], ["C", "A", "D"]]

CMDS = {n: [b, MODEL, "--ids", CSV256, "--gen", "128",
            "--prefill", "orig-drop", "--chunk", "64"]
        for n, b in BINS.items()}
CMDS["C"] = [C_BIN, "-m", MODEL, "-p", "256", "-n", "128",
             "-r", "1", "-t", "1", "-ngl", "0"]
VERIFY = {}
for n, b in BINS.items():
    VERIFY[f"{n}_q1"] = ([b, MODEL, "--prompt",
                          "What is the capital of France?",
                          "--gen", "32", "--prefill", "orig-drop"],
                         "1b5d1aac0789")
    VERIFY[f"{n}_pp128"] = ([b, MODEL, "--ids", CSV128, "--gen",
                             "128", "--prefill", "orig-drop",
                             "--chunk", "64"], "6f9867799d6f")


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


def parse_engine(text):
    m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) "
                  r"prefill_tok_s=([\d.]+) decode_steps=(\d+) "
                  r"decode_s=([\d.]+) decode_tok_s=([\d.]+)", text)
    w = re.search(r"weights mode=(\S+).*?fallback=(\d+).*"
                  r"repack_s=([\d.]+) load_s=([\d.]+)", text)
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
            "repack_s": float(w.group(3)) if w else None,
            "load_s": float(w.group(4)) if w else None,
            "peak_hwm_kb": max(int(h) for _, h in rss) if rss else None,
            "gen_n": len(gen),
            "gen_sha": hashlib.sha256(
                ",".join(gen).encode()).hexdigest()[:12],
            "banner": banner, "paris": "Paris" in text}


def parse_c(text):
    pp = re.search(r"\|\s*pp256\s*\|\s*([\d.]+)\s*±", text)
    tg = re.search(r"\|\s*tg128\s*\|\s*([\d.]+)\s*±", text)
    be = re.search(r"loaded CPU backend from (\S+)", text)
    bd = re.search(r"build: (\S+ \(\d+\))", text)
    return {"pp": float(pp.group(1)) if pp else None,
            "tg": float(tg.group(1)) if tg else None,
            "backend": os.path.basename(be.group(1)) if be else None,
            "build": bd.group(1) if bd else None}


def shown(cmd):
    cmd = list(cmd)
    for csv, tag in ((CSV256, "<ids_pp256.csv>"),
                     (CSV128, "<ids_pp128.csv>")):
        if csv in cmd:
            cmd[cmd.index(csv)] = tag
    return " ".join(cmd)


def run_one(tag, cmd, parse):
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


def main():
    meta = {"start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                       time.gmtime()),
            "rounds": ROUNDS, "model": MODEL,
            "model_sha256": sha256(MODEL),
            "bins": {n: {"path": b, "sha256": sha256(b),
                         "bytes": os.path.getsize(b)}
                     for n, b in BINS.items()},
            "c_bin": C_BIN, "c_sha256": sha256(C_BIN),
            "ids_pp256_sha256": sha256(os.path.join(
                HERE, "ids_pp256.txt")),
            "engine_rt_sha256": {
                "A": sha256(os.path.join(
                    HERE, "..", "engine-v19-kvauto", "engine.rt")),
                "D": sha256(os.path.join(
                    HERE, "..", "engine-v19-kvauto-decode2",
                    "engine.rt"))},
            "cpu_model": next((ln.split(":", 1)[1].strip()
                               for ln in open("/proc/cpuinfo")
                               if ln.startswith("model name")), None),
            "nproc": os.cpu_count(), "loadavg_start": loadavg()}
    print(json.dumps(meta), flush=True)
    verify = {}
    for name, (cmd, expect) in VERIFY.items():
        r = run_one(f"verify_{name}", cmd, parse_engine)
        r["expect_gen_sha"] = expect
        r["pass"] = (r["rc"] == 0 and r["gen_sha"] == expect
                     and r["fallback"] == 0
                     and (not name.endswith("_q1") or r["paris"]))
        verify[name] = r
        print(f"verify {name}: pass={r['pass']} "
              f"gen_sha={r['gen_sha']} paris={r['paris']}", flush=True)
    if not all(v["pass"] for v in verify.values()):
        with open(os.path.join(HERE, "results.json"), "w") as f:
            json.dump({"meta": meta, "verify": verify,
                       "results": [], "summary": {}}, f, indent=1)
        raise SystemExit("VERIFY FAILED - bench not run")
    results = []
    for rnd in range(1, ROUNDS + 1):
        order = ORDERS[(rnd - 1) % 3]
        for pos, name in enumerate(order, 1):
            r = run_one(f"r{rnd}p{pos}_{name}", CMDS[name],
                        parse_c if name == "C" else parse_engine)
            r.update({"round": rnd, "pos": pos, "name": name})
            results.append(r)
    lines, summ = [], {"medians": {}, "ratios": {}}
    for name in ("A", "D", "C"):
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
    for num, den in (("A", "C"), ("D", "C"), ("D", "A")):
        for metric in ("pp", "tg"):
            paired = []
            for rnd in range(1, ROUNDS + 1):
                a = next(r[metric] for r in results
                         if r["name"] == num and r["round"] == rnd)
                c = next(r[metric] for r in results
                         if r["name"] == den and r["round"] == rnd)
                paired.append(round(a / c, 4))
            med_a = summ["medians"][f"{num}_{metric}"]["median"]
            med_c = summ["medians"][f"{den}_{metric}"]["median"]
            pm = statistics.median(paired)
            key = f"{num}/{den}_{metric}"
            summ["ratios"][key] = {
                "median_ratio": round(med_a / med_c, 4),
                "paired_by_round": paired,
                "paired_median": round(pm, 4),
                "paired_spread_pct": round(
                    100 * (max(paired) - min(paired)) / pm, 1),
                "den_lead_x": round(med_c / med_a, 3)}
            e = summ["ratios"][key]
            lines.append(f"[VM t1] ratio {num}/{den} {metric}: "
                         f"median_ratio={e['median_ratio']:.4f} "
                         f"paired_by_round={paired} "
                         f"paired_median={e['paired_median']:.4f} "
                         f"paired_spread={e['paired_spread_pct']}% "
                         f"{den}_lead={e['den_lead_x']:.3f}x")
    for k in ("steal_cpu3_pct", "steal_allcpu_pct"):
        vals = [r[k] for r in results]
        summ[k] = vals
        lines.append(f"[VM t1] {k}: {vals}")
    loads = [r["load_before"][0] for r in results]
    summ["load_before_1m"] = loads
    lines.append(f"[VM t1] load_before_1m: {loads}")
    for name in ("A", "D"):
        rs = [r for r in results if r["name"] == name]
        summ[f"{name}_gen_sha_set"] = sorted({r["gen_sha"] for r in rs})
        summ[f"{name}_fallback_set"] = sorted({r["fallback"] for r in rs})
        summ[f"{name}_prefill_tokens_set"] = sorted(
            {r["prefill_tokens"] for r in rs})
        summ[f"{name}_gen_n"] = [r["gen_n"] for r in rs]
        summ[f"{name}_decode_steps"] = [r["decode_steps"] for r in rs]
        summ[f"{name}_rc_set"] = sorted({r["rc"] for r in rs})
        summ[f"{name}_banners"] = sorted({r["banner"] for r in rs})
        lines.append(f"[VM t1] {name} gen_sha set: "
                     f"{summ[f'{name}_gen_sha_set']} "
                     f"fallback={summ[f'{name}_fallback_set']} "
                     f"prefill_tokens={summ[f'{name}_prefill_tokens_set']} "
                     f"gen_n={summ[f'{name}_gen_n']} "
                     f"decode_steps={summ[f'{name}_decode_steps']} "
                     f"rc={summ[f'{name}_rc_set']} "
                     f"banners={summ[f'{name}_banners']}")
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
