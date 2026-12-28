#!/usr/bin/env python3
"""s521 pp1024 fair interleaved bench [VM t1]: A=engine-v19-kvauto
orig-drop chunk64 (/tmp/s521/engine_v19kvauto) vs C=ggml llama-bench
b13368 -p1024 -n32 -t1, both taskset -c 3, 5 rounds alternating order.
Verify first: Q1 Paris gen_sha 1b5d1aac0789, pp128 gen_sha
6f9867799d6f. Hypotheses in README.md (committed before run)."""
import hashlib, json, os, re, statistics, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
A_BIN = "/tmp/s521/engine_v19kvauto"
C_BIN = os.path.join(WS, "llm-test-vm/llama-b13368/llama-b13368/llama-bench")
IDS1024 = open(os.path.join(HERE, "ids_pp1024.txt")).read().split()
IDS128 = open(os.path.join(HERE, "..", "engine-v19-kvauto",
                           "ids_pp128.txt")).read().split()
assert len(IDS1024) == 1024 and IDS1024 == IDS128 * 8
CSV1024, CSV128 = ",".join(IDS1024), ",".join(IDS128)
ROUNDS = 5

CMDS = {
    "A": [A_BIN, MODEL, "--ids", CSV1024, "--gen", "32",
          "--prefill", "orig-drop", "--chunk", "64"],
    "C": [C_BIN, "-m", MODEL, "-p", "1024", "-n", "32", "-r", "1",
          "-t", "1", "-ngl", "0"],
}
VERIFY = {
    "q1": ([A_BIN, MODEL, "--prompt", "What is the capital of France?",
            "--gen", "32", "--prefill", "orig-drop"], "1b5d1aac0789"),
    "pp128": ([A_BIN, MODEL, "--ids", CSV128, "--gen", "128",
               "--prefill", "orig-drop", "--chunk", "64"],
              "6f9867799d6f"),
}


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


def parse_a(text):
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
            "banner": banner,
            "paris": "Paris" in text}


def parse_c(text):
    pp = re.search(r"\|\s*pp1024\s*\|\s*([\d.]+)\s*±", text)
    tg = re.search(r"\|\s*tg32\s*\|\s*([\d.]+)\s*±", text)
    be = re.search(r"loaded CPU backend from (\S+)", text)
    bd = re.search(r"build: (\S+ \(\d+\))", text)
    return {"pp": float(pp.group(1)) if pp else None,
            "tg": float(tg.group(1)) if tg else None,
            "backend": os.path.basename(be.group(1)) if be else None,
            "build": bd.group(1) if bd else None}


def shown(cmd):
    cmd = list(cmd)
    for csv, tag in ((CSV1024, "<ids_pp1024.csv>"),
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
        p = subprocess.Popen(full, stdout=f,
                             stderr=subprocess.STDOUT)
        _, status, ru = os.wait4(p.pid, 0)
        rc = os.waitstatus_to_exitcode(status)
        p.returncode = rc
        peak_rss_kb = ru.ru_maxrss
    wall = time.time() - t0
    s1, l1 = stat(), loadavg()
    res = parse(open(out).read())
    for key in s0:
        label = "allcpu" if key == "cpu" else key
        dtot = s1[key]["total"] - s0[key]["total"]
        dst = s1[key]["steal"] - s0[key]["steal"]
        res[f"steal_{label}_pct"] = round(100.0 * dst / dtot, 2) \
            if dtot else None
    res.update({"tag": tag, "rc": rc, "peak_rss_kb": peak_rss_kb, "wall_s": round(wall, 2),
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
            "a_bin": A_BIN, "a_sha256": sha256(A_BIN),
            "c_bin": C_BIN, "c_sha256": sha256(C_BIN),
            "ids_pp1024_sha256": sha256(os.path.join(HERE,
                                                    "ids_pp1024.txt")),
            "cpu_model": next((ln.split(":", 1)[1].strip()
                               for ln in open("/proc/cpuinfo")
                               if ln.startswith("model name")), None),
            "nproc": os.cpu_count(), "loadavg_start": loadavg()}
    print(json.dumps(meta), flush=True)
    verify = {}
    for name, (cmd, expect) in VERIFY.items():
        r = run_one(f"verify_{name}", cmd, parse_a)
        r["expect_gen_sha"] = expect
        r["pass"] = (r["rc"] == 0 and r["gen_sha"] == expect
                     and r["fallback"] == 0
                     and (name != "q1" or r["paris"]))
        verify[name] = r
        print(f"verify {name}: pass={r['pass']} "
              f"gen_sha={r['gen_sha']} paris={r['paris']}", flush=True)
    if not all(v["pass"] for v in verify.values()):
        raise SystemExit("VERIFY FAILED - bench not run")
    results = []
    for rnd in range(1, ROUNDS + 1):
        order = ["A", "C"] if rnd % 2 == 1 else ["C", "A"]
        for pos, name in enumerate(order, 1):
            r = run_one(f"r{rnd}p{pos}_{name}", CMDS[name],
                        parse_a if name == "A" else parse_c)
            r.update({"round": rnd, "pos": pos, "name": name})
            results.append(r)
    lines, summ = [], {"medians": {}, "ratios": {}}
    for name in ("A", "C"):
        rs = sorted([r for r in results if r["name"] == name],
                    key=lambda r: r["round"])
        for metric in ("pp", "tg"):
            vals = [r[metric] for r in rs]
            if any(v is None for v in vals):
                summ["medians"][f"{name}_{metric}"] = {
                    "vals_by_round": vals, "median": None,
                    "incomplete": True}
                lines.append(f"[VM t1] {name} {metric}: INCOMPLETE "
                             f"vals_by_round={vals}")
                continue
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
    for metric in ("pp", "tg"):
        if any(r[metric] is None for r in results):
            summ["ratios"][f"A/C_{metric}"] = {"incomplete": True}
            lines.append(f"[VM t1] ratio A/C {metric}: INCOMPLETE")
            continue
        paired = []
        for rnd in range(1, ROUNDS + 1):
            a = next(r[metric] for r in results
                     if r["name"] == "A" and r["round"] == rnd)
            c = next(r[metric] for r in results
                     if r["name"] == "C" and r["round"] == rnd)
            paired.append(round(a / c, 4))
        med_a = summ["medians"][f"A_{metric}"]["median"]
        med_c = summ["medians"][f"C_{metric}"]["median"]
        pm = statistics.median(paired)
        summ["ratios"][f"A/C_{metric}"] = {
            "median_ratio": round(med_a / med_c, 4),
            "paired_by_round": paired,
            "paired_median": round(pm, 4),
            "paired_spread_pct": round(
                100 * (max(paired) - min(paired)) / pm, 1),
            "c_lead_x": round(med_c / med_a, 3)}
        e = summ["ratios"][f"A/C_{metric}"]
        lines.append(f"[VM t1] ratio A/C {metric}: "
                     f"median_ratio={e['median_ratio']:.4f} "
                     f"paired_by_round={paired} "
                     f"paired_median={e['paired_median']:.4f} "
                     f"paired_spread={e['paired_spread_pct']}% "
                     f"C_lead={e['c_lead_x']:.3f}x")
    rss = {}
    for name in ("A", "C"):
        vals = [r["peak_rss_kb"] for r in sorted(
            [r for r in results if r["name"] == name],
            key=lambda r: r["round"])]
        rss[name] = {"vals_by_round_kb": vals,
                     "median_kb": statistics.median(vals),
                     "median_mib": round(statistics.median(vals)/1024, 1)}
        lines.append(f"[VM t1] {name} peak_rss_kb: vals={vals} "
                     f"median={rss[name]['median_mib']} MiB")
    rss["A/C_median_ratio"] = round(
        rss["A"]["median_kb"]/rss["C"]["median_kb"], 4)
    rss["gate_A_le_1.50x_C"] = rss["A/C_median_ratio"] <= 1.50
    a_hwm = [r["peak_hwm_kb"] for r in results if r["name"] == "A"]
    rss["a_self_hwm_kb"] = a_hwm
    rss["a_ru_vs_hwm_pct"] = [round(100*(r["peak_rss_kb"]/r["peak_hwm_kb"]-1),2)
                              for r in results if r["name"] == "A"]
    lines.append(f"[VM t1] RSS A/C median ratio={rss['A/C_median_ratio']} "
                 f"gate<=1.50 pass={rss['gate_A_le_1.50x_C']} "
                 f"A self_hwm_kb={a_hwm} ru_vs_hwm_pct={rss['a_ru_vs_hwm_pct']}")
    summ["rss"] = rss
    for k in ("steal_cpu3_pct", "steal_allcpu_pct"):
        vals = [r[k] for r in results]
        summ[k] = vals
        lines.append(f"[VM t1] {k}: {vals}")
    loads = [r["load_before"][0] for r in results]
    summ["load_before_1m"] = loads
    lines.append(f"[VM t1] load_before_1m: {loads}")
    shas = sorted({r["gen_sha"] for r in results if r["name"] == "A"})
    summ["a_gen_sha_set"] = shas
    summ["a_fallback_set"] = sorted({str(r["fallback"]) for r in results
                                     if r["name"] == "A"})
    summ["a_prefill_tokens_set"] = sorted(
        {str(r["prefill_tokens"]) for r in results if r["name"] == "A"})
    summ["a_gen_n"] = [r["gen_n"] for r in results if r["name"] == "A"]
    summ["a_decode_steps"] = [r["decode_steps"] for r in results
                              if r["name"] == "A"]
    lines.append(f"[VM t1] A gen_sha set: {shas} "
                 f"fallback={summ['a_fallback_set']} "
                 f"prefill_tokens={summ['a_prefill_tokens_set']} "
                 f"gen_n={summ['a_gen_n']} "
                 f"decode_steps={summ['a_decode_steps']}")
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
