#!/usr/bin/env python3
"""Fair interleaved bench: engine-v12 vs ggml [VM t1], engine-threaded2
vs ggml [VM t2] (2026-12-27), adapted from ../bench-fair3/run.py.

Sections (argv: verify|t1|t2|all, default all; ROUNDS env, default 5):
  verify: Q1 prompt gen32 orig-drop+repack (expect gen_sha 1b5d1aac0789,
          ids 785,6722,315,9625,374,3070,59604,334,13,151645) and
          pp128 gen128 --attn w --debug orig+rep (expect checksum
          -1477719662488382.5000000000, gen_sha dec864eb86fb) -- v12 README values.
  t1: ggml / v12orig / v12rep, taskset -c 1 (same CPU as bench-fair3),
      Latin-square order cycling per round.
  t2: ggml -t 2 / threaded2 orig / threaded2 rep, taskset -c 1,3,
      same order scheme. Never compare t2 engine to t1 ggml.
Configs: ggml llama-bench b13368 -p 128 -n 128 -r 1 -t <T> -ngl 0;
  orig = --prefill orig-drop --chunk 64; rep = --chunk 128 (default
  repack); threaded2 adds --threads 2 --spin 1000 --min-bytes 1500000
  (its defaults, explicit). Same model file all runs.
Per run: wall, loadavg before/after, /proc/stat steal delta for pinned
cpu(s) + all-cpu (steal% of elapsed jiffies). Raw logs
run_<section>_r<round>p<pos>_<name>.txt (verify: run_verify_<name>.txt);
results.json (meta+verify+runs+summary), summary.txt.
Engine bench gen_sha must be 6f9867799d6f (v11/v12/threaded2 value);
mismatches are flagged in results, not hidden.
Note: llama-bench tg128 is depth-0 (ctx ~0-127); engine decode is
127 steps at ctx 128-254 after pp128 -- engine decode handicapped.
"""
import hashlib, json, os, re, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(WS, "llm-rattle-tier0/engine-v12/ids_pp128.txt")).read().split()
assert len(IDS) == 128, len(IDS)
CSV = ",".join(IDS)
V12 = os.path.join(WS, "llm-rattle-tier0/engine-v12/engine_v12")
THR = os.path.join(WS, "llm-rattle-tier0/engine-threaded2/engine_threaded2")
BENCH = os.path.join(WS, "tools/llama.cpp-prebuilt/llama-b13368/llama-bench")
ROUNDS = int(os.environ.get("ROUNDS", "5"))
EXPECT_BENCH_SHA = "6f9867799d6f"
Q1 = "What is the capital of France?"

SECTIONS = {
    "t1": {"cpus": "1", "threads": 1, "cmds": {
        "ggml": [BENCH, "-m", MODEL, "-p", "128", "-n", "128", "-r", "1",
                 "-t", "1", "-ngl", "0"],
        "v12orig": [V12, MODEL, "--ids", CSV, "--gen", "128",
                    "--prefill", "orig-drop", "--chunk", "64"],
        "v12rep": [V12, MODEL, "--ids", CSV, "--gen", "128", "--chunk", "128"],
    }},
    "t2": {"cpus": "1,3", "threads": 2, "cmds": {
        "ggml": [BENCH, "-m", MODEL, "-p", "128", "-n", "128", "-r", "1",
                 "-t", "2", "-ngl", "0"],
        "thr2orig": [THR, MODEL, "--ids", CSV, "--gen", "128",
                     "--prefill", "orig-drop", "--chunk", "64",
                     "--threads", "2", "--spin", "1000",
                     "--min-bytes", "1500000"],
        "thr2rep": [THR, MODEL, "--ids", CSV, "--gen", "128", "--chunk", "128",
                    "--threads", "2", "--spin", "1000",
                    "--min-bytes", "1500000"],
    }},
}
VERIFY = {
    "q1orig": [V12, MODEL, "--prompt", Q1, "--gen", "32",
               "--prefill", "orig-drop"],
    "q1rep": [V12, MODEL, "--prompt", Q1, "--gen", "32"],
    "pp128worig": [V12, MODEL, "--ids", CSV, "--gen", "128",
                   "--prefill", "orig-drop", "--chunk", "64",
                   "--attn", "w", "--debug"],
    "pp128wrep": [V12, MODEL, "--ids", CSV, "--gen", "128",
                  "--chunk", "128", "--attn", "w", "--debug"],
}
EXPECT_VERIFY = {  # v12 README known values
    "q1orig": {"gen_sha": "1b5d1aac0789"},
    "q1rep": {"gen_sha": "1b5d1aac0789"},
    "pp128worig": {"gen_sha": "dec864eb86fb",
                   "checksum": "-1477719662488382.5000000000"},
    "pp128wrep": {"gen_sha": "dec864eb86fb",
                  "checksum": "-1477719662488382.5000000000"},
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def stat(cpus):
    d = {}
    want = {"cpu"} | {"cpu" + c for c in cpus}
    for ln in open("/proc/stat"):
        p = ln.split()
        if p[0] in want:
            v = list(map(int, p[1:]))
            d[p[0]] = {"total": sum(v), "steal": v[7]}
    return d


def loadavg():
    return open("/proc/loadavg").read().split()[:3]


def parse_engine(text):
    m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) prefill_tok_s=([\d.]+) "
                  r"decode_steps=(\d+) decode_s=([\d.]+) decode_tok_s=([\d.]+)", text)
    w = re.search(r"weights mode=(\S+).*?fallback=(\d+).*repack_s=([\d.]+) load_s=([\d.]+)", text)
    rss = re.findall(r"rss stage=\S+ rss_kb=(\d+) hwm_kb=(\d+)", text)
    gen = [ln.split()[2] for ln in text.splitlines() if ln.startswith("gen ")]
    ck = re.search(r"^checksum (\S+)", text, re.M)
    pool = re.findall(r"^pool .*$", text, re.M)
    return {"pp": float(m.group(3)) if m else None,
            "tg": float(m.group(6)) if m else None,
            "pp_s": float(m.group(2)) if m else None,
            "tg_s": float(m.group(5)) if m else None,
            "prefill_tokens": int(m.group(1)) if m else None,
            "decode_steps": int(m.group(4)) if m else None,
            "mode": w.group(1) if w else None,
            "fallback": int(w.group(2)) if w else None,
            "repack_s": float(w.group(3)) if w else None,
            "load_s": float(w.group(4)) if w else None,
            "peak_hwm_kb": max(int(h) for _, h in rss) if rss else None,
            "gen_n": len(gen), "gen_ids": ",".join(gen),
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "checksum": ck.group(1) if ck else None,
            "pool_lines": pool}


def parse_ggml(text):
    pp = re.search(r"\|\s*pp128\s*\|\s*([\d.]+)\s*±", text)
    tg = re.search(r"\|\s*tg128\s*\|\s*([\d.]+)\s*±", text)
    be = re.search(r"loaded CPU backend from (\S+)", text)
    bd = re.search(r"build: (\S+ \(\d+\))", text)
    return {"pp": float(pp.group(1)) if pp else None,
            "tg": float(tg.group(1)) if tg else None,
            "backend": os.path.basename(be.group(1)) if be else None,
            "build": bd.group(1) if bd else None}


def shown(cmd):
    cmd = list(cmd)
    if CSV in cmd:
        cmd[cmd.index(CSV)] = "<ids_pp128.csv>"
    return " ".join(cmd)


def run_one(tag, cmd, cpus, parse):
    out = os.path.join(HERE, f"run_{tag}.txt")
    full = ["taskset", "-c", cpus] + cmd
    s0, l0, t0 = stat(cpus.split(",")), loadavg(), time.time()
    with open(out, "w") as f:
        f.write("$ " + shown(full) + "\n")
        f.flush()
        rc = subprocess.run(full, stdout=f, stderr=subprocess.STDOUT).returncode
    wall = time.time() - t0
    s1, l1 = stat(cpus.split(",")), loadavg()
    res = parse(open(out).read())
    for key in s0:
        label = "allcpu" if key == "cpu" else key
        dtot = s1[key]["total"] - s0[key]["total"]
        dsteal = s1[key]["steal"] - s0[key]["steal"]
        res[f"steal_{label}_pct"] = round(100.0 * dsteal / dtot, 2) if dtot else None
        res[f"steal_{label}_jiffies"] = dsteal
        res[f"total_{label}_jiffies"] = dtot
    res.update({"tag": tag, "rc": rc, "wall_s": round(wall, 2),
                "load_before": l0, "load_after": l1, "cpus": cpus,
                "cmd": shown(full),
                "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0))})
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("gen_ids", "pool_lines", "cmd")}), flush=True)
    return res


def orders(names, rounds):
    base = [names, names[1:] + names[:1], names[2:] + names[:2]]
    return [base[i % 3] for i in range(rounds)]


def summarize(results):
    lines, summ = [], {}
    for sec, cfg in SECTIONS.items():
        rs_sec = [r for r in results if r["section"] == sec]
        if not rs_sec:
            continue
        names = list(cfg["cmds"])
        med = {}
        summ[sec] = {"medians": {}, "ratios": {}}
        for name in names:
            rs = sorted([r for r in rs_sec if r["name"] == name],
                        key=lambda r: r["round"])
            med[name] = {}
            for metric in ("pp", "tg"):
                vals = [r[metric] for r in rs]
                med[name][metric] = statistics.median(vals)
                summ[sec]["medians"][f"{name}_{metric}"] = {
                    "vals_by_round": vals, "median": med[name][metric],
                    "best": max(vals), "min": min(vals),
                    "spread_pct": round(100 * (max(vals) - min(vals))
                                        / med[name][metric], 1)}
                lines.append(f"[{sec}] {name} {metric}: vals_by_round={vals} "
                             f"median={med[name][metric]:.2f} best={max(vals):.2f} "
                             f"min={min(vals):.2f} "
                             f"spread={summ[sec]['medians'][f'{name}_{metric}']['spread_pct']}%")
        for name in names[1:]:
            for metric in ("pp", "tg"):
                paired = []
                for rnd in sorted({r["round"] for r in rs_sec}):
                    a = next(r[metric] for r in rs_sec
                             if r["name"] == name and r["round"] == rnd)
                    b = next(r[metric] for r in rs_sec
                             if r["name"] == "ggml" and r["round"] == rnd)
                    paired.append(round(a / b, 4))
                entry = {"median_ratio": round(med[name][metric] / med["ggml"][metric], 4),
                         "paired_by_round": paired,
                         "paired_median": round(statistics.median(paired), 4),
                         "ggml_lead_x": round(med["ggml"][metric] / med[name][metric], 3)}
                summ[sec]["ratios"][f"{name}/ggml_{metric}"] = entry
                lines.append(f"[{sec}] ratio {name}/ggml {metric}: "
                             f"median_ratio={entry['median_ratio']:.4f} "
                             f"paired_by_round={paired} "
                             f"paired_median={entry['paired_median']:.4f} "
                             f"ggml_lead_x={entry['ggml_lead_x']:.3f}")
        for metric in ("pp", "tg"):
            r_ = med[names[1]][metric] / med[names[2]][metric]
            summ[sec]["ratios"][f"{names[1]}/{names[2]}_{metric}"] = round(r_, 4)
            lines.append(f"[{sec}] ratio {names[1]}/{names[2]} {metric}: "
                         f"median_ratio={r_:.4f}")
        steal_keys = [k for k in rs_sec[0] if k.startswith("steal_")
                      and k.endswith("_pct")]
        for k in steal_keys:
            vals = [r[k] for r in rs_sec]
            summ[sec][k] = vals
            lines.append(f"[{sec}] {k}: {vals}")
        loads = [r["load_before"][0] for r in rs_sec]
        summ[sec]["load_before_1m"] = loads
        lines.append(f"[{sec}] load_before_1m: {loads}")
        shas = sorted({r["gen_sha"] for r in rs_sec if "gen_sha" in r})
        summ[sec]["engine_gen_sha_set"] = shas
        lines.append(f"[{sec}] engine gen_sha set: {shas} "
                     f"(expect [{EXPECT_BENCH_SHA}])")
    return lines, summ


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    meta = {"start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "rounds": ROUNDS, "which": which,
            "model": MODEL, "model_sha256": sha256(MODEL),
            "engine_v12_sha256": sha256(V12),
            "engine_threaded2_sha256": sha256(THR),
            "llama_bench": BENCH,
            "cpu_model": next((ln.split(":", 1)[1].strip()
                               for ln in open("/proc/cpuinfo")
                               if ln.startswith("model name")), None),
            "nproc": os.cpu_count(), "loadavg_start": loadavg()}
    print(json.dumps(meta), flush=True)
    verify, results = [], []
    if which in ("all", "verify"):
        for name, cmd in VERIFY.items():
            r = run_one(f"verify_{name}", cmd, "1", parse_engine)
            r["name"] = name
            exp = EXPECT_VERIFY[name]
            r["expect"] = exp
            r["verify_pass"] = (r["rc"] == 0 and r["gen_sha"] == exp["gen_sha"]
                                and ("checksum" not in exp
                                     or r["checksum"] == exp["checksum"]))
            print(f"verify {name}: pass={r['verify_pass']} "
                  f"gen_sha={r['gen_sha']} checksum={r['checksum']}", flush=True)
            verify.append(r)
    for sec, cfg in SECTIONS.items():
        if which not in ("all", sec):
            continue
        names = list(cfg["cmds"])
        for i, order in enumerate(orders(names, ROUNDS), 1):
            for pos, name in enumerate(order, 1):
                parse = parse_ggml if name == "ggml" else parse_engine
                r = run_one(f"{sec}_r{i}p{pos}_{name}", cfg["cmds"][name],
                            cfg["cpus"], parse)
                r.update({"section": sec, "name": name, "round": i,
                          "pos": pos, "threads": cfg["threads"]})
                if name != "ggml" and r["gen_sha"] != EXPECT_BENCH_SHA:
                    print(f"WARN gen_sha mismatch {r['tag']}: {r['gen_sha']}",
                          flush=True)
                results.append(r)
    meta["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta["loadavg_end"] = loadavg()
    lines, summ = summarize(results)
    summary = "\n".join(lines)
    print(summary, flush=True)
    print(f"end {meta['end_utc']} loadavg={meta['loadavg_end']}", flush=True)
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump({"meta": meta, "verify": verify, "runs": results,
                   "summary": summ}, f, indent=1)
    open(os.path.join(HERE, "summary.txt"), "w").write(summary + "\n")


if __name__ == "__main__":
    main()
