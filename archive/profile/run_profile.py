#!/usr/bin/env python3
"""pp128 + gen128, taskset -c 0 [VM t1]: orig, profile x3, orig.
Per run: loadavg, cpu0 steal%, timing, checksum, prof buckets.
Summary: median bucket ms/token and % (median of per-run %), other =
phase total - sum(buckets). Decode denominator = decode_steps (127 for
gen128: first token comes from prefill), prefill = 128 tokens."""
import json, os, re, statistics, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(HERE, "ids_pp128.txt")).read().split()
assert len(IDS) == 128
CSV = ",".join(IDS)
ORDER = [("orig", "engine_repack_orig"), ("prof1", "engine_profile"),
         ("prof2", "engine_profile"), ("prof3", "engine_profile"),
         ("orig2", "engine_repack_orig")]

def stat0():
    for ln in open("/proc/stat"):
        p = ln.split()
        if p[0] == "cpu0":
            v = list(map(int, p[1:]))
            return sum(v), v[7]

def run(tag, exe):
    out = os.path.join(HERE, f"run_{tag}.txt")
    s0, l0, t0 = stat0(), open("/proc/loadavg").read().split()[:3], time.time()
    with open(out, "w") as f:
        rc = subprocess.run(["taskset", "-c", "0", os.path.join(HERE, exe),
                             MODEL, CSV, "128"],
                            stdout=f, stderr=subprocess.STDOUT).returncode
    s1 = stat0()
    text = open(out).read()
    m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) "
                  r"prefill_tok_s=([\d.]+) decode_steps=(\d+) decode_s=([\d.]+) "
                  r"decode_tok_s=([\d.]+)", text)
    r = {"tag": tag, "rc": rc, "wall_s": round(time.time() - t0, 2),
         "load_before": l0,
         "load_after": open("/proc/loadavg").read().split()[:3],
         "steal_pct_cpu0": round(100.0 * (s1[1] - s0[1]) / (s1[0] - s0[0]), 2),
         "pp_tok_s": float(m.group(3)), "pp_s": float(m.group(2)),
         "tg_tok_s": float(m.group(6)), "tg_s": float(m.group(5)),
         "decode_steps": int(m.group(4)),
         "checksum": re.search(r"checksum (\S+)", text).group(1),
         "gen": [int(x) for x in re.findall(r"^gen \d+ (\d+)$", text, re.M)],
         "prof": {f"{a}_{b}": int(ns) for a, b, ns in
                  re.findall(r"^prof ([dp]) (\S+) ns=(\d+)$", text, re.M)}}
    print(json.dumps({k: v for k, v in r.items() if k not in ("prof", "gen")}),
          flush=True)
    return r

def main():
    results = [run(tag, exe) for tag, exe in ORDER]
    profs = [r for r in results if r["prof"]]
    assert len({r["checksum"] for r in results}) == 1, "checksum mismatch"
    assert len({tuple(r["gen"]) for r in results}) == 1, "gen mismatch"
    lines = [f"checksum {results[0]['checksum']} gen_len={len(results[0]['gen'])}"
             " (identical orig+profile)"]
    for phase, total_key, denom in (("p", "pp_s", 128),
                                    ("d", "tg_s", profs[0]["decode_steps"])):
        names = sorted({k[2:] for r in profs for k in r["prof"]
                        if k.startswith(phase + "_")},
                       key=lambda n: -statistics.median(
                           [r["prof"][f"{phase}_{n}"] for r in profs]))
        lines.append(f"\n== {'prefill' if phase=='p' else 'decode'} "
                     f"(median of 3, denom={denom}) ==")
        tot_ms = statistics.median([r[total_key] * 1000 / denom for r in profs])
        lines.append(f"{'bucket':<16} {'ms/tok':>8} {'%':>6}  per-run ms/tok")
        for n in names + ["other"]:
            per = []
            for r in profs:
                s = sum(v for k, v in r["prof"].items()
                        if k.startswith(phase + "_"))
                ns = (r[total_key] * 1e9 - s) if n == "other" \
                    else r["prof"][f"{phase}_{n}"]
                per.append(ns / 1e6 / denom)
            pct = statistics.median(
                [100.0 * x / (r[total_key] * 1000 / denom)
                 for x, r in zip(per, profs)])
            lines.append(f"{n:<16} {statistics.median(per):8.3f} {pct:6.2f}  "
                         + " ".join(f"{x:.3f}" for x in per))
        lines.append(f"{'TOTAL':<16} {tot_ms:8.3f} 100.00  "
                     + " ".join(f"{r[total_key]*1000/denom:.3f}" for r in profs))
    summary = "\n".join(lines)
    print(summary)
    open(os.path.join(HERE, "summary.txt"), "w").write(summary + "\n")
    json.dump(results, open(os.path.join(HERE, "results.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
