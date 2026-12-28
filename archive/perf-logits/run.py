#!/usr/bin/env python3
"""perf-logits runs [VM t1, taskset -c $CPU default 2].

Primary (engine-v12 prompts, qkx2 = ggml quantize_row_q4_K_ref):
  Q1 Paris gen32 x2, pp128 gen128 x3 (agreement pooled from run1
  of each; bench medians pooled over all 5).
Variants (pp128 x1): qkx1, minmax requantizers.
Supplementary agreement (qkx2 x1 each, gen24): 4 factual prompts.
Each run: load + stream-requant token_embd Q6->Q4 r64-nib,
generate with Q6 (trajectory = v12), capture final-norm hn at
every logits site, agreement vs Q6 r32-i8, interleaved paired
matvec bench (12 rounds x 32 states, AB/BA).
Logs run_<name>.txt; summary to stdout; results.json written.
"""
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
EXE = os.path.join(HERE, "engine_logits")
CPU = os.environ.get("CPU", "2")
PP128 = ",".join(
    open(os.path.join(HERE, "..", "engine-v12", "ids_pp128.txt"))
    .read().split())

SUPP = [
    ("supp_japan", "What is the capital of Japan?"),
    ("supp_water", "What is the chemical formula for water?"),
    ("supp_planet", "What is the largest planet in our solar system?"),
    ("supp_hamlet", "Who wrote the play Hamlet?"),
]


def runs():
    q1 = ["--prompt", "What is the capital of France?", "--gen", "32"]
    pp = ["--ids", PP128, "--gen", "128"]
    out = [
        ("pp128_qkx2_1", pp, "primary"),
        ("q1_qkx2_1", q1, "primary"),
        ("pp128_qkx2_2", pp, "primary"),
        ("q1_qkx2_2", q1, "primary"),
        ("pp128_qkx2_3", pp, "primary"),
        ("pp128_qkx1_1", pp + ["--logits-quant", "qkx1"], "variant"),
        ("pp128_minmax_1", pp + ["--logits-quant", "minmax"], "variant"),
    ]
    for name, prompt in SUPP:
        out.append((name, ["--prompt", prompt, "--gen", "24"], "supp"))
    return out


def parse_kv(line):
    kv = {}
    for part in line.split()[2:]:
        if "=" in part:
            k, v = part.split("=", 1)
            try:
                kv[k] = float(v)
            except ValueError:
                kv[k] = v
    return kv


def parse_log(path):
    r = {"disagree": []}
    gen = []
    for ln in open(path):
        ln = ln.strip()
        if ln.startswith("gen "):
            gen.append(ln.split()[2])
        elif ln.startswith("leval requant"):
            r["requant"] = parse_kv(ln)
        elif ln.startswith("leval verify"):
            r["verify_max_abs_diff"] = float(ln.split("=")[1])
        elif ln.startswith("leval summary"):
            r["summary"] = parse_kv(ln)
        elif ln.startswith("leval disagree"):
            r["disagree"].append(parse_kv(ln))
        elif ln.startswith("lebench summary"):
            r["bench"] = parse_kv(ln)
        elif ln.startswith("timing "):
            r["timing"] = parse_kv("x y " + ln[len("timing "):])
        elif ln.startswith("rss stage=end"):
            r["rss_end_kb"] = int(ln.split("rss_kb=")[1].split()[0])
            r["hwm_kb"] = int(ln.split("hwm_kb=")[1].split()[0])
    r["gen_ids"] = [int(g) for g in gen]
    r["gen_sha"] = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
    return r


def pool_agreement(items):
    """items: list of summary dicts (disjoint cap sets)."""
    caps = sum(s["caps"] for s in items)
    agree = sum(s["argmax_agree"] for s in items)
    return {
        "caps": caps,
        "argmax_agree": agree,
        "argmax_agree_frac": agree / caps,
        "top5_overlap_mean": sum(s["sum_overlap"] for s in items) / caps,
        "rank_mean": sum(s["sum_rank"] for s in items) / caps,
        "rank_max": max(s["rank_max"] for s in items),
        "kl_mean": sum(s["sum_kl"] for s in items) / caps,
        "nll6_mean": sum(s["sum_nll6"] for s in items) / caps,
        "nll4_mean": sum(s["sum_nll4"] for s in items) / caps,
        "nll_diff_mean": (sum(s["sum_nll4"] for s in items)
                          - sum(s["sum_nll6"] for s in items)) / caps,
        "logit_rms_diff_pooled": (sum(s["sum_mse"] for s in items)
                                  / caps) ** 0.5,
        "max_abs_diff": max(s["max_abs_diff"] for s in items),
    }


def main():
    print(f"loadavg_start={os.getloadavg()} cpu={CPU}")
    results = {}
    for name, args, group in runs():
        out = os.path.join(HERE, f"run_{name}.txt")
        cmd = ["taskset", "-c", CPU, EXE, MODEL] + args + ["--logits-eval"]
        t0 = time.time()
        with open(out, "w") as f:
            rc = subprocess.run(cmd, stdout=f,
                                stderr=subprocess.STDOUT).returncode
        wall = time.time() - t0
        r = parse_log(out)
        r["group"] = group
        r["rc"] = rc
        r["wall_s"] = round(wall, 1)
        results[name] = r
        s, b, q = r["summary"], r["bench"], r["requant"]
        print(f"[{name}] rc={rc} wall_s={wall:.1f} gen_sha={r['gen_sha']} "
              f"caps={int(s['caps'])} agree={int(s['argmax_agree'])}/"
              f"{int(s['caps'])} kl_mean={s['kl_mean']:.6f} "
              f"nll_diff={s['nll_diff_mean']:+.5f} "
              f"requant_ms={q['total_ms']:.0f} "
              f"wrel_rms={q['weight_rel_rms']:.5f} "
              f"q6_ms={b['q6_ms_median']:.3f} q4_ms={b['q4_ms_median']:.3f} "
              f"ratio={b['ratio_median']:.4f}")
        sys.stdout.flush()
    print(f"loadavg_end={os.getloadavg()}")

    primary = pool_agreement([results["q1_qkx2_1"]["summary"],
                              results["pp128_qkx2_1"]["summary"]])
    supp = pool_agreement([results[n]["summary"] for n, _ in SUPP])
    main_bench = [results[n]["bench"] for n in
                  ("pp128_qkx2_1", "q1_qkx2_1", "pp128_qkx2_2",
                   "q1_qkx2_2", "pp128_qkx2_3")]
    bench_pool = {
        "q6_ms_median_of_medians": statistics.median(
            b["q6_ms_median"] for b in main_bench),
        "q4_ms_median_of_medians": statistics.median(
            b["q4_ms_median"] for b in main_bench),
        "ratio_median_of_medians": statistics.median(
            b["ratio_median"] for b in main_bench),
        "ratio_range": [min(b["ratio_median"] for b in main_bench),
                        max(b["ratio_median"] for b in main_bench)],
        "q6_ms_best": min(b["q6_ms_best"] for b in main_bench),
        "q4_ms_best": min(b["q4_ms_best"] for b in main_bench),
    }
    agg = {"primary_agreement": primary, "supp_agreement": supp,
           "primary_bench": bench_pool}
    print("\n== primary agreement (Q1+pp128, qkx2, run1 each)")
    for k, v in primary.items():
        print(f"  {k}={v}")
    print("== supplementary agreement (4 prompts, qkx2)")
    for k, v in supp.items():
        print(f"  {k}={v}")
    print("== primary bench (5 runs, median of per-run medians)")
    for k, v in bench_pool.items():
        print(f"  {k}={v}")
    for name in ("pp128_qkx1_1", "pp128_minmax_1"):
        s, q = results[name]["summary"], results[name]["requant"]
        print(f"== variant {name}: requant_ms={q['total_ms']:.0f} "
              f"wrel_rms={q['weight_rel_rms']:.5f} "
              f"agree={int(s['argmax_agree'])}/{int(s['caps'])} "
              f"kl_mean={s['kl_mean']:.6f} "
              f"nll_diff={s['nll_diff_mean']:+.5f} "
              f"rms={s['logit_rms_diff_mean']:.4f}")
    json.dump({"runs": results, "agg": agg},
              open(os.path.join(HERE, "results.json"), "w"), indent=1)
    print("wrote results.json")


if __name__ == "__main__":
    main()
