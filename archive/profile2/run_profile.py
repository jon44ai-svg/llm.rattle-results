#!/usr/bin/env python3
"""Profile engine-v11 [VM t1, taskset -c 1]: pp128 + gen128.

Contenders interleaved, 4 rounds (control at rounds 1/3/4 start):
  ctl_orig   ../engine-v11/engine_v11 --prefill orig-drop --chunk 64
  prof_orig  ./engine_profile         --prefill orig-drop --chunk 64
  prof_rep   ./engine_profile         --chunk 128 (repack default)
Percent shares are the claim; absolutes swing with VM steal phases.
Summary also normalizes ms/token to the stated v11 medians
(pp 56 tok/s = 17.857 ms/tok, decode 30 tok/s = 33.333 ms/step;
ggml reference pp 117 = 8.547 ms/tok, tg 38 = 26.316 ms/step).
gen128 = 1 token from prefill + 127 decode steps (pos 128..254).
Logs run_<name>_<round>.txt; summary.txt + results.json written.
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
IDS = os.path.join(HERE, "..", "engine-v11", "ids_pp128.txt")
CPU = "1"
ROUNDS = 4
CONTENDERS = {
    "ctl_orig": [os.path.join(HERE, "..", "engine-v11", "engine_v11"),
                 "--prefill", "orig-drop", "--chunk", "64"],
    "prof_orig": [os.path.join(HERE, "engine_profile"),
                  "--prefill", "orig-drop", "--chunk", "64"],
    "prof_rep": [os.path.join(HERE, "engine_profile"), "--chunk", "128"],
}
PP_NORM_MS = 1000.0 / 56.0
DEC_NORM_MS = 1000.0 / 30.0

# NOTE model types (GGUF): q/k/wo/gate/up all Q4_K; attn_v and
# ffn_down are 14xQ4_K + 14xQ6_K; token_embd/logits Q6_K.
P_GROUPS = {
    "matmat_pureQ4(q,k,wo,gate,up)": ["mm_q", "mm_k", "mm_wo",
                                      "mm_gate", "mm_up"],
    "matmat_mixed(v,down)": ["mm_v", "mm_down"],
    "matmat_total": ["mm_q", "mm_k", "mm_v", "mm_wo", "mm_gate",
                     "mm_up", "mm_down"],
    "quant_repack_total": ["quant_qkv", "quant_wo", "quant_gateup",
                           "quant_down"],
    "norms_total": ["norm_attn", "norm_ffn"],
}
D_GROUPS = {
    "matvec_pureQ4(q,k,wo,gate,up)": ["mv_q", "mv_k", "mv_wo",
                                      "mv_gate", "mv_up"],
    "matvec_mixed(v,down)": ["mv_v", "mv_down"],
    "matvec_logits_Q6": ["mv_logits"],
    "matvec_total": ["mv_q", "mv_k", "mv_v", "mv_wo", "mv_gate",
                     "mv_up", "mv_down", "mv_logits"],
    "norm_quant_total": ["norm_quant_attn", "norm_quant_ffn",
                         "final_norm_quant"],
    "quant_wo_down": ["quant_wo", "quant_down"],
}


def run_one(name, rnd, csv):
    out = os.path.join(HERE, f"run_{name}_{rnd}.txt")
    exe = CONTENDERS[name]
    cmd = ["taskset", "-c", CPU, exe[0], MODEL,
           "--ids", csv, "--gen", "128"] + exe[1:]
    t0 = time.time()
    with open(out, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    wall = time.time() - t0
    lines = open(out).read().splitlines()
    rec = {"name": name, "round": rnd, "rc": rc, "wall_s": wall,
           "prof_p": {}, "prof_d": {}}
    gen = []
    for ln in lines:
        if ln.startswith("gen "):
            gen.append(ln.split()[2])
        elif ln.startswith("timing "):
            kv = dict(p.split("=", 1) for p in ln.split()[1:] if "=" in p)
            rec["pp_tok_s"] = float(kv["prefill_tok_s"])
            rec["dec_tok_s"] = float(kv["decode_tok_s"])
            rec["prefill_s"] = float(kv["prefill_s"])
            rec["decode_s"] = float(kv["decode_s"])
        elif ln.startswith("prof p "):
            _, _, bucket, ns = ln.split()
            rec["prof_p"][bucket] = int(ns.split("=")[1])
        elif ln.startswith("prof d "):
            _, _, bucket, ns = ln.split()
            rec["prof_d"][bucket] = int(ns.split("=")[1])
        elif ln.startswith("prof meta "):
            kv = dict(p.split("=", 1) for p in ln.split()[2:] if "=" in p)
            rec["meta"] = {k: int(v) for k, v in kv.items()}
        elif ln.startswith("weights "):
            rec["weights"] = ln
        elif ln.startswith("quant "):
            rec["quant_line"] = ln
    rec["gen_n"] = len(gen)
    rec["gen_sha"] = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
    if rec["prof_p"]:
        ptot = rec["meta"]["prefill_ns"]
        dtot = rec["meta"]["decode_ns"]
        rec["p_other_ns"] = ptot - sum(rec["prof_p"].values())
        rec["d_other_ns"] = dtot - sum(rec["prof_d"].values())
    print(f"[{name} r{rnd}] rc={rc} wall={wall:.1f}s "
          f"pp={rec.get('pp_tok_s')} dec={rec.get('dec_tok_s')} "
          f"gen_sha={rec['gen_sha']}")
    sys.stdout.flush()
    return rec


def table(recs, phase, groups, norm_ms, per):
    """phase 'p'|'d'; per = tokens/steps for ms normalization."""
    key = "prof_" + phase
    tot_key = "prefill_ns" if phase == "p" else "decode_ns"
    buckets = list(recs[0][key].keys()) + ["other"]
    rows = []
    for b in buckets:
        pcts, mss = [], []
        for r in recs:
            ns = r[f"{phase}_other_ns"] if b == "other" else r[key][b]
            pcts.append(100.0 * ns / r["meta"][tot_key])
            mss.append(ns / 1e6 / per)
        rows.append((b, statistics.median(pcts), min(pcts), max(pcts),
                     statistics.median(mss)))
    rows.sort(key=lambda x: -x[1])
    out = [f"  {'bucket':28s} {'%med':>7s} {'%range':>16s} "
           f"{'ms/unit raw':>11s} {'ms/unit norm':>12s}"]
    for b, pct, lo, hi, ms in rows:
        out.append(f"  {b:28s} {pct:7.2f} [{lo:6.2f}-{hi:6.2f}]   "
                   f"{ms:11.3f} {pct / 100.0 * norm_ms:12.3f}")
    for gname, members in groups.items():
        pcts = []
        for r in recs:
            ns = sum(r[key][m] for m in members)
            pcts.append(100.0 * ns / r["meta"][tot_key])
        pct = statistics.median(pcts)
        out.append(f"  = {gname:26s} {pct:7.2f} "
                   f"[{min(pcts):6.2f}-{max(pcts):6.2f}]   "
                   f"{'':11s} {pct / 100.0 * norm_ms:12.3f}")
    return "\n".join(out)


def main():
    if "--summary-only" in sys.argv:
        recs = json.load(open(os.path.join(HERE, "results.json")))
        summarize(recs)
        return
    csv = ",".join(open(IDS).read().split())
    assert len(csv.split(",")) == 128
    print(f"loadavg_start={os.getloadavg()} cpu={CPU}")
    recs = []
    for rnd in range(1, ROUNDS + 1):
        order = ["prof_orig", "prof_rep"]
        if rnd in (1, 3, 4):
            order = ["ctl_orig"] + order if rnd != 4 else order + ["ctl_orig"]
        if rnd % 2 == 0:
            order = list(reversed(order))
        for name in order:
            recs.append(run_one(name, rnd, csv))
    print(f"loadavg_end={os.getloadavg()}")
    summarize(recs)


def summarize(recs):
    shas = sorted({r["gen_sha"] for r in recs})
    lines = [f"gen_sha set={shas}  (all runs must match)",
             ]
    for name in CONTENDERS:
        rs = [r for r in recs if r["name"] == name]
        pp = [r["pp_tok_s"] for r in rs]
        dec = [r["dec_tok_s"] for r in rs]
        lines.append(
            f"{name:10s} n={len(rs)} pp median={statistics.median(pp):.2f} "
            f"[{min(pp):.2f}-{max(pp):.2f}] dec median="
            f"{statistics.median(dec):.2f} [{min(dec):.2f}-{max(dec):.2f}]")
    for name in ("prof_orig", "prof_rep"):
        rs = [r for r in recs if r["name"] == name]
        lines.append(f"\n== {name} PREFILL pp128 (ms/tok, norm to "
                     f"pp56={PP_NORM_MS:.3f} ms/tok)")
        lines.append(table(rs, "p", P_GROUPS, PP_NORM_MS, 128))
        lines.append(f"\n== {name} DECODE 127 steps pos128-254 "
                     f"(ms/step, norm to dec30={DEC_NORM_MS:.3f} ms/step)")
        lines.append(table(rs, "d", D_GROUPS, DEC_NORM_MS, 127))
        qp = [100.0 * r["meta"]["quant_prefill_ns"] / r["meta"]["prefill_ns"]
              for r in rs]
        qd = [100.0 * r["meta"]["quant_decode_ns"] / r["meta"]["decode_ns"]
              for r in rs]
        lines.append(f"  quantize_block-only subset (qstats): prefill "
                     f"{statistics.median(qp):.2f}% of prefill, decode "
                     f"{statistics.median(qd):.2f}% of decode")
    summary = "\n".join(lines) + "\n"
    print("\n" + summary)
    with open(os.path.join(HERE, "summary.txt"), "w") as f:
        f.write(summary)
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(recs, f, indent=1)


if __name__ == "__main__":
    main()
