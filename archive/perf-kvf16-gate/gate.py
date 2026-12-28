#!/usr/bin/env python3
"""s188 KV-f16 quality gate [VM t1].

Baseline = ../engine-v18-ppl/engine_v18ppl (v17 + --score;
generation arithmetic is v17's). Candidate = ./engine_kvf16ppl
(engine-v18-kvf16 + --score, see transform.py).

1. Perplexity: bench-perplexity Gettysburg text, --raw --score,
   both binaries, per-token NLL delta stats.
2. QA agreement: 8 static prompts, greedy --gen 32 --debug,
   expected-substring pass, gen-id agreement, top1/|dlogit|
   pre-divergence (same method as engine-v18-kvf16/agree.py).

Writes ppl_v17.txt, ppl_kvf16.txt, qa.txt, summary.txt here.
Sequential, taskset -c 3 [VM t1]; timings are not a bench.
"""
import math
import os
import re
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser(
    "~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
BASE = os.path.join(HERE, "..", "engine-v18-ppl", "engine_v18ppl")
CAND = os.path.join(HERE, "engine_kvf16ppl")
TEXT = open(os.path.join(HERE, "..", "bench-perplexity",
                         "text.txt")).read().rstrip("\n")

QA = [
    ("What is the capital of France?", ["Paris"]),
    ("What is the capital of Japan?", ["Tokyo"]),
    ("What is the largest planet in the Solar System?",
     ["Jupiter"]),
    ("What is the chemical symbol for gold?", ["Au"]),
    ("What is 17 + 25?", ["42"]),
    ("Who wrote the play Hamlet?", ["Shakespeare"]),
    ("What is the difference between JavaScript and "
     "TypeScript?", ["superset"]),
    ("What is the square root of -1?", ["i"]),
]


def run(binary, args):
    cmd = ["taskset", "-c", "3", binary, MODEL] + args
    print("+", " ".join(cmd[:6]), "...", flush=True)
    out = subprocess.run(cmd, capture_output=True, text=True,
                         timeout=1800)
    assert out.returncode == 0, (cmd, out.returncode,
                                 out.stdout[-2000:],
                                 out.stderr[-2000:])
    return out.stdout + out.stderr


def parse_score(log):
    rows = {}
    for ln in log.splitlines():
        m = re.match(r"score pos=(\d+) tok=(\d+) target=(\d+) "
                     r"nll=(-?[\d.]+) top1=(\d+)", ln)
        if m:
            rows[int(m.group(1))] = (int(m.group(3)),
                                     float(m.group(4)),
                                     int(m.group(5)))
    m = re.search(r"ppl tokens_scored=(\d+) mean_nll=([\d.]+) "
                  r"ppl=([\d.]+) top1=(\d+)/(\d+)", log)
    assert m, log[-2000:]
    return rows, {"n": int(m.group(1)),
                  "mean_nll": float(m.group(2)),
                  "ppl": float(m.group(3)),
                  "top1": int(m.group(4))}


def parse_qa(log):
    gen, top, text, inside = [], {}, [], False
    for ln in log.splitlines():
        if ln.startswith("gen "):
            gen.append(int(ln.split()[2]))
        m = re.match(r"top5 pos=(\d+) (\d+):(-?[\d.]+)", ln)
        if m:
            top[int(m.group(1))] = (int(m.group(2)),
                                    float(m.group(3)))
        if ln == "text_begin":
            inside = True
        elif ln == "text_end":
            inside = False
        elif inside:
            text.append(ln)
    return gen, top, "\n".join(text).strip()


def main():
    lines = []
    logs = {}
    for label, binary in (("v17", BASE), ("kvf16", CAND)):
        log = run(binary, ["--raw", "--prompt", TEXT, "--score"])
        open(os.path.join(HERE, f"ppl_{label}.txt"), "w").write(log)
        logs[label] = parse_score(log)
    (r17, s17), (r16, s16) = logs["v17"], logs["kvf16"]
    assert set(r17) == set(r16) and s17["n"] == s16["n"]
    assert all(r17[p][0] == r16[p][0] for p in r17)
    dnll = [r16[p][1] - r17[p][1] for p in sorted(r17)]
    top1_agree = sum(r17[p][2] == r16[p][2] for p in r17)
    lines += [
        f"ppl v17   n={s17['n']} mean_nll={s17['mean_nll']:.6f} "
        f"ppl={s17['ppl']:.4f} top1={s17['top1']}/{s17['n']}",
        f"ppl kvf16 n={s16['n']} mean_nll={s16['mean_nll']:.6f} "
        f"ppl={s16['ppl']:.4f} top1={s16['top1']}/{s16['n']}",
        f"delta mean_nll={s16['mean_nll']-s17['mean_nll']:+.6f} "
        f"ppl_ratio={s16['ppl']/s17['ppl']:.4f} "
        f"per-token dnll median={statistics.median(dnll):+.4f} "
        f"mean_abs={statistics.mean(abs(d) for d in dnll):.4f} "
        f"max_abs={max(abs(d) for d in dnll):.4f}",
        f"teacher-forced top1 agreement {top1_agree}/{s17['n']} "
        f"= {top1_agree/s17['n']:.3f}",
        f"dnll sd={statistics.stdev(dnll):.4f} "
        f"se_mean={statistics.stdev(dnll)/math.sqrt(len(dnll)):.4f} "
        f"(tokens autocorrelated: SE understates) "
        f"frac|dnll|>0.5="
        f"{sum(abs(d)>0.5 for d in dnll)/len(dnll):.3f} "
        f"dnll<0 {sum(d<0 for d in dnll)} "
        f"dnll>0 {sum(d>0 for d in dnll)}",
    ]
    # Excluding cold-start first 10, same cut as s83 README.
    for label, rows in (("v17", r17), ("kvf16", r16)):
        rest = [rows[p][1] for p in sorted(rows) if p >= 10]
        lines.append(
            f"ppl_excl_first10 {label} "
            f"mean_nll={statistics.mean(rest):.6f} "
            f"ppl={math.exp(statistics.mean(rest)):.4f} "
            f"n={len(rest)}")

    qa_lines, tot = [], {"v17": 0, "kvf16": 0}
    gen_agree = gen_total = pre_agree = pre_total = 0
    dlogits = []
    for prompt, expected in QA:
        parsed = {}
        for label, binary in (("v17", BASE), ("kvf16", CAND)):
            log = run(binary, ["--prompt", prompt, "--gen", "32",
                               "--debug"])
            parsed[label] = parse_qa(log)
            ok = any(e.lower() in parsed[label][2].lower()
                     for e in expected)
            tot[label] += ok
            qa_lines.append(
                f"[{label}] {'PASS' if ok else 'FAIL'} "
                f"expect={expected} Q: {prompt}\n"
                f"  A: {parsed[label][2][:300]!r}")
        (g17, t17, _), (g16, t16, _) = parsed["v17"], parsed["kvf16"]
        div = next((i for i in range(min(len(g17), len(g16)))
                    if g17[i] != g16[i]), None)
        gen_agree += sum(a == b for a, b in zip(g17, g16))
        gen_total += min(len(g17), len(g16))
        common = sorted(set(t17) & set(t16))
        first = common[0] if common else 0
        pre = [p for p in common if div is None or p - first <= div]
        pre_agree += sum(t17[p][0] == t16[p][0] for p in pre)
        pre_total += len(pre)
        dlogits += [abs(t17[p][1] - t16[p][1]) for p in pre
                    if t17[p][0] == t16[p][0]]
        qa_lines.append(
            f"  gen agree {sum(a==b for a,b in zip(g17,g16))}/"
            f"{min(len(g17),len(g16))} first_divergence={div} "
            f"pre-div top1 {sum(t17[p][0]==t16[p][0] for p in pre)}"
            f"/{len(pre)}")
    lines += [
        f"QA expected-substring pass v17 {tot['v17']}/{len(QA)} "
        f"kvf16 {tot['kvf16']}/{len(QA)}",
        f"QA gen-id agreement {gen_agree}/{gen_total}, "
        f"pre-divergence top1 {pre_agree}/{pre_total}, "
        f"|dlogit| median={statistics.median(dlogits):.4f} "
        f"max={max(dlogits):.4f} (n={len(dlogits)})",
    ]
    open(os.path.join(HERE, "qa.txt"), "w").write(
        "\n".join(qa_lines) + "\n")
    summary = "\n".join(lines) + "\n"
    open(os.path.join(HERE, "summary.txt"), "w").write(summary)
    print(summary)


if __name__ == "__main__":
    sys.exit(main())
