#!/usr/bin/env python3
"""s515 ppl corpus expand [VM t1].

Scores corpus2/*.txt (8 genre-disjoint authored texts) with
shipped engine-v19-kvauto --score --kv f32|f16, raw,
teacher-forced, 4 parallel t1 processes taskset cores 0-3
(quality only, deterministic; sequential in s204, deviation
noted in README Hypotheses checked). Gettysburg anchor
first, byte-compared to s204 corpus_logs score+ppl lines.
Pooled old+new per-token dNLL reuses committed s204 logs.
Writes logs/ per run + result.txt. Binary: $ENGINE or
/tmp/s515/engine_v19kvauto (built from committed engine.rt).
"""
import hashlib
import math
import os
import re
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
MODEL = os.path.expanduser(
    "~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
ENGINE = os.environ.get("ENGINE", "/tmp/s515/engine_v19kvauto")
OLD = os.path.join(ROOT, "bench-perplexity")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def run(text, kv, core=3):
    cmd = ["taskset", "-c", str(core), ENGINE, MODEL, "--raw",
           "--prompt", text, "--score", "--kv", kv]
    out = subprocess.run(cmd, capture_output=True, text=True,
                         timeout=1800)
    assert out.returncode == 0, (kv, out.returncode,
                                 out.stdout[-1000:],
                                 out.stderr[-1000:])
    return out.stdout + out.stderr


def parse(log):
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
    assert m, log[-1000:]
    n, mean, top1 = int(m.group(1)), float(m.group(2)), \
        int(m.group(4))
    # H7: independent recompute from score lines
    assert len(rows) == n
    assert all(math.isfinite(v[1]) for v in rows.values())
    rmean = sum(v[1] for v in rows.values()) / n
    assert abs(rmean - mean) < 5e-7, (rmean, mean)
    assert sum(v[2] == v[0] for v in rows.values()) == top1
    return rows, n, mean, top1


def score_lines(log):
    return [ln for ln in log.splitlines()
            if ln.startswith(("score ", "ppl "))]


def main():
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    lines = [f"model sha256 {sha(MODEL)}",
             f"engine {ENGINE} sha256 {sha(ENGINE)}"]
    # pre-run every job in parallel (4 x t1, cores 0-3);
    # results deterministic, anchor identity checks numerics
    from concurrent.futures import ThreadPoolExecutor
    jobs = []
    anchor_text = open(os.path.join(
        OLD, "text.txt")).read().rstrip("\n")
    for kv in ("f32", "f16"):
        jobs.append((f"anchor_gettysburg_{kv}", anchor_text, kv))
    for f in sorted(os.listdir(os.path.join(HERE, "corpus2"))):
        if f.endswith(".txt"):
            t = open(os.path.join(HERE, "corpus2", f)
                     ).read().rstrip("\n")
            for kv in ("f32", "f16"):
                jobs.append((f"{os.path.splitext(f)[0]}_{kv}",
                             t, kv))
    logs = {}
    def work(i_job):
        i, (name, t, kv) = i_job
        log = run(t, kv, core=i % 4)
        open(os.path.join(HERE, "logs", name + ".txt"),
             "w").write(log)
        print("done", name, flush=True)
        return name, log
    with ThreadPoolExecutor(max_workers=4) as ex:
        for name, log in ex.map(work, enumerate(jobs)):
            logs[name] = log
    # H1 anchor
    text = anchor_text
    for kv, old in [("f32", "gettysburg_v17.txt"),
                    ("f16", "gettysburg_kvf16.txt")]:
        log = logs[f"anchor_gettysburg_{kv}"]
        open(os.path.join(HERE, "logs",
                          f"anchor_gettysburg_{kv}.txt"),
             "w").write(log)
        ref = score_lines(open(os.path.join(
            OLD, "corpus_logs", old)).read())
        ident = score_lines(log) == ref
        lines.append(f"anchor gettysburg {kv} "
                     f"identical_to_s204={ident} "
                     f"lines={len(ref)}")
        print(lines[-1], flush=True)
        assert ident
    # corpus2
    texts = [(os.path.splitext(f)[0],
              os.path.join(HERE, "corpus2", f))
             for f in sorted(os.listdir(
                 os.path.join(HERE, "corpus2")))
             if f.endswith(".txt")]
    agg = {kv: [0, 0.0, 0] for kv in ("f32", "f16")}
    dnll, agree, total = [], 0, 0
    for name, path in texts:
        text = open(path).read().rstrip("\n")
        lines.append(f"text {name} sha256 {sha(path)}")
        per = {}
        for kv in ("f32", "f16"):
            log = logs[f"{name}_{kv}"]
            per[kv] = parse(log)
            n, mean, top1 = per[kv][1:]
            agg[kv][0] += n
            agg[kv][1] += mean * n
            agg[kv][2] += top1
            print(name, kv, n, f"{mean:.6f}",
                  f"ppl={math.exp(mean):.4f}", flush=True)
        (r32, n, m32, t32), (r16, n2, m16, t16) = \
            per["f32"], per["f16"]
        assert n == n2 and set(r32) == set(r16)
        assert all(r32[p][0] == r16[p][0] for p in r32)
        dnll += [r16[p][1] - r32[p][1] for p in sorted(r32)]
        agree += sum(r32[p][2] == r16[p][2] for p in r32)
        total += n
        lines.append(
            f"{name:18s} n={n} f32 mean_nll={m32:.6f} "
            f"ppl={math.exp(m32):.4f} top1={t32}/{n} | "
            f"f16 mean_nll={m16:.6f} "
            f"ppl={math.exp(m16):.4f} top1={t16}/{n} | "
            f"delta={m16-m32:+.6f}")
    for kv in ("f32", "f16"):
        n, s, top1 = agg[kv]
        lines.append(
            f"AGGREGATE corpus2 {kv} n={n} "
            f"mean_nll={s/n:.6f} ppl={math.exp(s/n):.4f} "
            f"top1={top1}/{n} = {top1/n:.3f}")
    dmean = agg["f16"][1] / agg["f16"][0] - \
        agg["f32"][1] / agg["f32"][0]
    lines += [
        f"corpus2 delta mean_nll={dmean:+.6f} "
        f"ppl_ratio={math.exp(dmean):.4f}",
        f"corpus2 per-token dnll median="
        f"{statistics.median(dnll):+.4f} mean_abs="
        f"{statistics.mean(abs(x) for x in dnll):.4f} "
        f"max_abs={max(abs(x) for x in dnll):.4f} sd="
        f"{statistics.stdev(dnll):.4f} se_mean="
        f"{statistics.stdev(dnll)/math.sqrt(len(dnll)):.4f} "
        f"(autocorrelated: SE understates)",
        f"corpus2 frac|dnll|>0.5="
        f"{sum(abs(x) > 0.5 for x in dnll)/len(dnll):.3f} "
        f"dnll<0 {sum(x < 0 for x in dnll)} "
        f"dnll>0 {sum(x > 0 for x in dnll)}",
        f"corpus2 teacher-forced top1 agreement "
        f"{agree}/{total} = {agree/total:.3f}",
    ]
    # pooled old (s204 logs) + new
    old_dnll, old_agree, old_total = [], 0, 0
    old_agg = {k: [0, 0.0, 0] for k in ("v17", "kvf16")}
    for f in sorted(os.listdir(os.path.join(OLD,
                                            "corpus_logs"))):
        if not f.endswith("_v17.txt"):
            continue
        name = f[:-len("_v17.txt")]
        per = {}
        for label in ("v17", "kvf16"):
            log = open(os.path.join(
                OLD, "corpus_logs",
                f"{name}_{label}.txt")).read()
            per[label] = parse(log)
            n, mean, top1 = per[label][1:]
            old_agg[label][0] += n
            old_agg[label][1] += mean * n
            old_agg[label][2] += top1
        (r17, n, _, _), (r16, _, _, _) = per["v17"], per["kvf16"]
        old_dnll += [r16[p][1] - r17[p][1] for p in sorted(r17)]
        old_agree += sum(r17[p][2] == r16[p][2] for p in r17)
        old_total += n
    pool = old_dnll + dnll
    pn = old_total + total
    pf32 = (old_agg["v17"][1] + agg["f32"][1]) / pn
    pf16 = (old_agg["kvf16"][1] + agg["f16"][1]) / pn
    lines += [
        f"POOLED old+new n={pn} (old {old_total} + "
        f"new {total}) f32 mean_nll={pf32:.6f} "
        f"ppl={math.exp(pf32):.4f} top1="
        f"{old_agg['v17'][2]+agg['f32'][2]}/{pn} | "
        f"f16 mean_nll={pf16:.6f} ppl={math.exp(pf16):.4f} "
        f"top1={old_agg['kvf16'][2]+agg['f16'][2]}/{pn}",
        f"pooled delta mean_nll={pf16-pf32:+.6f} "
        f"ppl_ratio={math.exp(pf16-pf32):.4f}",
        f"pooled per-token dnll median="
        f"{statistics.median(pool):+.4f} mean_abs="
        f"{statistics.mean(abs(x) for x in pool):.4f} "
        f"max_abs={max(abs(x) for x in pool):.4f} sd="
        f"{statistics.stdev(pool):.4f} se_mean="
        f"{statistics.stdev(pool)/math.sqrt(len(pool)):.4f} "
        f"(autocorrelated: SE understates)",
        f"pooled teacher-forced top1 agreement "
        f"{old_agree+agree}/{pn} = "
        f"{(old_agree+agree)/pn:.3f}",
    ]
    out = "\n".join(lines) + "\n"
    open(os.path.join(HERE, "result.txt"), "w").write(out)
    print(out)


if __name__ == "__main__":
    sys.exit(main())
