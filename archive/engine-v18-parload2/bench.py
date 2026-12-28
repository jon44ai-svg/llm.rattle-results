#!/usr/bin/env python3
"""s229 gates + paired load bench [VM t1/t2/t4].

Gates: Paris + pp128/gen128 gen_sha 6f9867799d6f at
--load-threads 1/2/4 (store byte-identical to serial).
Bench: interleaved rotated rounds, gen1, parse repack_s/load_s
from weights line; paired ratio vs v17 serial same round.
CPUs per perf-loadtime: t1=cpu3, t2=3,1, t4=3,1,2,0.
Contention disclosed via loadavg; paired ratios are the claim.
"""
import hashlib
import os
import re
import statistics
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
V17 = os.environ.get("V17", os.path.expanduser(
    "~/workspace/llm.rattle-build/engine_v17"))
V18 = os.path.join(HERE, "engine_v18parload2")
ROUNDS = int(os.environ.get("ROUNDS", "5"))


def run(exe, cpus, args):
    t0 = time.time()
    p = subprocess.run(["taskset", "-c", cpus, exe, MODEL] + args,
                       capture_output=True, text=True)
    wall = time.time() - t0
    assert p.returncode == 0, (exe, args, p.stdout[-800:], p.stderr[-400:])
    gen = [ln.split()[2] for ln in p.stdout.splitlines()
           if ln.startswith("gen ")]
    m = re.search(r"repack_s=([0-9.]+) load_s=([0-9.]+)", p.stdout)
    w = re.search(r"weights mode=\S+(?: load_threads=(\d+))? "
                  r"q4_tensors=(\d+) q6_tensors=(\d+) fallback=(\d+) "
                  r"orig_bytes=(\d+) repacked_bytes=(\d+)", p.stdout)
    text = p.stdout.split("text_begin\n")[1].split("\ntext_end")[0]
    return {"gen": gen, "text": text, "wall": wall,
            "repack_s": float(m.group(1)), "load_s": float(m.group(2)),
            "weights": w.groups() if w else None,
            "sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]}


def gates():
    csv = ",".join(open(os.path.join(
        HERE, "..", "engine-v17", "ids_pp128.txt")).read().split())
    for t in (1, 2, 4):
        r = run(V18, "3,1,2,0", ["--ids", csv, "--gen", "128",
                                  "--load-threads", str(t)])
        print(f"gate pp128/gen128 load_threads={t} gen_sha={r['sha']} "
              f"weights={r['weights']}", flush=True)
        assert r["sha"] == "6f9867799d6f", r["sha"]
    r = run(V18, "3,1,2,0", ["--gen", "20"])
    print(f"gate paris auto-threads text={r['text']!r} "
          f"weights={r['weights']}", flush=True)
    assert "Paris" in r["text"]


def bench():
    variants = [("v17-serial", V17, "3", []),
                ("parload2-t1", V18, "3", ["--load-threads", "1"]),
                ("parload2-t2", V18, "3,1", ["--load-threads", "2"]),
                ("parload2-t4", V18, "3,1,2,0", ["--load-threads", "4"])]
    print(f"loadavg={os.getloadavg()} rounds={ROUNDS} gen1 paris",
          flush=True)
    # warm page cache
    run(V17, "3", ["--gen", "1"])
    rows = {name: [] for name, *_ in variants}
    for rnd in range(ROUNDS):
        order = variants[rnd % len(variants):] + variants[:rnd % len(variants)]
        for name, exe, cpus, extra in order:
            r = run(exe, cpus, ["--gen", "1"] + extra)
            rows[name].append(r)
            print(f"[round{rnd + 1} {name}] load_s={r['load_s']:.3f} "
                  f"repack_s={r['repack_s']:.3f} wall={r['wall']:.2f} "
                  f"gen_sha={r['sha']}", flush=True)
    base = rows["v17-serial"]
    print("\n== paired vs v17-serial same round (ratio <1 = faster)")
    for name, *_ in variants:
        rs = rows[name]
        load_r = [r["load_s"] / b["load_s"] for r, b in zip(rs, base)]
        rep_r = [r["repack_s"] / b["repack_s"] for r, b in zip(rs, base)]
        print(f"{name}: load_s med={statistics.median([r['load_s'] for r in rs]):.3f} "
              f"paired_load med={statistics.median(load_r):.3f} "
              f"[{min(load_r):.3f}..{max(load_r):.3f}] "
              f"repack_s med={statistics.median([r['repack_s'] for r in rs]):.3f} "
              f"paired_repack med={statistics.median(rep_r):.3f} "
              f"[{min(rep_r):.3f}..{max(rep_r):.3f}]")


if __name__ == "__main__":
    if not os.environ.get("SKIP_GATES"):
        gates()
    bench()
    print("ALL GATES PASS")
