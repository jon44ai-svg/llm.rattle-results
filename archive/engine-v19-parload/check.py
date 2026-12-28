#!/usr/bin/env python3
"""s218 gates + paired load bench for engine-v19-parload.

Gates [VM t1/t2/t4 load]: pp128/gen128 greedy gen_sha
6f9867799d6f at --load-threads 1/2/4 (store byte-identical to
serial, weights line identical modulo load_threads), Paris at
auto threads, seeded temp/top-k ids identical to fresh v17.
Bench: interleaved rotated rounds, gen1, warm cache; paired
load_s/repack_s ratio vs v19-topk serial load same round
(ratio <1 = faster). CPUs t1=3, t2=3,1, t4=3,1,2,0 per
perf-loadtime. Contention disclosed via loadavg; paired
same-round ratios are the claim, absolutes are not.
"""
import hashlib
import os
import re
import statistics
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
V17 = os.path.join(HERE, "engine_v17_ref")
TOPK = os.path.join(HERE, "engine_v19topk_ref")
V19 = os.path.join(HERE, "engine_v19parload")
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
    print(f"loadavg={os.getloadavg()} [VM t1/t2/t4 load]", flush=True)
    csv = ",".join(open(os.path.join(
        HERE, "..", "engine-v17", "ids_pp128.txt")).read().split())
    want_weights = None
    for t in (1, 2, 4):
        r = run(V19, "3,1,2,0", ["--ids", csv, "--gen", "128",
                                  "--load-threads", str(t)])
        print(f"gate pp128/gen128 load_threads={t} gen_sha={r['sha']} "
              f"weights={r['weights']}", flush=True)
        assert r["sha"] == "6f9867799d6f", r["sha"]
        assert r["weights"][0] == str(t), r["weights"]
        if want_weights is None:
            want_weights = r["weights"][1:]
        assert r["weights"][1:] == want_weights, r["weights"]
    r = run(V19, "3,1,2,0", ["--gen", "20"])
    print(f"gate paris auto-threads text={r['text']!r} "
          f"weights={r['weights']}", flush=True)
    assert "Paris" in r["text"]
    for temp, k, seed in [(0.7, 20, 42), (0.7, 40, 7), (1.0, 5, 123)]:
        args = ["--gen", "24", "--temp", str(temp), "--top-k", str(k),
                "--seed", str(seed),
                "--prompt", "Explain gravity in one sentence."]
        a = run(V17, "3", args)
        b = run(V19, "3,1", args + ["--load-threads", "2"])
        print(f"gate seeded temp={temp} k={k} seed={seed} "
              f"sha={b['sha']} ids_identical={a['gen'] == b['gen']}",
              flush=True)
        assert a["gen"] == b["gen"], (a["gen"], b["gen"])


def bench():
    variants = [("v19topk-serial", TOPK, "3", []),
                ("v19parload-t1", V19, "3", ["--load-threads", "1"]),
                ("v19parload-t2", V19, "3,1", ["--load-threads", "2"]),
                ("v19parload-t4", V19, "3,1,2,0", ["--load-threads", "4"])]
    print(f"loadavg={os.getloadavg()} rounds={ROUNDS} gen1 paris",
          flush=True)
    run(TOPK, "3", ["--gen", "1"])  # warm page cache
    rows = {name: [] for name, *_ in variants}
    for rnd in range(ROUNDS):
        order = variants[rnd % len(variants):] + variants[:rnd % len(variants)]
        for name, exe, cpus, extra in order:
            r = run(exe, cpus, ["--gen", "1"] + extra)
            rows[name].append(r)
            print(f"[round{rnd + 1} {name}] load_s={r['load_s']:.3f} "
                  f"repack_s={r['repack_s']:.3f} wall={r['wall']:.2f} "
                  f"gen_sha={r['sha']}", flush=True)
    base = rows["v19topk-serial"]
    print("\n== paired vs v19topk-serial same round (ratio <1 = faster)")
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
        print("GATES PASS", flush=True)
    if not os.environ.get("SKIP_BENCH"):
        bench()
    print("ALL GATES PASS")
