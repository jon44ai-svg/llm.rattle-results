#!/usr/bin/env python3
"""s231: paired long-ctx bench, v17 f32 KV vs engine-v18-kvf16 f16 KV.

Interleaved rounds, order rotates (AB, BA, AB...); paired same-round
ratio is the claim. [VM t1] taskset -c 3, greedy, prompt =
engine-v17/ids_pp128.txt repeated to PP, --chunk 128.
PP/GEN/ROUNDS/CPU/LOGTAG env. Binaries V17_BIN/KVF16_BIN env
(default /tmp/s231/engine_v17, /tmp/s231/engine_kvf16, built fresh
from the committed engine.rt files, unproved -O3 pinned compiler).
Memory guard: waits (<=30 min) until MemAvailable exceeds the
contender's expected RSS + 250 MB, so a ctx4096 f32 run (~1.4 GB)
cannot OOM sibling agents. gen_sha differs by design once f16
rounding flips a greedy argmax; reported, not gated.
"""
import hashlib
import os
import resource
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
CONTENDERS = {
    "v17f32": os.environ.get("V17_BIN", "/tmp/s231/engine_v17"),
    "kvf16": os.environ.get("KVF16_BIN", "/tmp/s231/engine_kvf16"),
}
CPU = os.environ.get("CPU", "3")
PP = int(os.environ.get("PP", "2048"))
GEN = os.environ.get("GEN", "32")
ROUNDS = int(os.environ.get("ROUNDS", "3"))
LOGTAG = os.environ.get("LOGTAG", "")
EXTRA = {"v17f32": os.environ.get("V17_EXTRA", "").split(),
         "kvf16": os.environ.get("KVF16_EXTRA", "").split()}


def mem_available_kb():
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1])
    return 0


def expected_rss_kb(name):
    # weights+runtime ~490 MB at ctx128 (s163) + KV cap bytes:
    # f32 229376 B/tok, f16 114688 B/tok, cap = PP+GEN+16 slack.
    kv_b = 229376 if name == "v17f32" else 114688
    return 490_000 + kv_b * (PP + int(GEN) + 16) // 1024


def wait_memory(name):
    need = expected_rss_kb(name) + 250_000
    t0 = time.time()
    while mem_available_kb() < need:
        if time.time() - t0 > 1800:
            print(f"MEMGUARD timeout {name} avail={mem_available_kb()} "
                  f"need={need}", flush=True)
            return False
        print(f"memguard wait {name} avail_kb={mem_available_kb()} "
              f"need_kb={need} loadavg={os.getloadavg()}", flush=True)
        time.sleep(30)
    return True


def one(argv):
    out_path, cmd = argv[0], argv[1:]
    with open(out_path, "w") as f:
        rc = subprocess.run(cmd, stdout=f,
                            stderr=subprocess.STDOUT).returncode
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"rc={rc} rss_kb={rss}")
    return rc


def main():
    base = open(os.path.join(HERE, "..", "engine-v17",
                             "ids_pp128.txt")).read().split()
    assert PP % len(base) == 0, PP
    csv = ",".join(base * (PP // len(base)))
    names = list(CONTENDERS)
    results = {}
    print(f"loadavg_start={os.getloadavg()} cpu={CPU} pp={PP} "
          f"gen={GEN} rounds={ROUNDS} memavail_kb={mem_available_kb()} "
          f"[VM t1]", flush=True)
    for rnd in range(1, ROUNDS + 1):
        order = names if rnd % 2 == 1 else names[::-1]
        for name in order:
            if not wait_memory(name):
                print("ABORT memguard", flush=True)
                return 3
            out = os.path.join(
                HERE, f"run_pp{PP}gen{GEN}{LOGTAG}_{name}_{rnd}.txt")
            cmd = [sys.executable, os.path.abspath(__file__), "--one",
                   out, "taskset", "-c", CPU, CONTENDERS[name],
                   MODEL, "--ids", csv, "--gen", GEN,
                   "--chunk", "128"] + EXTRA[name]
            print(f"[pp{PP} round{rnd} {name}] start "
                  f"loadavg={os.getloadavg()} "
                  f"memavail_kb={mem_available_kb()}", flush=True)
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True)
            wall = time.time() - t0
            lines = open(out).read().splitlines()
            gen = [ln.split()[2] for ln in lines
                   if ln.startswith("gen ")]
            gh = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
            pp = dec = pp_s = dec_s = None
            for ln in lines:
                if ln.startswith("timing "):
                    kv = dict(p.split("=", 1) for p in ln.split()[1:]
                              if "=" in p)
                    pp = float(kv["prefill_tok_s"])
                    dec = float(kv["decode_tok_s"])
                    pp_s = float(kv["prefill_s"])
                    dec_s = float(kv["decode_s"])
            rss = int(r.stdout.strip().split("rss_kb=")[1])
            results.setdefault(name, []).append(
                (rnd, pp, dec, rss, gh, len(gen)))
            print(f"[pp{PP}gen{GEN} round{rnd} {name}] "
                  f"{r.stdout.strip()} wall_s={wall:.1f} "
                  f"gen_n={len(gen)} gen_sha={gh} pp={pp} dec={dec} "
                  f"pp_s={pp_s} dec_s={dec_s} "
                  f"loadavg_end={os.getloadavg()}", flush=True)
    print(f"loadavg_end={os.getloadavg()}")
    print("\n== summary [VM t1]: median [range], paired vs v17f32")
    for name in names:
        vs = results[name]
        base_r = {v[0]: v for v in results["v17f32"]}
        pp_r = [v[1] / base_r[v[0]][1] for v in vs]
        dec_r = [v[2] / base_r[v[0]][2] for v in vs]
        print(f"  {name}: pp {statistics.median([v[1] for v in vs]):.2f} "
              f"paired_pp median={statistics.median(pp_r):.3f} "
              f"ratios={[round(x, 3) for x in pp_r]}")
        print(f"  {name}: dec {statistics.median([v[2] for v in vs]):.2f} "
              f"[{min(v[2] for v in vs):.2f}-{max(v[2] for v in vs):.2f}] "
              f"paired_dec median={statistics.median(dec_r):.3f} "
              f"ratios={[round(x, 3) for x in dec_r]} "
              f"rss_max_kb={max(v[3] for v in vs)} "
              f"gen_sha={sorted({v[4] for v in vs})} "
              f"gen_n={sorted({v[5] for v in vs})}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        sys.exit(one(sys.argv[2:]))
    sys.exit(main())
