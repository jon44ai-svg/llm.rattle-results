#!/usr/bin/env python3
"""s574 paired wall bench [VM t1, taskset -c 3].

Candidate /tmp/s574/engine_ropehoist_s574 vs shipped-ref
/tmp/s574-ref/engine_v19kvauto_ref (built read-only from
../engine-v19-kvauto/engine.rt; see README method).
Interleaved ABBA pairs, median paired ratio cand/ref.
Workloads: tiny probe cap4096 (--ids 97 --gen 4095,
H3) x5 pairs; real pp128/gen32 (H4) x3 pairs.
Absolutes steal-affected under wave contention.
"""
import os, statistics, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CAND = os.environ.get("CAND", "/tmp/s574/engine_ropehoist_s574")
REF = os.environ.get("REF", "/tmp/s574-ref/engine_v19kvauto_ref")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(HERE, "ids_pp128.txt")).read().split())
sys.path.insert(0, os.path.join(ROOT, "fuzz-gguf"))
import metadata_probes as mp  # noqa: E402

def timed(binpath, args):
    t0 = time.time()
    r = subprocess.run(["taskset", "-c", "3", binpath] + args,
                       capture_output=True, text=True, timeout=1800)
    wall = time.time() - t0
    assert r.returncode == 0, (binpath, r.returncode, r.stdout[-500:],
                               r.stderr[-500:])
    return wall

def paired(label, args, pairs):
    ratios = []
    print(f"[{label}] pairs={pairs} loadavg={os.getloadavg()}", flush=True)
    for i in range(pairs):
        order = [(REF, "ref"), (CAND, "cand")] if i % 2 == 0 \
            else [(CAND, "cand"), (REF, "ref")]
        walls = {}
        for binpath, name in order:
            walls[name] = timed(binpath, args)
        ratio = walls["cand"] / walls["ref"]
        ratios.append(ratio)
        print(f"  pair{i} ref_s={walls['ref']:.3f} "
              f"cand_s={walls['cand']:.3f} ratio={ratio:.4f} "
              f"loadavg={os.getloadavg()}", flush=True)
    med = statistics.median(ratios)
    print(f"[{label}] median_paired_ratio_cand_over_ref={med:.4f} "
          f"ratios={[round(r, 4) for r in ratios]}", flush=True)
    return med

def main():
    for b in (CAND, REF):
        if not os.path.isfile(b):
            print(f"missing {b}", file=sys.stderr)
            return 2
    print(f"loadavg_start={os.getloadavg()} [VM t1]", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        tiny = os.path.join(tmp, "tiny.gguf")
        with open(tiny, "wb") as f:
            f.write(mp.build(config=dict(context=8192)))
        paired("tiny-cap4096", [tiny, "--ids", "97", "--gen", "4095"], 5)
    paired("real-pp128gen32",
           [MODEL, "--ids", IDS, "--gen", "32", "--chunk", "128"], 3)
    print(f"loadavg_end={os.getloadavg()}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
