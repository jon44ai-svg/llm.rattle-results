#!/usr/bin/env python3
"""s592 paired patched/unpatched [VM t1/t2] pp128/gen128 AB/BA."""
import hashlib, os, re, statistics, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(
    HERE, "..", "archive/engine-v19-kvauto-threaded/ids_pp128.txt")
).read().split())
BIN = {m: f"/tmp/kl-fs-592-{m}/engine_threaded"
       for m in ["patched", "unpatched"]}
def run(mode, threads):
    r = subprocess.run(["taskset", "-c", "0-3", BIN[mode], MODEL,
                        "--ids", IDS, "--gen", "128",
                        "--threads", str(threads),
                        "--load-threads", "1"],
                       capture_output=True, text=True, timeout=900)
    dec = re.search(r"decode_tok_s=([\d.]+)", r.stdout)
    pp = re.search(r"prefill_tok_s=([\d.]+)", r.stdout)
    ids = [l.split()[2] for l in r.stdout.splitlines()
           if l.startswith("gen ")]
    sha = hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]
    assert r.returncode == 0 and dec, r.stdout[-400:]
    print(mode, "t", threads, "pp", pp.group(1), "dec", dec.group(1),
          "sha", sha, "loadavg", open("/proc/loadavg").read().split()[0],
          flush=True)
    return float(dec.group(1)), sha
print("loadavg", open("/proc/loadavg").read().strip(), flush=True)
for threads in [2, 1]:
    ratios = []
    for rnd in range(4):
        order = ["unpatched", "patched"] if rnd % 2 == 0 \
            else ["patched", "unpatched"]
        res = {m: run(m, threads) for m in order}
        assert res["patched"][1] == res["unpatched"][1] == "6f9867799d6f", res
        ratios.append(res["patched"][0] / res["unpatched"][0])
        print("round", threads, rnd, "ratio %.4f" % ratios[-1], flush=True)
    print(f"RESULT t{threads} paired_median={statistics.median(ratios):.4f} "
          f"range={min(ratios):.4f}-{max(ratios):.4f} "
          f"all={[round(x,4) for x in ratios]}", flush=True)
print("loadavg", open("/proc/loadavg").read().strip())
