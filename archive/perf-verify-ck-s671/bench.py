#!/usr/bin/env python3
"""s671 c(k) bench [VM t1]: prompt pp128+T (T=k+1), verify chunk
ms / same-run decode step ms. Interleaved rotated rounds."""
import os, re, statistics, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("BIN", "/tmp/kl-verify-671/engine_v20vnni")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(HERE, "..", "engine-v20-vnni",
                        "ids_pp128.txt")).read().split()
assert len(IDS) == 128
ROUNDS = int(os.environ.get("ROUNDS", "4"))
KS = [2, 3, 4, 7, 8]
def run(k):
    t = k + 1
    ids = ",".join(IDS + IDS[:t])
    r = subprocess.run(["taskset", "-c", "3", BIN, MODEL, "--ids", ids,
                        "--gen", "16", "--vnni", "auto"],
                       capture_output=True, text=True, timeout=900)
    chunks = re.findall(r"chunk pos=(\d+) n=(\d+) t=(\d+) phase=prefill ms=([\d.]+)",
                        r.stdout)
    dec = re.search(r"decode_tok_s=([\d.]+)", r.stdout)
    ver = re.findall(r"verify pos=(\d+) best=(\d+)", r.stdout)
    assert r.returncode == 0 and dec and len(chunks) == 2, r.stdout[-500:]
    vms = float(chunks[1][3]); step = 1000.0 / float(dec.group(1))
    print(f"k={k} T={t} chunk_ms={vms:.3f} dec_tok_s={dec.group(1)} "
          f"c={vms/step:.4f} verify={ver} loadavg="
          f"{open('/proc/loadavg').read().split()[0]}", flush=True)
    return vms / step, ver
print("loadavg", open("/proc/loadavg").read().strip(), flush=True)
res = {k: [] for k in KS}; vers = {}
for rnd in range(ROUNDS):
    order = KS[rnd % len(KS):] + KS[:rnd % len(KS)]
    if rnd % 2: order = order[::-1]
    for k in order:
        c, ver = run(k); res[k].append(c); vers[k] = ver
print("loadavg", open("/proc/loadavg").read().strip())
for k in KS:
    v = res[k]
    print(f"RESULT k={k} c_median={statistics.median(v):.4f} "
          f"range={min(v):.4f}-{max(v):.4f} n={len(v)} "
          f"all={[round(x,4) for x in v]} verify={vers[k]}")
