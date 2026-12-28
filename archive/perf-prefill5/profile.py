#!/usr/bin/env python3
"""s410 phase profile: shipped kvauto vs v17 pp128/gen128 [VM t1].
Measured: prefill/decode/quant split + gen_sha. Matmat share modelled
from profile2 v11 shares, labelled modelled."""
import hashlib, os, re, statistics, subprocess
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(os.path.dirname(__file__),
                 "../engine-v17/ids_pp128.txt")).read().split())
CONT = {"v17": os.path.expanduser("~/workspace/llm.rattle-build/engine_v17"),
        "kvauto": "/tmp/s314/engine_v19kvauto"}
def run(binpath):
    out = subprocess.run(["taskset", "-c", "1", binpath, MODEL,
                          "--ids", IDS, "--gen", "128"],
                         capture_output=True, text=True).stdout
    t = re.search(r"prefill_s=([\d.]+).*decode_s=([\d.]+)", out)
    q = re.search(r"quant calls=\d+ blocks=\d+ total_ms=([\d.]+).*"
                  r"share_of_step_pct=([\d.]+)", out)
    ids = [ln.split()[2] for ln in out.splitlines()
           if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]
    return float(t.group(1)), float(t.group(2)), float(q.group(1)), \
        float(q.group(2)), sha, out
rows = {k: [] for k in CONT}
for r in range(int(os.environ.get("ROUNDS", "3"))):
    for k in (list(CONT) if r % 2 == 0 else list(CONT)[::-1]):
        pp, dec, qms, qshare, sha, out = run(CONT[k])
        rows[k].append((pp, dec, qms, qshare, sha))
        print(f"round{r} {k} pp_s={pp:.3f} dec_s={dec:.3f} "
              f"quant_ms={qms:.1f} quant_share={qshare:.2f}% sha={sha}")
for k, v in rows.items():
    pp = statistics.median(x[0] for x in v)
    dec = statistics.median(x[1] for x in v)
    print(f"MEDIAN {k} pp {128/pp:.2f} tok/s dec {127/dec:.2f} tok/s "
          f"pp_share={100*pp/(pp+dec):.1f}% dec_share={100*dec/(pp+dec):.1f}% "
          f"quant_share={statistics.median(x[3] for x in v):.2f}% "
          f"shas={sorted(set(x[4] for x in v))}")
v, k = rows["v17"], rows["kvauto"]
print(f"PAIRED kvauto/v17 pp={statistics.median([a[0]/b[0] for a,b in zip(v,k)]):.3f} "
      f"dec={statistics.median([a[1]/b[1] for a,b in zip(v,k)]):.3f} (v17/kvauto time, >1 kvauto faster)")
print("MODELLED matmat share (profile2 v11): prefill 79.89%, decode 85.93%")
