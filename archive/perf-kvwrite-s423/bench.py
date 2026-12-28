#!/usr/bin/env python3
"""s423 paired interleaved decode bench [VM t1] taskset 3.
ABBA order per kv mode; ratio = cand/base decode_tok_s."""
import hashlib, os, re, statistics, subprocess, sys
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE)
MODEL=os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS=",".join(open(os.path.join(ROOT,"engine-v17","ids_pp128.txt")).read().split())
BINS={"base":"/tmp/s423/engine_s423base","cand":"/tmp/s423/engine_s423cand"}
def run(name,kv):
    r=subprocess.run(["taskset","-c","3",BINS[name],MODEL,"--ids",IDS,
                      "--gen","64","--chunk","128","--kv",kv],
                     capture_output=True,text=True,timeout=900)
    m=re.search(r"decode_tok_s=([\d.]+)",r.stdout)
    ids=[ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("gen ")]
    sha=hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]
    assert r.returncode==0 and m, (name,kv,r.returncode,r.stdout[-500:])
    return float(m.group(1)),sha
for kv,rounds in (("f16",5),("f32",3)):
    ratios=[]; shas=set()
    print(f"kv={kv} loadavg={os.getloadavg()}",flush=True)
    for rd in range(rounds):
        order=["base","cand","cand","base"] if rd%2==0 else ["cand","base","base","cand"]
        vals={}
        for name in order:
            v,sha=run(name,kv); shas.add(sha)
            vals.setdefault(name,[]).append(v)
        b=statistics.mean(vals["base"]); c=statistics.mean(vals["cand"])
        ratios.append(c/b)
        print(f" round{rd} base={vals['base']} cand={vals['cand']} "
              f"paired_ratio={c/b:.4f} loadavg1={os.getloadavg()[0]:.2f}",flush=True)
    print(f"kv={kv} median_paired_ratio={statistics.median(ratios):.4f} "
          f"ratios={[round(x,4) for x in ratios]} gen_shas={sorted(shas)}",flush=True)
