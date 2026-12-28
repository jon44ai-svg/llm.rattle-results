#!/usr/bin/env python3
"""s500 paired decode speed [VM t1]: q8tail vs f16.

Prompt pp128 ids x4 = 512, gen48, cap560 (pp1024x8/gen64 attempt: EOS at gen18 + severe contention, see README). Interleaved ABBA
(f16, q8tail, q8tail, f16) to cancel drift; paired ratio from
timing-line decode_tok_s medians. Prefill tok/s also reported
(q8tail prefill is token-sequential by design, H6). Contended
machine: absolutes steal-affected, ratio is the claim.
Banner bytes at cap1088 checked on q8tail runs.
"""
import os
import re
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("BIN", "/tmp/s500/engine_v19kvq8")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS128 = open(os.path.join(HERE, "ids_pp128.txt")).read().split()
IDS = ",".join(IDS128 * 4)


def one(kv):
    t0 = time.time()
    r = subprocess.run(
        ["taskset", "-c", "3", BIN, MODEL, "--ids", IDS,
         "--gen", "48", "--chunk", "128", "--kv", kv],
        capture_output=True, text=True, timeout=1800)
    wall = time.time() - t0
    m = re.search(r"prefill_tok_s=([\d.]+).*decode_tok_s=([\d.]+)",
                  r.stdout)
    b = re.search(r"kv_bytes_token=(\d+)", r.stdout)
    gen = [ln.split()[2] for ln in r.stdout.splitlines()
           if ln.startswith("gen ")]
    print(f"[bench kv={kv}] rc={r.returncode} wall_s={wall:.1f} "
          f"prefill_tok_s={m.group(1) if m else '?'} "
          f"decode_tok_s={m.group(2) if m else '?'} "
          f"kv_bytes_token={b.group(1) if b else '?'} "
          f"gen_n={len(gen)} loadavg={os.getloadavg()}", flush=True)
    assert r.returncode == 0 and m and len(gen) >= 8
    return float(m.group(1)), float(m.group(2)), int(b.group(1)), gen


def main():
    print(f"loadavg_start={os.getloadavg()} [VM t1] pp512 gen48 ABBA",
          flush=True)
    res = {"f16": [], "q8tail": []}
    gens = {}
    for kv in ("f16", "q8tail", "q8tail", "f16"):
        pp, dec, byt, gen = one(kv)
        res[kv].append((pp, dec))
        gens.setdefault(kv, gen)
        if kv == "q8tail":
            # cap560 qcap496: alloc 496*57344+16*57344? exact:
            # 2*28*8*496*128+28*8*16*128*2+28*8*496*2
            #   +2*28*8*96*128*2=40592384 ceil/560=72487
            print(f"  q8tail bytes check: {byt} == 72487 "
                  f"{byt == 72487}", flush=True)
    for kv in res:
        pps = [x[0] for x in res[kv]]
        decs = [x[1] for x in res[kv]]
        print(f"{kv}: prefill med={statistics.median(pps):.2f} "
              f"decode med={statistics.median(decs):.2f} "
              f"runs={res[kv]}", flush=True)
    ratio_dec = (statistics.median([x[1] for x in res["q8tail"]])
                 / statistics.median([x[1] for x in res["f16"]]))
    ratio_pp = (statistics.median([x[0] for x in res["q8tail"]])
                / statistics.median([x[0] for x in res["f16"]]))
    agree = sum(1 for a, b in zip(gens["q8tail"], gens["f16"])
                if a == b)
    print(f"RATIO decode q8tail/f16 = {ratio_dec:.4f} "
          f"prefill = {ratio_pp:.4f} gen_agree={agree}/{min(len(gens["q8tail"]),len(gens["f16"]))} "
          f"[VM t1 paired ABBA]", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
