#!/usr/bin/env python3
"""Paired interleaved [VM t1] bench v18-fusedswiglu vs v17.
pp128 (ids from ../engine-v17) gen32 --chunk 128, taskset -c 3,
order alternates per round. Paired same-round ratio is the
claim (sibling contention); gen_sha must match across both.
ROUNDS env override (default 5). Logs bench_<name>_<round>.txt.
"""
import hashlib
import os
import statistics
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
ROUNDS = int(os.environ.get("ROUNDS", "5"))
CONTENDERS = {
    "v17": os.path.join(HERE, "engine_v17"),
    "v18": os.path.join(HERE, "engine_v18fusedswiglu"),
}


def main():
    ids = ",".join(open(os.path.join(
        HERE, "..", "engine-v17", "ids_pp128.txt")).read().split())
    results = {}
    print(f"loadavg_start={os.getloadavg()} rounds={ROUNDS} [VM t1]")
    for rnd in range(1, ROUNDS + 1):
        names = list(CONTENDERS)
        if rnd % 2 == 0:
            names.reverse()
        for name in names:
            out = os.path.join(HERE, f"bench_{name}_{rnd}.txt")
            cmd = ["taskset", "-c", "3", CONTENDERS[name], MODEL,
                   "--ids", ids, "--gen", "32", "--chunk", "128"]
            with open(out, "w") as f:
                rc = subprocess.run(cmd, stdout=f,
                                    stderr=subprocess.STDOUT).returncode
            lines = open(out).read().splitlines()
            gen = [ln.split()[2] for ln in lines if ln.startswith("gen ")]
            gh = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
            pp = dec = None
            for ln in lines:
                if ln.startswith("timing "):
                    kv = dict(p.split("=", 1) for p in ln.split()[1:]
                              if "=" in p)
                    pp = float(kv["prefill_tok_s"])
                    dec = float(kv["decode_tok_s"])
            results.setdefault(name, []).append((rnd, pp, dec, gh))
            print(f"[round{rnd} {name}] rc={rc} pp={pp} dec={dec} "
                  f"gen_sha={gh} loadavg={os.getloadavg()}")
    shas = {v[3] for vs in results.values() for v in vs}
    print(f"gen_sha set={sorted(shas)}")
    base = {v[0]: v for v in results["v17"]}
    for name, vs in results.items():
        pp_r = [v[1] / base[v[0]][1] for v in vs]
        dec_r = [v[2] / base[v[0]][2] for v in vs]
        print(f"{name}: pp median={statistics.median([v[1] for v in vs]):.2f} "
              f"paired_pp median={statistics.median(pp_r):.3f} "
              f"ratios={[round(x, 3) for x in pp_r]}")
        print(f"{name}: dec median={statistics.median([v[2] for v in vs]):.2f} "
              f"paired_dec median={statistics.median(dec_r):.3f} "
              f"ratios={[round(x, 3) for x in dec_r]}")


if __name__ == "__main__":
    main()
