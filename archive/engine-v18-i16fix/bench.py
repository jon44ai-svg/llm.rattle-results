#!/usr/bin/env python3
"""Paired [VM t1] bench v17 vs v18-i16fix, pp128 gen128, both
modes (repack --chunk 128; orig-drop --chunk 64), order rotates.
gen_sha must be 6f9867799d6f for every run (bit-identical on
normal inputs). Binaries in $OUT (default /tmp/s181, build.sh)."""
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("OUT", "/tmp/s181")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
CPU = os.environ.get("CPU", "3")
ROUNDS = int(os.environ.get("ROUNDS", "5"))
CONTENDERS = {
    "v17rep": [f"{OUT}/engine_v17", "--chunk", "128"],
    "v18rep": [f"{OUT}/engine_v18_i16fix", "--chunk", "128"],
    "v17orig": [f"{OUT}/engine_v17", "--prefill", "orig-drop", "--chunk", "64"],
    "v18orig": [f"{OUT}/engine_v18_i16fix", "--prefill", "orig-drop", "--chunk", "64"],
}


def parse(text):
    import hashlib
    pp = dec = None
    gen = []
    for line in text.splitlines():
        if line.startswith("timing "):
            kv = dict(p.split("=", 1) for p in line.split()[1:]
                      if "=" in p)
            pp, dec = float(kv["prefill_tok_s"]), float(kv["decode_tok_s"])
        if line.startswith("gen "):
            gen.append(line.split()[2])
    sha = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
    return pp, dec, sha


def main():
    ids = ",".join(open(os.path.join(
        HERE, "..", "engine-v17", "ids_pp128.txt")).read().split())
    assert len(ids.split(",")) == 128
    names = list(CONTENDERS)
    res = {n: [] for n in names}
    print(f"loadavg_start={os.getloadavg()} cpu={CPU} rounds={ROUNDS} [VM t1]")
    for rnd in range(1, ROUNDS + 1):
        order = names[rnd - 1:] + names[:rnd - 1]
        for name in order:
            cmd = ["taskset", "-c", CPU] + CONTENDERS[name][:1] + [
                MODEL, "--ids", ids, "--gen", "128"] + CONTENDERS[name][1:]
            r = subprocess.run(cmd, capture_output=True, text=True)
            assert r.returncode == 0, (name, r.stdout[-500:], r.stderr[-500:])
            pp, dec, sha = parse(r.stdout)
            assert sha == "6f9867799d6f", (name, sha)
            res[name].append((pp, dec))
            print(f"round{rnd} {name} pp={pp} dec={dec} gen_sha={sha} "
                  f"loadavg={os.getloadavg()[0]:.2f}")
    for mode in ("rep", "orig"):
        for i, what in ((0, "pp"), (1, "dec")):
            base = [r[i] for r in res[f"v17{mode}"]]
            new = [r[i] for r in res[f"v18{mode}"]]
            paired = [n / b for n, b in zip(new, base)]
            print(f"{mode} {what}: v17 median {statistics.median(base):.2f} "
                  f"v18 median {statistics.median(new):.2f} tok/s [VM t1] "
                  f"paired median {statistics.median(paired):.3f} "
                  f"[{min(paired):.3f}-{max(paired):.3f}]")
    print("gen_sha 6f9867799d6f all runs: bit-identical normal inputs")


if __name__ == "__main__":
    sys.exit(main())
