#!/usr/bin/env python3
"""Bit-identical check: engine-v7 logs vs stored engine-v6 logs.

Strips volatile lines (timing/rss/chunk/step/quant, repack/load/
build seconds, v6/v7 banner) and diffs the rest: config, prompt
ids, weights counts/bytes, gen ids, text, top5, checksum.
Pairs: Q1 default, Q1 --attn w --debug, Q1 --attn exact --debug,
pp128 gen128 --attn w --debug (vs v6 bench run1). Default-mode
pp128 gen_sha is pinned by bench.py (must equal v6 6f9867799d6f).
"""
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.join(HERE, "..", "engine-v6")
PAIRS = [
    ("run_q1_text.txt", "run_q1_text.txt"),
    ("run_q1_wdebug.txt", "run_q1_wdebug.txt"),
    ("run_q1_exactdebug.txt", "run_q1_exactdebug.txt"),
    ("run_pp128gen128_v7wdebug.txt", "run_pp128gen128_v6wdebug_1.txt"),
]
VOLATILE = ("timing ", "rss ", "chunk ", "step ", "quant ", "v6 ", "v7 ")


def norm(path):
    out = []
    for ln in open(path).read().splitlines():
        if ln.startswith(VOLATILE):
            continue
        ln = re.sub(r"(repack_s|load_s|build_s)=[0-9.]+", r"\1=T", ln)
        out.append(ln)
    return out


def gen_sha(path):
    gen = [ln.split()[2] for ln in open(path) if ln.startswith("gen ")]
    return hashlib.sha256(",".join(gen).encode()).hexdigest()[:12], len(gen)


def main():
    bad = 0
    for v7_name, v6_name in PAIRS:
        a, b = norm(os.path.join(HERE, v7_name)), norm(os.path.join(V6, v6_name))
        sha_a, n_a = gen_sha(os.path.join(HERE, v7_name))
        sha_b, n_b = gen_sha(os.path.join(V6, v6_name))
        ok = a == b and sha_a == sha_b and n_a == n_b
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {v7_name} vs v6/{v6_name}: "
              f"lines {len(a)}v{len(b)} gen_n={n_a} gen_sha={sha_a}")
        if a != b:
            for x, y in zip(a, b):
                if x != y:
                    print(f"  v7: {x}\n  v6: {y}")
                    break
    print("CHECK PASS" if bad == 0 else f"CHECK FAIL ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
