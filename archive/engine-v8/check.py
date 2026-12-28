#!/usr/bin/env python3
"""Bit-identical check: engine-v8 logs vs stored engine-v7 logs.

Strips volatile lines (timing/rss/chunk/step/quant, repack/load/
build seconds, v7/v8 banner) and diffs the rest: config, prompt
ids, weights counts/bytes, gen ids, text, top5, checksum.
Pairs: Q1 default (auto chunk128 repack), Q1 --chunk 32/64/128,
Q1 --chunk 128 --attn w --debug, pp128 gen128 --chunk 128
--attn w --debug (all vs the matching v7 log). Default-mode
pp128/pp512 gen_sha equality across chunk sizes is pinned by
bench.py.
"""
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V7 = os.path.join(HERE, "..", "engine-v7")
PAIRS = [
    ("run_q1_text.txt", "run_q1_text.txt"),
    ("run_q1_chunk32.txt", "run_q1_text.txt"),
    ("run_q1_chunk64.txt", "run_q1_text.txt"),
    ("run_q1_chunk128.txt", "run_q1_text.txt"),
    ("run_q1_wdebug_chunk128.txt", "run_q1_wdebug.txt"),
    ("run_pp128gen128_v8wdebug_chunk128.txt",
     "run_pp128gen128_v7wdebug.txt"),
]
VOLATILE = ("timing ", "rss ", "chunk ", "step ", "quant ",
            "v7 ", "v8 ")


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
    for v8_name, v7_name in PAIRS:
        a, b = norm(os.path.join(HERE, v8_name)), norm(os.path.join(V7, v7_name))
        sha_a, n_a = gen_sha(os.path.join(HERE, v8_name))
        sha_b, n_b = gen_sha(os.path.join(V7, v7_name))
        ok = a == b and sha_a == sha_b and n_a == n_b
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {v8_name} vs v7/{v7_name}: "
              f"lines {len(a)}v{len(b)} gen_n={n_a} gen_sha={sha_a}")
        if a != b:
            for x, y in zip(a, b):
                if x != y:
                    print(f"  v8: {x}\n  v7: {y}")
                    break
    print("CHECK PASS" if bad == 0 else f"CHECK FAIL ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
