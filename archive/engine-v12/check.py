#!/usr/bin/env python3
"""Bit-identical check: engine-v12 logs vs engine-v11 logs.

Strips volatile lines (timing/rss/chunk/step/quant, repack/load/
build seconds, v11/v12 banner) and diffs the rest: config, prompt
ids, weights counts/bytes, gen ids, text, top5, checksum.
Pairs (v12 log in this dir, same-named v11 log in ../engine-v11):
  Q1 default (repack, auto chunk128; n=40, 8x8 tiles exact),
  Q1 orig-drop (auto chunk64),
  Q1 --chunk 128 --attn w --debug, Q1 orig-drop --attn w --debug,
  pp128 gen128 --chunk 128 --attn w --debug,
  pp128 gen128 orig-drop --attn w --debug,
  plus tail13 (13 ids, n%8=5 scalar t-tail) both modes vs
  v11 logs generated into this dir as run_tail13_*_v11.txt.
Bench gen_sha equality across v11/v12 is pinned by bench.py.
"""
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V11 = os.path.join(HERE, "..", "engine-v11")
PAIRS = [
    ("run_q1_text.txt", os.path.join(V11, "run_q1_text.txt")),
    ("run_q1_origdefault.txt", os.path.join(V11, "run_q1_origdefault.txt")),
    ("run_q1_wdebug_chunk128.txt",
     os.path.join(V11, "run_q1_wdebug_chunk128.txt")),
    ("run_q1_orig_wdebug.txt",
     os.path.join(V11, "run_q1_orig_wdebug.txt")),
    ("run_pp128gen128_wdebug_chunk128.txt",
     os.path.join(V11, "run_pp128gen128_wdebug_chunk128.txt")),
    ("run_pp128gen128_orig_wdebug.txt",
     os.path.join(V11, "run_pp128gen128_orig_wdebug.txt")),
    ("run_tail13_wdebug.txt",
     os.path.join(HERE, "run_tail13_wdebug_v11.txt")),
    ("run_tail13_orig_wdebug.txt",
     os.path.join(HERE, "run_tail13_orig_wdebug_v11.txt")),
]
VOLATILE = ("timing ", "rss ", "chunk ", "step ", "quant ",
            "v11 ", "v12 ")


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
    for v12_name, v11_path in PAIRS:
        a_path = os.path.join(HERE, v12_name)
        a, b = norm(a_path), norm(v11_path)
        sha_a, n_a = gen_sha(a_path)
        sha_b, n_b = gen_sha(v11_path)
        ok = a == b and sha_a == sha_b and n_a == n_b
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {v12_name} vs "
              f"{os.path.basename(os.path.dirname(v11_path))}/"
              f"{os.path.basename(v11_path)}: lines {len(a)}v{len(b)} "
              f"gen_n={n_a} gen_sha={sha_a}")
        if a != b:
            for x, y in zip(a, b):
                if x != y:
                    print(f"  v12: {x}\n  v11: {y}")
                    break
    print("CHECK PASS" if bad == 0 else f"CHECK FAIL ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
