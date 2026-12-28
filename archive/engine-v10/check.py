#!/usr/bin/env python3
"""Bit-identical check: engine-v10 logs vs engine-v8 logs.

Strips volatile lines (timing/rss/chunk/step/quant, repack/load/
build seconds, v8/v10 banner) and diffs the rest: config, prompt
ids, weights counts/bytes, gen ids, text, top5, checksum.
Pairs (v10 log in this dir, v8 log; ../engine-v8 unless noted):
  Q1 default (repack, auto chunk128), Q1 orig-drop (auto
  chunk64, exercises n4 i16-wu prefill), Q1 --chunk 128
  --attn w --debug, Q1 orig-drop --attn w --debug (v8 side
  generated fresh into this dir: run_q1_orig_wdebug_v8.txt),
  pp128 gen128 --chunk 128 --attn w --debug, pp128 gen128
  orig-drop --attn w --debug (v8 side fresh:
  run_pp128gen128_orig_wdebug_v8.txt).
Bench gen_sha equality across v8/v10 is pinned by bench.py.
"""
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V8 = os.path.join(HERE, "..", "engine-v8")
PAIRS = [
    ("run_q1_text.txt", os.path.join(V8, "run_q1_text.txt")),
    ("run_q1_origdefault.txt", os.path.join(V8, "run_q1_origdefault.txt")),
    ("run_q1_wdebug_chunk128.txt",
     os.path.join(V8, "run_q1_wdebug_chunk128.txt")),
    ("run_q1_orig_wdebug.txt",
     os.path.join(HERE, "run_q1_orig_wdebug_v8.txt")),
    ("run_pp128gen128_wdebug_chunk128.txt",
     os.path.join(V8, "run_pp128gen128_v8wdebug_chunk128.txt")),
    ("run_pp128gen128_orig_wdebug.txt",
     os.path.join(HERE, "run_pp128gen128_orig_wdebug_v8.txt")),
]
VOLATILE = ("timing ", "rss ", "chunk ", "step ", "quant ",
            "v8 ", "v10 ")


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
    for v10_name, v8_path in PAIRS:
        a_path = os.path.join(HERE, v10_name)
        a, b = norm(a_path), norm(v8_path)
        sha_a, n_a = gen_sha(a_path)
        sha_b, n_b = gen_sha(v8_path)
        ok = a == b and sha_a == sha_b and n_a == n_b
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {v10_name} vs "
              f"{os.path.basename(os.path.dirname(v8_path))}/"
              f"{os.path.basename(v8_path)}: lines {len(a)}v{len(b)} "
              f"gen_n={n_a} gen_sha={sha_a}")
        if a != b:
            for x, y in zip(a, b):
                if x != y:
                    print(f"  v10: {x}\n  v8:  {y}")
                    break
    print("CHECK PASS" if bad == 0 else f"CHECK FAIL ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
