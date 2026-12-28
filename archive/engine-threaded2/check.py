#!/usr/bin/env python3
"""Bit-identical check: threaded2 logs vs v12 logs + across threads.

Strips volatile lines (timing/rss/chunk/step/quant/pool/threads,
repack/load/build seconds, v12 banner) and diffs the rest: config,
prompt ids, weights counts/bytes, gen ids, text, top5, checksum.
Q1 --debug gen40 (stops at 10) repack + orig-drop chunk64, t1/t2/t4,
each vs a same-flags v12 --debug log generated into this dir
(run_q1_{rep,orig}_v12.txt; attn simd default both sides).
Bench gen_sha equality across contenders is pinned by bench.py.
"""
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V12 = os.path.join(HERE, "..", "engine-v12")
PAIRS = []
for t in (1, 2, 4):
    PAIRS.append((f"run_q1_rep_t{t}.txt",
                  os.path.join(HERE, "run_q1_rep_v12.txt")))
    PAIRS.append((f"run_q1_orig_t{t}.txt",
                  os.path.join(HERE, "run_q1_orig_v12.txt")))
VOLATILE = ("timing ", "rss ", "chunk ", "step ", "quant ",
            "v12 ", "pool ", "threads=")


def norm(path):
    out = []
    for ln in open(path).read().splitlines():
        if ln.startswith(VOLATILE):
            continue
        ln = re.sub(r"(repack_s|load_s|build_s)=[0-9.]+", r"\1=T", ln)
        # invocation metadata only (ids vs chatml same 40 ids,
        # gen cap, attn mode pinned bit-identical by v12 check)
        ln = re.sub(r"source=\w+|gen_count=\d+|attn=\w+", "X", ln)
        out.append(ln)
    return out


def gen_sha(path):
    gen = [ln.split()[2] for ln in open(path) if ln.startswith("gen ")]
    return hashlib.sha256(",".join(gen).encode()).hexdigest()[:12], len(gen)


def main():
    bad = 0
    for name, v12_path in PAIRS:
        a_path = os.path.join(HERE, name)
        a, b = norm(a_path), norm(v12_path)
        sha_a, n_a = gen_sha(a_path)
        sha_b, n_b = gen_sha(v12_path)
        ok = a == b and sha_a == sha_b and n_a == n_b
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name} vs "
              f"{os.path.basename(v12_path)}: "
              f"lines {len(a)}v{len(b)} gen_n={n_a} gen_sha={sha_a}")
        if a != b:
            for x, y in zip(a, b):
                if x != y:
                    print(f"  threaded2: {x}\n  v12:       {y}")
                    break
    print("CHECK PASS" if bad == 0 else f"CHECK FAIL ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
