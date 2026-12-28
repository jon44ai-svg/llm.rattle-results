#!/usr/bin/env python3
"""Bit-identical check: engine-v15 logs vs engine-v14 logs,
plus simplify gate on build.log.

Strips volatile lines (timing/rss/chunk/step/quant,
repack/load/build seconds, v14/v15 banner) and diffs rest:
config, prompt ids, weights, gen ids, text, top5, checksum.
Pairs (v15 log here, same-named v14 log in ../engine-v14):
Q1 chatml gen32 {repack, orig-drop} x {simd, --attn w
--debug}, pp128 --ids gen128 --attn w --debug {--chunk 128
repack, orig-drop}, tail13 first-13-ids gen16 --attn w
--debug both modes. Repack logs exercise both v15 slices;
orig logs are the untouched control.
Gate: no simplify-refusal note naming matmat_rep_q6_n8 or
matmat_rep_q4 (any note reported; naming either fails).
Bench gen_sha 6f9867799d6f pinned by bench.py.
"""
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V14 = os.path.join(HERE, "..", "engine-v14")
NAMES = [
    "run_q1_text.txt",
    "run_q1_origdefault.txt",
    "run_q1_wdebug_chunk128.txt",
    "run_q1_orig_wdebug.txt",
    "run_pp128gen128_wdebug_chunk128.txt",
    "run_pp128gen128_orig_wdebug.txt",
    "run_tail13_wdebug.txt",
    "run_tail13_orig_wdebug.txt",
]
VOLATILE = ("timing ", "rss ", "chunk ", "step ", "quant ",
            "v14 ", "v15 ")
GATED = ("matmat_rep_q6_n8", "matmat_rep_q4")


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
    log = open(os.path.join(HERE, "build.log")).read()
    notes = [ln for ln in log.splitlines() if "simplify" in ln]
    gated = [ln for ln in notes if any(g in ln for g in GATED)]
    print(f"simplify notes in build.log: {len(notes)} total, "
          f"{len(gated)} for {GATED}")
    for ln in notes:
        print(f"  {ln}")
    if gated:
        bad += 1
        print("FAIL simplify gate -- DO NOT SHIP that slice")
    else:
        print("PASS simplify gate: no refusal for new/changed fns")
    for name in NAMES:
        a_path = os.path.join(HERE, name)
        b_path = os.path.join(V14, name)
        a, b = norm(a_path), norm(b_path)
        sha_a, n_a = gen_sha(a_path)
        sha_b, n_b = gen_sha(b_path)
        ok = a == b and sha_a == sha_b and n_a == n_b
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name} vs engine-v14/{name}: "
              f"lines {len(a)}v{len(b)} gen_n={n_a} gen_sha={sha_a}")
        if a != b:
            for x, y in zip(a, b):
                if x != y:
                    print(f"  v15: {x}\n  v14: {y}")
                    break
    print("CHECK PASS" if bad == 0 else f"CHECK FAIL ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
