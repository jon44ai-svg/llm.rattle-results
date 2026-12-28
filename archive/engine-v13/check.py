#!/usr/bin/env python3
"""Bit-identical check: engine-v13 logs vs engine-v12 logs,
plus the perf-next simplify gate on build.log.

Strips volatile lines (timing/rss/chunk/step/quant,
repack/load/build seconds, v12/v13 banner) and diffs the
rest: config, prompt ids, weights counts/bytes, gen ids,
text, top5, checksum. Pairs (v13 log in this dir, same-named
v12 log in ../engine-v12):
  Q1 default (repack, auto chunk128; repack Q6 untouched,
    control), Q1 orig-drop (auto chunk64; n8 Q6 exercised),
  Q1 --chunk 128 --attn w --debug, Q1 orig-drop --attn w
    --debug, pp128 gen128 --chunk 128 --attn w --debug,
  pp128 gen128 orig-drop --attn w --debug (n8 at chunk64,
    gen_sha must be 6f9867799d6f),
  tail13 (13 ids, t-tail) both modes.
Gate: build.log must contain no `simplify: the check of
SSA form refused` note for matmat_n8_q6 (any simplify note
is reported; one naming matmat_n8_q6 fails the check --
perf-next cliff risk, do not ship).
Bench gen_sha equality across v12/v13 is pinned by bench.py.
"""
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V12 = os.path.join(HERE, "..", "engine-v12")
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
            "v12 ", "v13 ")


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
    # simplify gate
    log = open(os.path.join(HERE, "build.log")).read()
    notes = [ln for ln in log.splitlines() if "simplify" in ln]
    n8_notes = [ln for ln in notes if "matmat_n8_q6" in ln]
    print(f"simplify notes in build.log: {len(notes)} total, "
          f"{len(n8_notes)} for matmat_n8_q6")
    for ln in notes:
        print(f"  {ln}")
    if n8_notes:
        bad += 1
        print("FAIL simplify gate: matmat_n8_q6 refused -- DO NOT SHIP")
    else:
        print("PASS simplify gate: no refusal for matmat_n8_q6")
    for name in NAMES:
        a_path = os.path.join(HERE, name)
        b_path = os.path.join(V12, name)
        a, b = norm(a_path), norm(b_path)
        sha_a, n_a = gen_sha(a_path)
        sha_b, n_b = gen_sha(b_path)
        ok = a == b and sha_a == sha_b and n_a == n_b
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name} vs engine-v12/{name}: "
              f"lines {len(a)}v{len(b)} gen_n={n_a} gen_sha={sha_a}")
        if a != b:
            for x, y in zip(a, b):
                if x != y:
                    print(f"  v13: {x}\n  v12: {y}")
                    break
    print("CHECK PASS" if bad == 0 else f"CHECK FAIL ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
