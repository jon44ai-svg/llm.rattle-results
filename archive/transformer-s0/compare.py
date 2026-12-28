#!/usr/bin/env python3
"""Compare ref.py (f64) vs s0.rt (f32) dumps, per stage.

Pass: every key present in both, max_abs <= 2e-5 and rel L2 <= 1e-5
per stage (f32 accumulation over <=512-wide dots; DESIGN S6 target
per-layer rel L2 < 1e-4). Usage: compare.py ref.dump rattle.dump
"""
import math
import sys
from collections import defaultdict


def load(path):
    d = {}
    for line in open(path):
        parts = line.split()
        if len(parts) == 5 and parts[0] == "vals":
            d[(parts[1], int(parts[2]), int(parts[3]))] = float(parts[4])
    return d


def main():
    ref, got = load(sys.argv[1]), load(sys.argv[2])
    assert ref.keys() == got.keys(), (
        f"key mismatch ref-only={len(ref.keys()-got.keys())} "
        f"got-only={len(got.keys()-ref.keys())}")
    per = defaultdict(lambda: [0, 0.0, 0.0, 0.0])  # n, max_abs, err2, ref2
    for key, rv in ref.items():
        st = per[key[0]]
        err = got[key] - rv
        st[0] += 1
        st[1] = max(st[1], abs(err))
        st[2] += err * err
        st[3] += rv * rv
    ok = True
    print(f"{'stage':8} {'n':>5} {'max_abs':>12} {'rel_l2':>12}")
    for stage in sorted(per):
        n, max_abs, err2, ref2 = per[stage]
        rel = math.sqrt(err2) / math.sqrt(ref2) if ref2 else 0.0
        flag = "" if (max_abs <= 2e-5 and rel <= 1e-5) else "  FAIL"
        ok &= not flag
        print(f"{stage:8} {n:5d} {max_abs:12.3e} {rel:12.3e}{flag}")
    print("S0 COMPARE", "PASS" if ok else "FAIL", f"values={len(ref)}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
