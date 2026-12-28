#!/usr/bin/env python3
"""Compare ref.py (f64 oracle) vs s1.rt (f32) dumps.

PASS requires: identical step (pos, in_tok, argmax) tuples, identical
generated token sequence (>=16 tokens), logits max_abs <= 2e-5 and
rel-L2 <= 1e-5 over all steps (same tolerances as S0; DESIGN S6
target rel-L2 < 1e-4). Also reports min top1-top2 gap in the oracle:
greedy exactness is only meaningful if gap >> f32 error.
"""
import math
import sys


def load(path):
    steps, gen, logits = [], [], {}
    for line in open(path):
        t = line.split()
        if t[0] == "step":
            steps.append((int(t[1]), int(t[2]), int(t[3]),
                          float(t[4]), float(t[5])))
        elif t[0] == "gen":
            gen.append((int(t[1]), int(t[2])))
        elif t[0] == "vals":
            logits[(int(t[2]), int(t[3]))] = float(t[4])
    return steps, [g for _, g in sorted(gen)], logits


def main():
    rs, rgen, rl = load(sys.argv[1])
    ss, sgen, sl = load(sys.argv[2])
    ok = True
    if [(p, i, a) for p, i, a, _, _ in rs] != [(p, i, a) for p, i, a, _, _ in ss]:
        ok = False
        print("FAIL step/argmax mismatch")
        print(" ref:", [(p, i, a) for p, i, a, _, _ in rs])
        print(" got:", [(p, i, a) for p, i, a, _, _ in ss])
    if rgen != sgen or len(rgen) < 16:
        ok = False
        print(f"FAIL gen mismatch len={len(rgen)} ref={rgen} got={sgen}")
    if set(rl) != set(sl):
        ok = False
        print(f"FAIL logits keys ref={len(rl)} got={len(sl)}")
    max_abs = max((abs(rl[k] - sl[k]) for k in rl if k in sl), default=0.0)
    num = sum((rl[k] - sl[k]) ** 2 for k in rl if k in sl)
    den = sum(rl[k] ** 2 for k in rl if k in sl)
    rel_l2 = math.sqrt(num / den) if den else 0.0
    min_gap = min(t1 - t2 for _, _, _, t1, t2 in rs)
    print(f"steps={len(rs)} gen_len={len(rgen)} gen={rgen}")
    print(f"logits n={len(rl)} max_abs={max_abs:.3e} rel_l2={rel_l2:.3e} "
          f"oracle_min_top2_gap={min_gap:.4f}")
    if max_abs > 2e-5 or rel_l2 > 1e-5:
        ok = False
        print("FAIL logits tolerance (max_abs<=2e-5, rel_l2<=1e-5)")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
