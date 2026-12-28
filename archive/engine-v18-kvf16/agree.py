#!/usr/bin/env python3
"""Top1/logit agreement between two --debug run logs (s149).

Usage: agree.py run_v17.txt run_v18.txt
Reports gen-id agreement + first divergence, and top1
agreement / |dlogit| (same top1 only) pre-divergence (the
meaningful window: after divergence trajectories differ, so
all-pos numbers are printed only for completeness).
"""
import re
import statistics
import sys


def parse(fn):
    gen, top = [], {}
    for ln in open(fn):
        if ln.startswith("gen "):
            gen.append(int(ln.split()[2]))
        m = re.match(r"top5 pos=(\d+) (\d+):(-?[\d.]+)", ln)
        if m:
            top[int(m.group(1))] = (int(m.group(2)),
                                    float(m.group(3)))
    return gen, top


def main():
    g17, t17 = parse(sys.argv[1])
    g18, t18 = parse(sys.argv[2])
    div = next((i for i in range(min(len(g17), len(g18)))
                if g17[i] != g18[i]), None)
    print(f"gen_n v17={len(g17)} v18={len(g18)} "
          f"agree={sum(a == b for a, b in zip(g17, g18))} "
          f"first_divergence_idx={div}")
    common = sorted(set(t17) & set(t18))
    # top5 pos p predicts gen index p - (first_pos - 1) approx;
    # pre-divergence = positions whose prediction is gen[<=div].
    first = common[0] if common else 0
    pre = [p for p in common
           if div is None or p - first <= div]
    for label, ps in (("pre-divergence", pre), ("all-pos", common)):
        if not ps:
            continue
        agree = sum(t17[p][0] == t18[p][0] for p in ps)
        d = [abs(t17[p][1] - t18[p][1]) for p in ps
             if t17[p][0] == t18[p][0]]
        print(f"{label}: top1 {agree}/{len(ps)} "
              f"|dlogit| median={statistics.median(d):.4f} "
              f"max={max(d):.4f}")


if __name__ == "__main__":
    main()
