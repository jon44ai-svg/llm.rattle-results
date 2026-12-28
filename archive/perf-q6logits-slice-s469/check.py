#!/usr/bin/env python3
"""Parse run txt(s), pooled: exactness gate + paired median speed
vs A + min times. Usage: check.py run1.txt [run2.txt ...]"""
import statistics, sys
from collections import defaultdict

names = ["A_base", "A2_ctrl", "B_hoist", "C_hoist_u4",
         "D_hoist_u8", "E_hoist_u16", "G_u4_nohoist"]
full, exact = [], {}
for fn in sys.argv[1:]:
    rounds = defaultdict(dict)
    for line in open(fn):
        p = line.split()
        if len(p) >= 3 and p[0] == "exact":
            exact[p[1]] = int(p[2].split("=")[1])
        if len(p) >= 4 and p[0] == "round":
            rounds[int(p[1])][p[2]] = int(p[3].split("=")[1])
    full += [r for r in rounds.values() if len(r) == 7]
assert all(exact.get(n) == 0 for n in names), exact
print(f"rounds={len(full)} exact_all=1")
for n in names:
    ratios = [r["A_base"] / r[n] for r in full]
    print(f"{n:12s} min_ms={min(r[n] for r in full)/1e6:.3f} "
          f"med_ms={statistics.median(r[n] for r in full)/1e6:.3f} "
          f"paired_speed_vs_A_med={statistics.median(ratios):.4f}")
for a, b in [("C_hoist_u4", "D_hoist_u8"), ("C_hoist_u4", "E_hoist_u16"),
             ("B_hoist", "C_hoist_u4"), ("G_u4_nohoist", "C_hoist_u4"),
             ("D_hoist_u8", "E_hoist_u16")]:
    print(f"speed {b} vs {a} med="
          f"{statistics.median(r[a]/r[b] for r in full):.4f}")
print("CHECK PASS")
