#!/usr/bin/env python3
"""Parse run txt(s), pooled: exactness gate + paired median speed
vs A + min times + trimmed paired median (drop rounds where any
variant > 2.5x its pooled min, pre-registered in README H8) +
clean-sample stats (samples < 5 ms; distribution is bimodal:
~2.5 ms un-stalled vs >10 ms steal-stalled, see README checked).
Usage: check.py run1.txt [run2.txt ...]"""
import statistics, sys
from collections import defaultdict

names = ["A_base", "A2_ctrl", "B_hoist_u4", "C_hoist_u8",
         "D_hoist_u16", "G_u8_nohoist"]
full, exact = [], {}
for fn in sys.argv[1:]:
    rounds = defaultdict(dict)
    for line in open(fn):
        p = line.split()
        if len(p) >= 3 and p[0] == "exact":
            exact[p[1]] = int(p[2].split("=")[1])
        if len(p) >= 4 and p[0] == "round":
            rounds[int(p[1])][p[2]] = int(p[3].split("=")[1])
    full += [r for r in rounds.values() if len(r) == 6]
assert all(exact.get(n) == 0 for n in names), exact
mins = {n: min(r[n] for r in full) for n in names}
trim = [r for r in full if all(r[n] <= 2.5 * mins[n] for n in names)]
clean = {n: [r[n] / 1e6 for r in full if r[n] < 5e6] for n in names}
print(f"rounds={len(full)} trimmed_rounds={len(trim)} exact_all=1")
for n in names:
    ratios = [r["A_base"] / r[n] for r in full]
    trat = ([r["A_base"] / r[n] for r in trim] if trim else [float("nan")])
    print(f"{n:12s} min_ms={mins[n]/1e6:.3f} "
          f"med_ms={statistics.median(r[n] for r in full)/1e6:.3f} "
          f"paired_vs_A_med={statistics.median(ratios):.4f} "
          f"trimmed_med={statistics.median(trat):.4f} "
          f"min_ratio={mins['A_base']/mins[n]:.4f} "
          f"clean_n={len(clean[n])} "
          f"clean_med_ms={statistics.median(clean[n]):.3f} "
          f"clean_ratio={statistics.median(clean['A_base'])/statistics.median(clean[n]):.4f}")
for a, b in [("B_hoist_u4", "C_hoist_u8"), ("C_hoist_u8", "D_hoist_u16"),
             ("G_u8_nohoist", "C_hoist_u8"), ("A_base", "A2_ctrl")]:
    print(f"speed {b} vs {a} med="
          f"{statistics.median(r[a]/r[b] for r in full):.4f} "
          f"clean={statistics.median(clean[a])/statistics.median(clean[b]):.4f} "
          f"min={mins[a]/mins[b]:.4f}")
print("CHECK PASS")
