#!/usr/bin/env python3
"""s480 check: exactness gates + per-run medians/mins, GB/s orig/repacked,
A/A paired ratio, cache/DRAM and read/kernel ratios. Usage: check.py run*.txt"""
import re, statistics, sys
from collections import defaultdict

ok = True
for path in sys.argv[1:]:
    sizes, rounds = {}, defaultdict(dict)
    for line in open(path):
        m = re.match(r"size rows=(\d+) reps=(\d+) rep_bytes=(\d+) orig_bytes=(\d+)", line)
        if m:
            rows, reps, rep_b, orig_b = map(int, m.groups())
            sizes[rows] = (reps, rep_b, orig_b)
        m = re.match(r"exact rows=(\d+) bad_bits=(\d+)", line)
        if m and int(m.group(2)) != 0:
            ok = False; print(path, "FAIL exact", line.strip())
        m = re.match(r"read_exact rows=(\d+).*ok=(true|false)", line)
        if m and m.group(2) != "true":
            ok = False; print(path, "FAIL read_exact", line.strip())
        m = re.match(r"round (\d+) rows=(\d+) (A|A2|READ) ns=(\d+)", line)
        if m:
            rnd, rows, var, ns = int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4))
            rounds[(rows, var)][rnd] = ns
    print(f"== {path}")
    dram = {}
    for rows in sorted(sizes):
        reps, rep_b, orig_b = sizes[rows]
        def gbs(var, nbytes, agg):
            vals = [nbytes * reps / ns for ns in rounds[(rows, var)].values()]  # B/ns = GB/s
            return agg(vals)
        a_med, a_min_t = gbs("A", orig_b, statistics.median), gbs("A", orig_b, max)
        a_rep = gbs("A", rep_b, statistics.median)
        read_med = gbs("READ", rep_b, statistics.median)
        read_best = gbs("READ", rep_b, max)
        aa = statistics.median([rounds[(rows, "A")][r] / rounds[(rows, "A2")][r]
                                for r in rounds[(rows, "A")] if r in rounds[(rows, "A2")]])
        print(f"rows={rows:6d} repMB={rep_b/1e6:7.2f} kernel orig med={a_med:6.2f} best={a_min_t:6.2f} "
              f"rep med={a_rep:6.2f} GB/s | read med={read_med:6.2f} best={read_best:6.2f} GB/s "
              f"| read/kernel_rep={read_med/a_rep:.2f}x A/A={aa:.4f}")
        if rows == 151936:
            dram = dict(kernel=a_med, read=read_med)
        elif dram:
            pass
        sizes[rows] += (a_med, read_med)
    if dram:
        for rows in sorted(sizes):
            if rows != 151936:
                a_med, read_med = sizes[rows][3], sizes[rows][4]
                print(f"  rows={rows}: kernel/DRAM={a_med/dram['kernel']:.3f}x "
                      f"read/DRAM={read_med/dram['read']:.3f}x")
print("CHECK PASS" if ok else "CHECK FAIL")
sys.exit(0 if ok else 1)
