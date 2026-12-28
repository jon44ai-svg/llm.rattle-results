#!/usr/bin/env python3
"""Verify a perf_decode2 run log: exact S/M + fold D/A-C checks all
zero-bad, integer-variant matvecs bit-identical, fold matvecs within
1e-5 abs, expected bench lines present (attn all variants, stream
anchor+each variant)."""
import re
import sys
from pathlib import Path

log = Path(sys.argv[1] if len(sys.argv) > 1 else "rattle.txt").read_text()
fails = []
FOLD = {"r64-nib-fold", "r64-nibc-fold", "r64-nib-fold2", "r64-nib-fold2-x16"}
VARIANTS = ["r64-nib", "r64-u8", "r64-i8c", "r64-nibc", "r64-nib-fold",
            "r64-nibc-fold", "dual-r32-nib", "dual-r64-nib", "r32-i8c",
            "r64-nib-x16", "r64-nib-u4", "r64-nibc2", "r64-nib-fold2",
            "r32-i8c2", "r64-nib-x16-u4", "r64-nibc-x16", "r64-nib-fold2-x16"]

if "DONE" not in log:
    fails.append("missing DONE")
for line in log.splitlines():
    if line.startswith("check_"):
        for m in re.finditer(r"=(\d+)\b", line.split("bad", 1)[-1]):
            if int(m.group(1)) != 0:
                fails.append(line)
    if line.startswith("compare "):
        var = re.search(r"variant=(\S+)", line).group(1)
        diff = float(re.search(r"max_abs_diff=([0-9.e+-]+)", line).group(1))
        bad = int(re.search(r"bad_bits=(\d+)", line).group(1))
        if var in FOLD:
            if diff > 1e-5:
                fails.append(line)
        elif bad != 0 or diff != 0.0:
            fails.append(line)
for v in VARIANTS:
    if not re.search(rf"^bench attn_q variant={re.escape(v)} ", log, re.M):
        fails.append(f"missing bench attn_q {v}")
    if v != "r64-nib" and not re.search(
            rf"^bench stream_q4_28xattn_q variant={re.escape(v)} ", log, re.M):
        fails.append(f"missing bench stream {v}")
if len(re.findall(r"^bench stream_q4_28xattn_q variant=r64-nib ", log, re.M)) < 16:
    fails.append("missing stream r64-nib anchors")

if fails:
    print("CHECK FAIL")
    for f in sorted(set(fails)):
        print(" ", f)
    sys.exit(1)
print("CHECK PASS")
