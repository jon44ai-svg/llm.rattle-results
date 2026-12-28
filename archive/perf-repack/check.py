#!/usr/bin/env python3
"""Verify a perf_repack run log: exactness lines all zero-bad, matvec
compares bit-identical, expected bench/convert lines present."""
import re
import sys
from pathlib import Path

log = Path(sys.argv[1] if len(sys.argv) > 1 else "rattle.txt").read_text()
fails = []

if "DONE" not in log:
    fails.append("missing DONE")
for line in log.splitlines():
    if line.startswith("check_"):
        for m in re.finditer(r"bad(?:\s+\S+)?=(\d+)", line):
            if int(m.group(1)) != 0:
                fails.append(line)
        # check_q4_sm has several bad fields in one line
        for m in re.finditer(r"=(0|[1-9]\d*)\b", line.split("bad", 1)[-1]):
            if int(m.group(1)) != 0:
                fails.append(line)
    if line.startswith("compare "):
        m = re.search(r"bad_bits=(\d+)", line)
        if not m or int(m.group(1)) != 0:
            fails.append(line)
        m = re.search(r"max_abs_diff=([0-9.e+-]+)", line)
        if not m or float(m.group(1)) != 0.0:
            fails.append(line)

expected_bench = [
    ("attn_q", v) for v in
    ["int-simd", "r1-u8", "r16-u8", "r32-u8", "r32-nib", "r1-meta", "r64-u8", "r64-nib"]
] + [
    ("stream_q4_28xattn_q", v) for v in
    ["int-simd", "r1-u8", "r16-u8", "r32-u8", "r32-nib", "r1-meta", "r64-u8", "r64-nib"]
] + [
    ("ffn_down", v) for v in ["int-simd", "r1-i8", "r32-i8"]
] + [
    ("token_embd", v) for v in ["int-simd", "r1-i8", "r32-i8", "r64-i8"]
]
for name, variant in expected_bench:
    if not re.search(rf"^bench {name} variant={re.escape(variant)} ", log, re.M):
        fails.append(f"missing bench {name} {variant}")

if fails:
    print("CHECK FAIL")
    for f in sorted(set(fails)):
        print(" ", f)
    sys.exit(1)
print("CHECK PASS")
