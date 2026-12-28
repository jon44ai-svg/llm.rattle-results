#!/usr/bin/env python3
"""Verify a perf_decode_next run log: oracle + compare bad_bits all 0,
expected bench/paired lines present, slice-meta16-u8 paired median
ratio > 1 on attn_q/ffn_gate/stream28, no simplify notes in build.log."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
log = Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "rattle.txt").read_text()
fails = []

if "DONE" not in log:
    fails.append("missing DONE")
for line in log.splitlines():
    if line.startswith(("oracle ", "compare ")):
        m = re.search(r"bad_bits=(\d+)", line)
        if not m or int(m.group(1)) != 0:
            fails.append(line)
        m = re.search(r"max_abs_diff=([0-9.e+-]+)", line)
        if m and float(m.group(1)) != 0.0:
            fails.append(line)

Q4 = ["2acci-u2", "2acci-u4", "pb-halves-u4", "pb-2acci-u2", "u8",
      "la-u4", "meta16", "pb-excl", "pb-2acci-excl", "meta16-u8",
      "slice-u4", "q16-u4", "i32acc", "slice-u8", "slice-meta16-u8"]
for shape in ["attn_q", "ffn_gate", "stream28_attn_q"]:
    for v in Q4:
        if not re.search(rf"^paired {shape} variant={re.escape(v)} ", log, re.M):
            fails.append(f"missing paired {shape} {v}")
for shape in ["ffn_down", "token_embd"]:
    for v in ["pb", "pb-excl", "q16"]:
        if not re.search(rf"^paired {shape} variant={v} ", log, re.M):
            fails.append(f"missing paired {shape} {v}")
for shape in ["attn_q", "ffn_gate", "stream28_attn_q"]:
    m = re.search(rf"^paired {shape} variant=slice-meta16-u8 "
                  rf"ratio_best_round=[\d.]+ ratio_median_round=([\d.]+)",
                  log, re.M)
    if not m or float(m.group(1)) <= 1.0:
        fails.append(f"slice-meta16-u8 paired median <= 1 on {shape}")

build_log = (HERE / "build.log").read_text()
if "simplify" in build_log:
    fails.append("simplify note in build.log")

if fails:
    print("CHECK FAIL")
    for f in sorted(set(fails)):
        print(" ", f)
    sys.exit(1)
print("CHECK PASS")
