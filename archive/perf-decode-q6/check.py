#!/usr/bin/env python3
"""Verify a perf_decode_q6 run log: exact-T lines all bad=0, fold
D/a exact, matvec compares bit-identical (fold: small f32 diff),
expected bench/pair lines present for all 23 variants."""
import re
import sys
from pathlib import Path

VARIANTS = ["r32-i8", "r32-i8-u4", "r32-i8-u8", "r32-i8-4acc",
            "r32-i8-2acci", "r32-i8-presplat", "dual-r32-i8", "r16-i8",
            "dual-r16-i8", "r64-i8", "r64-i8-u4", "r64-i8-4acc",
            "r32-i8-aos", "r32-i8-s16", "r32-fold", "r64-lohi-x16",
            "r64-lohi-b8", "r32-lohi-x16", "r64-lohi-x16-u2", "r32-i8-2acci-u4",
            "r32-i8-2acci-j2", "dual-r32-i8-2acci", "r32-i8-s16-2acci"]

log = Path(sys.argv[1] if len(sys.argv) > 1 else "rattle.txt").read_text()
fails = []
if "DONE" not in log:
    fails.append("missing DONE")
for line in log.splitlines():
    if line.startswith(("check_t ", "check_t_sampled ")):
        m = re.search(r"bad=(\d+)$", line)
        if not m or int(m.group(1)) != 0:
            fails.append(line)
    if line.startswith("check_fold "):
        for field in ("bad_d", "bad_a"):
            m = re.search(rf"{field}=(\d+)", line)
            if not m or int(m.group(1)) != 0:
                fails.append(line)
    if line.startswith("compare "):
        m = re.search(r"max_abs_diff=([0-9.e+-]+)", line)
        bad = re.search(r"bad_bits=(\d+)", line)
        if "variant=r32-fold" in line:
            if not m or float(m.group(1)) > 1e-4:
                fails.append(line)
        elif not m or float(m.group(1)) != 0.0 or not bad \
                or int(bad.group(1)) != 0:
            fails.append(line)
for v in VARIANTS:
    if not re.search(rf"^bench ffn_down variant={re.escape(v)} ", log, re.M):
        fails.append(f"missing bench ffn_down {v}")
    if v != "r32-i8":
        if not re.search(rf"^bench token_embd variant={re.escape(v)} ",
                         log, re.M):
            fails.append(f"missing bench token_embd {v}")
        if not re.search(rf"^pair token_embd variant={re.escape(v)} ",
                         log, re.M):
            fails.append(f"missing pair token_embd {v}")
# exact-T coverage: ffn 3 act sets x 22 variants, token sampled 22
n_ffn = len(re.findall(r"^check_t acts=", log, re.M))
if n_ffn != 3 * 22:
    fails.append(f"check_t lines {n_ffn} != 66")
n_tok = len(re.findall(r"^check_t_sampled ", log, re.M))
if n_tok != 22:
    fails.append(f"check_t_sampled lines {n_tok} != 22")

if fails:
    print("CHECK FAIL")
    for f in sorted(set(fails)):
        print(" ", f)
    sys.exit(1)
print("CHECK PASS")
