#!/usr/bin/env python3
"""CHECK PASS iff every check line bad_bits=0/max_abs=0 and bench
checksums identical across variants per (tensor,t). Usage:
python3 check.py run1.txt [run2.txt ...]"""
import re, sys
ok = True
for path in sys.argv[1:]:
    lines = open(path).read().splitlines()
    checks = [l for l in lines if l.startswith("check ")]
    benches = [l for l in lines if l.startswith("bench ")]
    if len(checks) not in (24, 33, 45, 54) or len(benches) != len(checks):
        print(f"{path}: FAIL counts check={len(checks)} bench={len(benches)} (want 24 fast / 45 all)")
        ok = False
    for l in checks:
        m = re.search(r"bad_bits=(\d+)/\d+ max_abs=([0-9.e+-]+)", l)
        if not m or int(m.group(1)) != 0 or float(m.group(2)) != 0.0:
            print(f"{path}: FAIL {l}"); ok = False
    groups = {}
    for l in benches:
        m = re.match(r"bench (\S+) variant=\S+ rows=\d+ cols=\d+ t=(\d+) .*checksum=(\S+)", l)
        if not m:
            print(f"{path}: FAIL unparsed {l}"); ok = False; continue
        groups.setdefault((m.group(1), m.group(2)), set()).add(m.group(3))
    for k, v in groups.items():
        if len(v) != 1:
            print(f"{path}: FAIL checksum mismatch {k}: {v}"); ok = False
    print(f"{path}: {len(checks)} checks, {len(benches)} benches, groups={len(groups)}")
print("CHECK PASS" if ok else "CHECK FAIL")
sys.exit(0 if ok else 1)
