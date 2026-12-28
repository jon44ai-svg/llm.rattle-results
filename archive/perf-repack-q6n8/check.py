#!/usr/bin/env python3
"""CHECK PASS iff: every check line bad_bits=0, bad_vs_control=0,
max_abs=0; bench checksums identical across variants per (tensor,t);
and build.log has no simplify-refusal note for the new rep_q6_* fns
(no-ship gate from perf-next). Usage: python3 check.py run1.txt [...]"""
import pathlib, re, sys

here = pathlib.Path(__file__).parent
ok = True

build_log = here / "build.log"
if build_log.exists():
    notes = [l for l in build_log.read_text().splitlines()
             if "simplif" in l.lower()]
    bad = [l for l in notes if "rep_q6_" in l or "matmat_rep_q6" in l]
    print(f"build.log: {len(notes)} simplify notes total, "
          f"{len(bad)} for rep_q6_*/matmat_rep_q6")
    for l in notes:
        print(f"  note: {l}")
    if bad:
        print("FAIL simplify-refusal gate (no-ship)")
        ok = False
else:
    print("build.log missing: FAIL")
    ok = False

for path in sys.argv[1:]:
    lines = open(path).read().splitlines()
    checks = [l for l in lines if l.startswith("check ")]
    benches = [l for l in lines if l.startswith("bench ")]
    if len(checks) != 32 or len(benches) != 32:
        print(f"{path}: FAIL counts check={len(checks)} bench={len(benches)} (want 32/32)")
        ok = False
    for l in checks:
        m = re.search(r"bad_bits=(\d+)/\d+ bad_vs_control=(\d+) max_abs=([0-9.e+-]+)", l)
        if not m or int(m.group(1)) != 0 or int(m.group(2)) != 0 or float(m.group(3)) != 0.0:
            print(f"{path}: FAIL {l}")
            ok = False
    groups = {}
    for l in benches:
        m = re.match(r"bench (\S+) variant=\S+ rows=\d+ cols=\d+ t=(\d+) .*checksum=(\S+)", l)
        if not m:
            print(f"{path}: FAIL unparsed {l}")
            ok = False
            continue
        groups.setdefault((m.group(1), m.group(2)), set()).add(m.group(3))
    for k, v in groups.items():
        if len(v) != 1:
            print(f"{path}: FAIL checksum mismatch {k}: {v}")
            ok = False
    print(f"{path}: {len(checks)} checks, {len(benches)} benches, groups={len(groups)}")
print("CHECK PASS" if ok else "CHECK FAIL")
sys.exit(0 if ok else 1)
