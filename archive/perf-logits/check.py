#!/usr/bin/env python3
"""Verify perf-logits runs: generation untouched vs engine-v12,
capture alignment, r64-nib row verification, bench direction."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
Q1_IDS = [785, 6722, 315, 9625, 374, 3070, 59604, 334, 13, 151645]
PP128_GEN_SHA = "6f9867799d6f"  # engine-v12 bench, gen128


def main():
    data = json.load(open(os.path.join(HERE, "results.json")))
    runs = data["runs"]
    bad = []
    for name, r in runs.items():
        if r["rc"] != 0:
            bad.append(f"{name} rc={r['rc']}")
        if r["verify_max_abs_diff"] != 0.0:
            bad.append(f"{name} verify diff {r['verify_max_abs_diff']}")
        s = r["summary"]
        if s["arg6_eq_gen"] != s["caps"]:
            bad.append(f"{name} arg6_eq_gen {s['arg6_eq_gen']} "
                       f"!= caps {s['caps']}")
        if name.startswith("q1_") and r["gen_ids"] != Q1_IDS:
            bad.append(f"{name} gen ids {r['gen_ids']} != v12 Q1")
        if name.startswith("pp128_") and r["gen_sha"] != PP128_GEN_SHA:
            bad.append(f"{name} gen_sha {r['gen_sha']} != v12 pp128")
    for name in ("pp128_qkx2_1", "q1_qkx2_1", "pp128_qkx2_2",
                 "q1_qkx2_2", "pp128_qkx2_3"):
        if runs[name]["bench"]["ratio_median"] <= 1.0:
            bad.append(f"{name} bench ratio <= 1")
    if bad:
        print("CHECK FAIL")
        for b in bad:
            print(" ", b)
        return 1
    print(f"CHECK PASS ({len(runs)} runs; gen ids = engine-v12, "
          "arg6_eq_gen=caps, q4rep rows bit-exact, ratio>1)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
