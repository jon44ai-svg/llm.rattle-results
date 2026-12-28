#!/usr/bin/env python3
"""s492 min-bytes autotune selector (pure policy).

Input: paired-median decode/prefill ratios vs the default
class (min_bytes=1500000, 85 par/step) per candidate class,
plus the A/A spread measured from a same-class twin probe
(1300000 vs 1500000). Pick a non-default class only if its
decode median beats default by more than
margin = max(3%, A/A spread) and its prefill median is
>= 0.97x default. Otherwise keep the default: autotune
can cost a probe, never chase noise into a worse setting.
Candidates are equivalence-class representatives only
(see README table); probing a continuum is wasted work.
"""
import json
import os
import sys

DEFAULT = "t2def"
AA_TWIN = "t2min1300k"
MIN_MARGIN = 0.03
PREFILL_GUARD = 0.97
# Post-hoc hardening (s492 run1/run2, disclosed in README):
# if the A/A twin itself is off by >5%, the probe window
# is too noisy to trust any candidate median — abstain
# outright instead of merely widening the margin (run1's
# min1200k 1.251 median would have cleared a widened
# margin had its noisy prefill median not vetoed it).
AA_ABSTAIN = 0.05


def select(summary, default=DEFAULT, aa_twin=AA_TWIN):
    """summary: {name: {"dec": {"paired_vs_def_median": x},
    "pp": {"paired_vs_def_median": y}}}. Returns dict with
    pick, margin, aa_spread, and per-candidate verdicts."""
    aa_spread = abs(
        summary[aa_twin]["dec"]["paired_vs_def_median"] - 1.0)
    margin = max(MIN_MARGIN, aa_spread)
    if aa_spread > AA_ABSTAIN:
        return {"pick": default, "margin": margin,
                "aa_spread": aa_spread, "abstained": True,
                "verdicts": {"*": f"abstain: A/A spread "
                             f"{aa_spread:.3f} > {AA_ABSTAIN}"}}
    verdicts = {}
    best = None
    for name, entry in summary.items():
        if name in (default, aa_twin, "t1"):
            continue
        dec = entry["dec"]["paired_vs_def_median"]
        pp = entry["pp"]["paired_vs_def_median"]
        if pp < PREFILL_GUARD:
            verdicts[name] = f"veto prefill {pp:.3f} < {PREFILL_GUARD}"
        elif dec <= 1.0 + margin:
            verdicts[name] = (
                f"sub-margin decode {dec:.3f} <= {1 + margin:.3f}")
        else:
            verdicts[name] = f"clears margin decode {dec:.3f}"
            if best is None or dec > best[1]:
                best = (name, dec)
    return {"pick": best[0] if best else default,
            "margin": margin, "aa_spread": aa_spread,
            "abstained": False, "verdicts": verdicts}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        here, "sweep.json")
    summary = json.load(open(path))["summary"]
    out = select(summary)
    print(f"aa_spread={out['aa_spread']:.4f} "
          f"margin={out['margin']:.4f} pick={out['pick']}")
    for name, verdict in sorted(out["verdicts"].items()):
        print(f"  {name}: {verdict}")


if __name__ == "__main__":
    main()
