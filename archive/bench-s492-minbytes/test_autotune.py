#!/usr/bin/env python3
"""Selector unit tests (synthetic summaries, no bench)."""
from autotune import select


def summ(dec, pp=1.0):
    return {"dec": {"paired_vs_def_median": dec},
            "pp": {"paired_vs_def_median": pp}}


def base(aa=1.01):
    return {"t1": summ(0.85), "t2def": summ(1.0),
            "t2min1300k": summ(aa), "t2min0": summ(1.0),
            "t2min700k": summ(1.0), "t2min2m": summ(0.95)}


# Clear win picks the winner.
s = base(); s["t2min700k"] = summ(1.12)
assert select(s)["pick"] == "t2min700k"
# Sub-margin win keeps default.
s = base(); s["t2min700k"] = summ(1.02)
assert select(s)["pick"] == "t2def"
# Prefill regression vetoes a decode win.
s = base(); s["t2min0"] = summ(1.15, pp=0.90)
out = select(s)
assert out["pick"] == "t2def" and "veto" in out["verdicts"]["t2min0"]
# Wide A/A spread widens the margin past a 6% "win".
s = base(aa=1.08); s["t2min700k"] = summ(1.06)
out = select(s)
assert out["pick"] == "t2def" and abs(out["margin"] - 0.08) < 1e-9
# Best of two clearing candidates wins.
s = base(); s["t2min0"] = summ(1.09); s["t2min700k"] = summ(1.12)
assert select(s)["pick"] == "t2min700k"
# Noisy A/A (>5%) abstains even against a huge "win".
s = base(aa=1.08); s["t2min700k"] = summ(1.20)
out = select(s)
assert out["pick"] == "t2def" and out["abstained"]
print("test_autotune: 6/6 ok")
