#!/usr/bin/env python3
"""s537 repetition-penalty probe: exact llama.cpp semantics in f32,
pipeline-order and cost checks against the shipped engine/oracle.

Pure stdlib. Read-only w.r.t. engine/sampler sources (static greps).
"""
import math
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAIL = []


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}")
    if not cond:
        FAIL.append(name)


def validate(penalty, last_n):
    if not isinstance(last_n, int) or isinstance(last_n, bool) or last_n < 0:
        raise ValueError("penalty_last_n must be int >= 0")
    p = f32(penalty)
    if not math.isfinite(p) or p <= 0.0 or not math.isfinite(f32(1.0 / p)):
        raise ValueError("penalty_repeat must be finite and > 0 (reciprocal finite)")
    return p


def apply_penalties(logits, history, penalty=1.0, last_n=64,
                    freq=0.0, present=0.0):
    """llama_sampler_penalties_apply, f32. history = accepted ids
    (prompt + generated), oldest first; window = last `last_n`."""
    p = validate(penalty, last_n)
    out = [f32(x) for x in logits]
    if last_n == 0 or (p == 1.0 and freq == 0.0 and present == 0.0):
        return out
    window = history[-last_n:]
    counts = {}
    for t in window:
        if not isinstance(t, int) or isinstance(t, bool) or not 0 <= t < len(out):
            raise ValueError(f"bad history id {t!r}")
        counts[t] = counts.get(t, 0) + 1
    for t, count in counts.items():
        x = out[t]
        x = f32(x / p) if x > 0 else f32(x * p)   # <=0 multiplies (0 stays 0)
        x = f32(x - f32(f32(count * f32(freq)) + f32(present if count > 0 else 0.0)))
        out[t] = x
    return out


def argmax(xs):
    return max(range(len(xs)), key=lambda i: (xs[i], -i))


# ---- H1: absent today -------------------------------------------------
oracle = (ROOT / "sampler/reference.py").read_text()
engine = (ROOT / "engine-v19-kvauto/engine.rt").read_text()
check("H1 oracle has no penalty", "penalt" not in oracle and "repeat" not in oracle)
check("H1 engine has no penalty CLI/state",
      "penalt" not in engine and "--repeat" not in engine)
check("H1 sample_token signature has no history",
      "fn sample_token(logits: &[f32], mask: &[u8], temp: f32, top_k: usize,"
      in engine)
base = [2.0, -1.0, 0.5]
check("H1 disabled (1.0) bit-identical",
      apply_penalties(base, [0, 1, 2], 1.0, 64) == [f32(x) for x in base])
check("H1 disabled (last_n=0) bit-identical",
      apply_penalties(base, [0, 1, 2], 1.5, 0) == [f32(x) for x in base])

# ---- H2: exact semantics ----------------------------------------------
r = apply_penalties([2.0, -2.0, 0.0, 3.0], [0, 1, 2], penalty=1.25, last_n=64)
check("H2 sign rule pos/neg/zero, untouched id",
      r == [f32(2.0 / 1.25), f32(-2.0 * 1.25), 0.0, 3.0], str(r))
naive = f32(-2.0 / 1.25)
check("H2 naive divide would boost negative (the bug llama avoids)",
      naive > -2.0 and r[1] < -2.0, f"naive={naive} correct={r[1]}")
once = apply_penalties([2.0], [0], 1.1, 64)
thrice = apply_penalties([2.0], [0, 0, 0], 1.1, 64)
check("H2 repeat count-independent", once == thrice, f"{once} vs {thrice}")
fr = apply_penalties([2.0], [0, 0, 0], 1.0, 64, freq=0.1, present=0.5)
check("H2 freq+presence additive after, count-scaled",
      fr == [f32(2.0 - f32(f32(3 * f32(0.1)) + f32(0.5)))], str(fr))
win = apply_penalties([2.0, 2.0], [0, 1, 1, 1], penalty=2.0, last_n=2)
check("H2 token leaving window unpenalized", win == [2.0, 1.0], str(win))
boost = apply_penalties([2.0, -2.0], [0, 1], penalty=0.5, last_n=64)
check("H2 penalty<1 boosts repeats", boost == [4.0, -1.0], str(boost))
for bad in (0.0, -1.0, math.nan, math.inf, 1e-45):  # last: reciprocal overflows f32
    try:
        apply_penalties([1.0], [0], bad, 64)
        check(f"H2 reject penalty={bad}", False)
    except (ValueError, OverflowError):
        check(f"H2 reject penalty={bad}", True)
try:
    apply_penalties([1.0], [0], 1.1, -1)
    check("H2 reject last_n=-1 (CLI level)", False)
except ValueError:
    check("H2 reject last_n=-1 (CLI level)", True)
inf_r = apply_penalties([math.inf, -math.inf], [0, 1], 1.1, 64)
check("H2 +/-inf preserved (masked tokens stay masked)",
      inf_r == [math.inf, -math.inf], str(inf_r))

# ---- H3: order ---------------------------------------------------------
# top_k=1: penalize-first admits id1; truncate-first keeps only id0.
logits, hist = [2.0, 1.9, 0.0], [0]
pen_first_top1 = argmax(apply_penalties(logits, hist, 1.1, 64))
trunc_first = [logits[0]]  # top-1 before penalty
check("H3 penalty before top_k changes survivor",
      pen_first_top1 == 1 and argmax(trunc_first) == 0)
# temp commutes (exact here, f32 rounding aside in general)
a = [f32(x / 0.7) for x in apply_penalties(logits, hist, 1.1, 64)]
b = apply_penalties([f32(x / 0.7) for x in logits], hist, 1.1, 64)
check("H3 temp order argmax-invariant", argmax(a) == argmax(b) == 1,
      f"{a} vs {b}")
check("H3 greedy sees penalized logits (flip)",
      argmax(logits) == 0 and pen_first_top1 == 1)

# ---- H4: effect size ---------------------------------------------------
for p, flips in ((1.05, False), (1.1, True), (1.2, True)):
    got = argmax(apply_penalties([2.0, 1.9], [0], p, 64))
    check(f"H4 pos loop 2.0 vs 1.9 penalty={p} flips={flips}",
          (got == 1) == flips, f"penalized={apply_penalties([2.0,1.9],[0],p,64)}")
check("H4 threshold is 2/1.9=1.05263", abs(2.0 / 1.9 - 1.0526315789) < 1e-9)
neg = apply_penalties([-1.0, -1.05], [0], 1.1, 64)
check("H4 neg loop -1.0 vs -1.05 penalty=1.1 flips", argmax(neg) == 1, str(neg))
tie = apply_penalties([-1.05, -1.0], [1], 1.05, 64)  # repeated id1 -> -1.05 tie
check("H4 exact tie -> lowest id (repeated loses if higher id)",
      tie[0] == tie[1] and argmax(tie) == 0, str(tie))
# EOS in window penalized, no exemption (im_end=151645 in prev turn)
eos_logits = [0.0] * 151646
eos_logits[151645] = 2.0
eos_logits[10] = 1.9
r = apply_penalties(eos_logits, [151645], 1.1, 64)
check("H4 EOS penalized like any token (stop delayed)",
      r[151645] == f32(2.0 / f32(1.1)) and argmax(r) == 10)

# ---- H5: cost / integration fence --------------------------------------
vocab, last_n = 151936, 64
check("H5 scatter touches <=64 vs vocab scan",
      vocab / last_n == 2374.0, f"ratio={vocab/last_n:.0f}x")
check("H5 logits materialization 0.58 MiB",
      abs(vocab * 4 / 2**20 - 0.5796) < 0.001, f"{vocab*4/2**20:.4f} MiB")
check("H5 fused greedy takes additive mask_bias only",
      "argmax_r32_q6(&store.q6[wout.rep_idx]," in engine
      and "&mask_bias" in engine)
# additive-bias impossibility: required bias depends on raw logit
bias_at_2 = apply_penalties([2.0], [0], 1.1, 64)[0] - 2.0
bias_at_4 = apply_penalties([4.0], [0], 1.1, 64)[0] - 4.0
check("H5 no fixed additive bias expresses it",
      bias_at_2 != bias_at_4, f"bias(2.0)={bias_at_2:.4f} bias(4.0)={bias_at_4:.4f}")

# ---- H6: f32 vs f64 ------------------------------------------------------
# find a near-tie where f64 and f32 penalized values order differently
# vs a fixed alternative, or at minimum differ in value.
x, p = 1.0 + 2**-24, 1.1
check("H6 f32 rounding is observable",
      f32(f32(x) / f32(p)) != x / p,
      f"f32={f32(f32(x)/f32(p))!r} f64={x/p!r}")
golden = apply_penalties([2.0, -2.0, 0.0, 1.9], [0, 1, 2], 1.1, 64)
print("golden penalty=1.1 hist=[0,1,2] logits=[2,-2,0,1.9] ->",
      [f"{v:.8g}" for v in golden])

print(f"\n{'ALL PASS' if not FAIL else 'FAILURES: ' + str(FAIL)}")
sys.exit(1 if FAIL else 0)
