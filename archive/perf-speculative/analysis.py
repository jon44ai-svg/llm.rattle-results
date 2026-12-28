#!/usr/bin/env python3
"""s169: break-even math from acceptance.json + verify_cost.json.

c = verify-pass cost in decode steps. Speedup vs plain decode =
tokens_per_round / (coverage*c + (1-coverage)*1)  [no-draft round =
plain decode step; draft lookup cost ~0, hash map over context].
Break-even alpha (iid, full coverage): E=(1-a^(k+1))/(1-a) = c.
v17 bench-fair5 [VM t1]: pp128 64.39, decode 28.45 tok/s, ratio 2.263,
so ideal tlane-rate verify c_ideal(k) = (k+1)*28.45/64.39 = 0.442*(k+1).
"""
import json, os, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
acc = json.load(open(os.path.join(HERE, "acceptance.json")))
vc = json.load(open(os.path.join(HERE, "verify_cost.json")))

print("== verify chunk cost in decode steps (prefill_s * decode_tok_s, same run) [VM t1, contended] ==")
for r in vc:
    cs = [s["prefill_s"] * s["decode_tok_s"] for s in r["samples"]]
    print(f"{r['mode']:10} chunk{r['chunk']:<3} n={r['n']:<4} c={[round(x,1) for x in cs]} median={statistics.median(cs):.1f}")

def breakeven_alpha(c, k):
    if c >= k + 1:
        return None
    lo, hi = 0.0, 0.999999
    for _ in range(80):
        mid = (lo + hi) / 2
        if (1 - mid ** (k + 1)) / (1 - mid) < c:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

print("\n== break-even alpha (iid, full coverage) ==")
print(f"{'c':>6} " + " ".join(f"k={k:<5}" for k in (2, 4, 6, 8)))
for c in (1.2, 1.5, 2.0, 2.21, 3.0, 3.98, 15.0):
    cells = []
    for k in (2, 4, 6, 8):
        a = breakeven_alpha(c, k)
        cells.append(f"{a:.3f} " if a is not None else "  >1  ")
    print(f"{c:6.2f} " + " ".join(cells))
print("c=2.21 = ideal tlane k=4 (5*0.442); c=3.98 = ideal tlane k=8 (9*0.442); c=15 = existing chunk32")

print("\n== implied speedup, measured tok/round + coverage ==")
scenarios = {
    "existing chunk32 c=15": lambda k: 15.0,
    "ideal tlane c=0.442(k+1)": lambda k: 0.442 * (k + 1),
    "optimistic batched c=1.5/2.0": lambda k: 1.5 if k <= 4 else 2.0,
}
for name in ("POOLED_gen", "POOLED_repo", "copy_para", "json_people", "code_fib", "qa_sky"):
    print(f"\n{name}")
    for nk in ("n2k4", "n2k8", "n3k4", "n3k8"):
        m = acc[name]["by_nk"][nk]
        k = int(nk[-1])
        out = []
        for sname, cf in scenarios.items():
            c = cf(k)
            sp = m["tokens_per_round"] / (m["coverage"] * c + (1 - m["coverage"]))
            out.append(f"{sname}: {sp:.3f}x")
        print(f"  {nk} cover={m['coverage']:.3f} alpha={m['alpha_per_drafted']:.3f} "
              f"tok/round={m['tokens_per_round']:.3f} | " + " | ".join(out))
