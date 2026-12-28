#!/usr/bin/env python3
"""s535: sampler temperature quality KL from s430 committed artifacts only.

KL_T between softmax(ggml_lp/T) and softmax(ours_lp/T), top-20 truncation
cost, support mismatch, and f32 shipped-sampler arithmetic KL.
No engine/ggml runs, no downloads.
"""
import json, math, statistics, struct, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
rows = {r["pos"]: r for r in json.load(open(ROOT / "quality-kl/results.json"))["rows"]}

blocks = {}
cur = None
for line in open(ROOT / "quality-kl/raw_top1000.txt"):
    line = line.strip()
    if line.startswith("pos "):
        cur = int(line.split()[1]); blocks[cur] = {}
    elif line.startswith(("ggml_top1000", "ours_top1000")):
        side, rest = line.split(" ", 1)
        blocks[cur][side.split("_")[0]] = {
            int(t): float(lp) for t, lp in (p.rsplit(":", 1) for p in rest.split())}
assert len(blocks) == 32 and all(len(b["ggml"]) == 1000 and len(b["ours"]) == 1000
                                for b in blocks.values())

VOCAB = 151936
EOS = {151643, 151645}
def masked(tok):  # control 151643-151656,151659-151664; unused 151669-151935
    if tok in EOS: return False
    return (151643 <= tok <= 151656) or (151659 <= tok <= 151664) or tok >= 151669

def softmax_T(lp_dict, T, support):
    mx = max(lp_dict[t] for t in support)
    w = {t: math.exp((lp_dict[t] - mx) / T) for t in support}
    z = sum(w.values())
    return {t: v / z for t, v in w.items()}, z, mx

def kl(p, q, support):
    return sum(p[t] * math.log(p[t] / q[t]) for t in support if p[t] > 0)

TEMPS = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
print("== KL_T union-renorm (missing lp imputed at floor; bracket floor-2) ==")
klT = {T: {} for T in TEMPS}; klT_lo = {T: {} for T in TEMPS}
tail_bound = {T: {} for T in TEMPS}
for T in TEMPS:
    for pos, b in sorted(blocks.items()):
        g, o = b["ggml"], b["ours"]
        union = sorted(set(g) | set(o))
        gf, of = min(g.values()), min(o.values())
        for imp, store in ((0.0, klT), (2.0, klT_lo)):
            gi = {t: g.get(t, gf - imp) for t in union}
            oi = {t: o.get(t, of - imp) for t in union}
            p, _, _ = softmax_T(gi, T, union)
            q, _, _ = softmax_T(oi, T, union)
            store[T][pos] = kl(p, q, union)
        # tail-mass upper bound at T (per side, worst of two)
        bounds = []
        for side, d, fl in (("ggml", g, gf), ("ours", o, of)):
            head = sum(math.exp(lp / T) for lp in d.values())
            if T < 1.0:  # exp(lp/T) <= exp(lp)*exp(fl*(1/T-1)) for lp<=fl<0
                tail = rows[pos][f"tail1000_{side}"] * math.exp(fl * (1.0 / T - 1.0))
            elif T == 1.0:
                tail = rows[pos][f"tail1000_{side}"]
            else:  # loose count*floor bound
                tail = (VOCAB - 1000) * math.exp(fl / T)
            bounds.append(tail / (head + tail))
        tail_bound[T][pos] = max(bounds)
    vals = [klT[T][p] for p in sorted(blocks)]
    lo = [klT_lo[T][p] for p in sorted(blocks)]
    tb = [tail_bound[T][p] for p in sorted(blocks)]
    top4 = sum(sorted(vals, reverse=True)[:4]) / sum(vals)
    argmax = max(klT[T], key=klT[T].get)
    print(f"T={T}: mean={statistics.mean(vals):.4f} median={statistics.median(vals):.4f} "
          f"max={max(vals):.4f}@pos{argmax} top4share={top4:.3f} "
          f"mean_floor-2={statistics.mean(lo):.4f} tailbound_mean={statistics.mean(tb):.4f} "
          f"tailbound_max={max(tb):.4f}")
print(f"exact T=1 (s430): mean={statistics.mean(r['kl_ggml_ours'] for r in rows.values()):.4f}")

print("\n== top-20 sampler truncation (mask applied, EOS allowed) ==")
for T in (0.5, 0.7, 1.0):
    mass_o, mass_g, kl_o_full, kl_g_full, mismatch = [], [], [], [], 0
    masked_in_top20 = 0
    for pos, b in sorted(blocks.items()):
        g, o = b["ggml"], b["ours"]
        union = sorted(set(g) | set(o))
        gf, of = min(g.values()), min(o.values())
        gi = {t: g.get(t, gf) for t in union}
        oi = {t: o.get(t, of) for t in union}
        p_full, _, _ = softmax_T(gi, T, union)   # ggml full approx
        q_full, _, _ = softmax_T(oi, T, union)   # ours full approx
        top_o_raw = sorted(o, key=lambda t: (-o[t], t))[:20]
        top_g_raw = sorted(g, key=lambda t: (-g[t], t))[:20]
        masked_in_top20 += sum(masked(t) for t in top_o_raw + top_g_raw)
        top_o = [t for t in sorted(o, key=lambda t: (-o[t], t)) if not masked(t)][:20]
        top_g = [t for t in sorted(g, key=lambda t: (-g[t], t)) if not masked(t)][:20]
        if set(top_o) != set(top_g): mismatch += 1
        q20, _, _ = softmax_T(oi, T, top_o)
        p20, _, _ = softmax_T(gi, T, top_g)
        mass_o.append(sum(q_full[t] for t in top_o))
        mass_g.append(sum(p_full[t] for t in top_g))
        kl_o_full.append(kl(q20, p_full, top_o))
        kl_g_full.append(kl(p20, q_full, top_g))
    print(f"T={T}: ours_top20_mass mean={statistics.mean(mass_o):.4f} min={min(mass_o):.4f} "
          f"ggml_top20_mass mean={statistics.mean(mass_g):.4f} min={min(mass_g):.4f} "
          f"KL(ours20||ggml_full) mean={statistics.mean(kl_o_full):.4f} "
          f"median={statistics.median(kl_o_full):.4f} max={max(kl_o_full):.4f} "
          f"KL(ggml20||ours_full) mean={statistics.mean(kl_g_full):.4f} "
          f"support_mismatch={mismatch}/32 masked_in_raw_top20={masked_in_top20}")

print("\n== f32 shipped sampler arithmetic (ours top-20, exp=f64->f32) ==")
def f32(x): return struct.unpack('f', struct.pack('f', x))[0]
for T in (0.5, 0.7, 1.0):
    kls, kls_r = [], []
    for pos, b in sorted(blocks.items()):
        o = b["ours"]
        top = [t for t in sorted(o, key=lambda t: (-o[t], t)) if not masked(t)][:20]
        vals = [f32(o[t]) for t in top]; mx = vals[0]; Tf = f32(T)
        denom = f32(0.0)
        for v in vals:
            denom = f32(denom + f32(math.exp(f32(f32(v - mx) / Tf))))
        cum, cums = f32(0.0), []
        for v in vals:
            cum = f32(cum + f32(f32(math.exp(f32(f32(v - mx) / Tf))) / denom))
            cums.append(cum)
        p_imp, prev = [], 0.0
        for c in cums:
            cc=min(c,1.0); p_imp.append(max(cc-prev,0.0)); prev=cc
        p_imp[-1] += max(1.0 - prev, 0.0)  # fallback cand_id[m-1]
        # 24-bit r: r in {0..2^24-1}/2^24, pick first cum > r
        p_r, prev_n = [], 0
        for c in cums:
            n = min(math.ceil(c * 16777216), 16777216) if c > 0 else 0
            # count of r-grid points < c  == ceil(c*2^24) unless c*2^24 integer
            if c * 16777216 == int(c * 16777216): n = int(c * 16777216)
            p_r.append(max(n - prev_n, 0) / 16777216); prev_n = n
        p_r[-1] += max(1.0 - prev_n / 16777216, 0.0)
        exact, _, _ = softmax_T(o, T, top)
        pe = [exact[t] for t in top]
        kls.append(sum(p * math.log(p / e) for p, e in zip(p_imp, pe) if p > 0))
        kls_r.append(sum(p * math.log(p / e) for p, e in zip(p_r, pe) if p > 0))
    print(f"T={T}: KL_f32 max={max(kls):.3e} mean={statistics.mean(kls):.3e} "
          f"KL_24bit_r max={max(kls_r):.3e} mean={statistics.mean(kls_r):.3e}")

# entropy / top1 prob at operating temps (ours, union approx)
print("\n== ours entropy & top1 prob vs T (union approx) ==")
for T in TEMPS:
    hs, t1 = [], []
    for pos, b in sorted(blocks.items()):
        o = b["ours"]; union = sorted(set(b["ggml"]) | set(o))
        oi = {t: o.get(t, min(o.values())) for t in union}
        q, _, _ = softmax_T(oi, T, union)
        hs.append(-sum(v * math.log(v) for v in q.values() if v > 0))
        t1.append(max(q.values()))
    print(f"T={T}: H mean={statistics.mean(hs):.3f} top1p mean={statistics.mean(t1):.3f}")
print("PASS")
