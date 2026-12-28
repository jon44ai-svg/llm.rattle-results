#!/usr/bin/env python3
"""s514: KL position outliers from s430 committed artifacts only."""
import json, math, statistics, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
rows = json.load(open(ROOT / "quality-kl/results.json"))["rows"]
ids = json.loads(open(ROOT / "quality-kl/ggml_ids.txt").read())

def spearman(xs, ys):
    def ranks(v):
        s = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0]*len(v); i = 0
        while i < len(v):
            j = i
            while j+1 < len(v) and v[s[j+1]] == v[s[i]]: j += 1
            for k in range(i, j+1): r[s[k]] = (i+j)/2 + 1
            i = j+1
        return r
    rx, ry = ranks(xs), ranks(ys); n = len(xs)
    mx, my = sum(rx)/n, sum(ry)/n
    num = sum((a-mx)*(b-my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a-mx)**2 for a in rx) * sum((b-my)**2 for b in ry))
    return num/den

kl = [r["kl_ggml_ours"] for r in rows]
order = sorted(rows, key=lambda r: -r["kl_ggml_ours"])
total = sum(kl); mean = total/len(kl); med = statistics.median(kl)
print(f"n={len(rows)} mean={mean:.4f} median={med:.4f} max={max(kl):.4f} "
      f"p75={sorted(kl)[23]:.4f} sum={total:.4f}")
for k in (1, 2, 4, 8):
    topk = sum(r["kl_ggml_ours"] for r in order[:k])
    trimmed = (total-topk)/(len(kl)-k)
    print(f"top{k}: share={topk/total:.3f} trimmed_mean_drop{k}={trimmed:.4f} "
          f"ratio_to_mean={trimmed/mean:.3f}")
print("positions KL>0.1:", [(r["pos"], round(r["kl_ggml_ours"],4)) for r in order if r["kl_ggml_ours"]>0.1])
print("positions KL>3xmedian:", [(r["pos"], round(r["kl_ggml_ours"],4)) for r in order if r["kl_ggml_ours"]>3*med])
print("KL<=0.01 count:", sum(1 for x in kl if x <= 0.01), " KL<=0.02:", sum(1 for x in kl if x <= 0.02))

dent = [r["entropy_ours"]-r["entropy_ggml"] for r in rows]
print(f"rho(KL,dEntropy)={spearman(kl,dent):.3f}  dEntropy mean={sum(dent)/len(dent):+.4f}")
print(f"rho(KL,entropy_ggml)={spearman(kl,[r['entropy_ggml'] for r in rows]):.3f}")
print(f"rho(KL,top20_overlap)={spearman(kl,[r['top20_overlap'] for r in rows]):.3f}")
print(f"rho(KL,pos)={spearman(kl,[r['pos'] for r in rows]):.3f}")
print(f"rho(KL,tail1000_ggml)={spearman(kl,[r['tail1000_ggml'] for r in rows]):.3f}")
print(f"rho(KL,max_abs_dlogprob_top20)={spearman(kl,[r['max_abs_dlogprob_top20union'] for r in rows]):.3f}")
print(f"rho(KL,nll_ggml)={spearman(kl,[r['nll_ggml'] for r in rows]):.3f}")

top4 = order[:4]
print("\ntop4 detail:")
for r in top4:
    print(f" pos{r['pos']} KL={r['kl_ggml_ours']:.4f} KLrev={r['kl_ours_ggml']:.4f} "
          f"top1 {r['top1_ggml']}->{r['top1_ours']} agree={r['top1_agree']} ov20={r['top20_overlap']} "
          f"H_g={r['entropy_ggml']:.3f} H_o={r['entropy_ours']:.3f} dH={r['entropy_ours']-r['entropy_ggml']:+.3f} "
          f"tail1k_g={r['tail1000_ggml']:.4f} tail1k_o={r['tail1000_ours']:.4f} "
          f"nll_g={r['nll_ggml']:.3f} nll_o={r['nll_ours']:.3f} dnll={r['nll_ours']-r['nll_ggml']:+.3f} "
          f"target={r['target']} ctx_tail_ids={ids[max(0,r['pos']-5):r['pos']]}")
print(f"top4 top1 flips: {sum(1 for r in top4 if not r['top1_agree'])}/4; "
      f"all flips: {[(r['pos'],round(r['kl_ggml_ours'],4)) for r in rows if not r['top1_agree']]}")
print(f"top4 mean dnll={sum(r['nll_ours']-r['nll_ggml'] for r in top4)/4:+.4f} "
      f"all mean dnll={sum(r['nll_ours']-r['nll_ggml'] for r in rows)/len(rows):+.4f}")
print(f"top4 mean dH={sum(r['entropy_ours']-r['entropy_ggml'] for r in top4)/4:+.4f} "
      f"rest mean dH={sum(r['entropy_ours']-r['entropy_ggml'] for r in order[4:])/28:+.4f}")
print(f"mean KL top1-agree={statistics.mean(r['kl_ggml_ours'] for r in rows if r['top1_agree']):.4f} "
      f"flip={statistics.mean(r['kl_ggml_ours'] for r in rows if not r['top1_agree']):.4f}")

# H4: KL contribution from union of top-1000 sets (raw_top1000.txt)
blocks = {}
cur = None
for line in open(ROOT / "quality-kl/raw_top1000.txt"):
    line = line.strip()
    if line.startswith("pos "):
        cur = int(line.split()[1]); blocks[cur] = {}
    elif line.startswith(("ggml_top1000", "ours_top1000")):
        side, rest = line.split(" ", 1)
        blocks[cur][side.split("_")[0]] = {
            int(tok): float(lp) for tok, lp in (p.rsplit(":", 1) for p in rest.split())}
print("\nhead-vs-tail KL contribution (union top1000 partial sum / exact KL):")
for r in top4 + order[-2:]:
    b = blocks[r["pos"]]; g, o = b["ggml"], b["ours"]
    partial = sum(math.exp(lp) * (lp - o[t]) for t, lp in g.items() if t in o)
    # tokens in ggml top1000 but not ours top1000: ours lp < ours 1000th lp (bound)
    o_floor = min(o.values()); g_floor = min(g.values())
    missing_g = [t for t in g if t not in o]
    print(f" pos{r['pos']} KL={r['kl_ggml_ours']:.4f} union_partial={partial:.4f} "
          f"share>={partial/r['kl_ggml_ours']:.3f} ggml_top1k_not_in_ours={len(missing_g)} "
          f"mass={sum(math.exp(g[t]) for t in missing_g):.5f} "
          f"ours_floor_lp={o_floor:.2f} ggml_floor_lp={g_floor:.2f}")
    # largest single-token contributors within union
    contrib = sorted(((math.exp(lp)*(lp-o[t]), t, lp, o[t]) for t, lp in g.items() if t in o),
                     reverse=True)[:5]
    print("   top contributors (contrib, tok, lp_ggml, lp_ours):",
          [(round(c,4), t, round(a,2), round(b2,2)) for c, t, a, b2 in contrib])

print("\nggml-top1000 contribution lower bound (missing ours lp <= ours floor):")
for r in top4:
    g, o = blocks[r["pos"]]["ggml"], blocks[r["pos"]]["ours"]; fl = min(o.values())
    lb = sum(math.exp(lp)*(lp-(o[t] if t in o else fl)) for t, lp in g.items())
    print(f" pos{r['pos']} lb={lb:.4f} lb/KL={lb/r['kl_ggml_ours']:.3f}")
