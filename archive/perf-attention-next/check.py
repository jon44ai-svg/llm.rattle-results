#!/usr/bin/env python3
"""Pool run*.txt raw times: paired ratio vs cur (same run+round),
pooled median/min; assert bit-identical variants; f16-KV numerics
sim (pure python, struct 'e'); decode projection from 10.39% share."""
import math, re, statistics, struct, pathlib, random
H = pathlib.Path(__file__).parent
raw = {}  # (ctx,variant) -> list per (run) of list times
checks = {}
for run in sorted(H.glob("run*.txt")):
    for line in run.read_text().splitlines():
        m = re.match(r"raw ctx=(\d+) variant=(\S+) times_ms=([\d.,]+)", line)
        if m:
            raw.setdefault((int(m[1]), m[2]), []).append(
                [float(x) for x in m[3].strip(",").split(",")])
        m = re.match(r"check ctx=(\d+) variant=(\S+) bad_bits=(\d+)/(\d+) max_abs=([\de.+-]+) rel_l2=([\de.+-]+)", line)
        if m:
            checks[(int(m[1]), m[2])] = (int(m[3]), float(m[5]), float(m[6]))
variants = ["cur","pair","pair_fused","pair_online","pair_vexp","pair_fma",
            "pair_fma_vexp","pair_polyexp","pair_fma_polyexp"]
for ctx in (128,512,2048):
    for v in ("pair","pair_fused","pair_vexp"):
        assert checks[(ctx,v)][0] == 0, (ctx,v,checks[(ctx,v)])
print("bit-identical asserted: pair, pair_fused, pair_vexp (all ctx, 57344 outs)")
print(f"{'ctx':>5} {'variant':<18} {'paired_med':>10} {'paired_p25':>10} {'min_ratio':>9} {'best_ms':>9} {'max_abs':>9} {'rel_l2':>9}")
summary = {}
for ctx in (128,512,2048):
    cur_runs = raw[(ctx,"cur")]
    cur_best = min(min(r) for r in cur_runs)
    for v in variants:
        ratios = [c/t for cr, vr in zip(cur_runs, raw[(ctx,v)]) for c,t in zip(cr,vr)]
        best = min(min(r) for r in raw[(ctx,v)])
        med = statistics.median(ratios)
        p25 = sorted(ratios)[len(ratios)//4]
        summary[(ctx,v)] = (med, cur_best/best, best)
        print(f"{ctx:>5} {v:<18} {med:>10.3f} {p25:>10.3f} {cur_best/best:>9.3f} {best:>9.3f} "
              f"{checks[(ctx,v)][1]:>9.2e} {checks[(ctx,v)][2]:>9.2e}")
# projection: attention share 10.39% of decode step (profile2, pos~191)
share = 0.1039
print("\ndecode-step projection at profile2 share 10.39% (ctx~191; use ctx128 ratio, conservative):")
for v in variants[1:]:
    r = summary[(128,v)][0]
    gain = 1.0/(1-share+share/r)-1
    print(f"  {v:<18} attn x{r:.3f} -> decode +{gain*100:.2f}%  (min-ratio based x{summary[(128,v)][1]:.3f} -> +{(1/(1-share+share/summary[(128,v)][1])-1)*100:.2f}%)")
print("at ctx512/2048 attention share grows ~linearly in ctx vs fixed weights;")
for ctx in (512,2048):
    # share model: attn time scales ctx, rest fixed: share_ctx = s*k/(1-s+s*k), k=ctx/191
    k = ctx/191; s = share*k/(1-share+share*k)
    for v in ("pair_fused","pair_fma_polyexp"):
        r = summary[(ctx,v)][0]
        print(f"  ctx{ctx} modeled share {s*100:.1f}% {v} x{r:.3f} -> decode +{(1/(1-s+s/r)-1)*100:.2f}%")
# f16 KV numerics: one layer, nq16 nkv8 d128, same input dist, f64 math
def f16(x): return struct.unpack("e", struct.pack("e", x))[0]
rng = random.Random(7)
for ctx in (128,512,2048):
    q = [[rng.uniform(-1.5,1.5) for _ in range(128)] for _ in range(16)]
    K = [[[rng.uniform(-1.5,1.5) for _ in range(128)] for _ in range(ctx)] for _ in range(8)]
    V = [[[rng.uniform(-0.5,0.5) for _ in range(128)] for _ in range(ctx)] for _ in range(8)]
    scale = 1/math.sqrt(128); max_abs=0.0; num=den=0.0; kls=[]
    for j in range(16):
        kv=j//2
        for quant in (False,True):
            sc=[sum(q[j][i]*(f16(K[kv][s][i]) if quant else K[kv][s][i]) for i in range(128))*scale for s in range(ctx)]
            mx=max(sc); ex=[math.exp(x-mx) for x in sc]; dn=sum(ex); p=[e/dn for e in ex]
            out=[sum(p[s]*(f16(V[kv][s][i]) if quant else V[kv][s][i]) for s in range(ctx)) for i in range(128)]
            if not quant: p0,out0=p,out
            else:
                kls.append(sum(a*math.log(a/b) for a,b in zip(p0,p) if a>0))
                for a,b in zip(out0,out):
                    max_abs=max(max_abs,abs(a-b)); num+=(a-b)**2; den+=a*a
    print(f"f16kv ctx={ctx} max_abs={max_abs:.3e} rel_l2={math.sqrt(num/den):.3e} "
          f"KL(p||p_f16) mean={statistics.mean(kls):.3e} max={max(kls):.3e}")
print("CHECK PASS")
