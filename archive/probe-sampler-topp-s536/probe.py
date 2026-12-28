#!/usr/bin/env python3
"""s536 top-p exactness probe. Read-only import of sampler.reference."""
import math, random, struct, sys, time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sampler"))
import reference as R

f32 = lambda x: struct.unpack("f", struct.pack("f", x))[0]
out = []
def log(s=""): out.append(s); print(s)

# ---- H1 static
eng = (ROOT / "engine-v19-kvauto/engine.rt").read_text()
log(f"H1 engine top_p/top-p hits: {eng.count('top_p') + eng.count('top-p')}")
log(f"H1 engine --temp/--top-k/--seed hits: "
    f"{eng.count(chr(34)+'--temp')}/{eng.count(chr(34)+'--top-k')}/{eng.count(chr(34)+'--seed')}")
log(f"H1 reference has top_p_filter: {hasattr(R, 'top_p_filter')}")

# ---- H2 independent oracle: exact Fraction cum over f64 probs,
# brute-force shortest prefix (different code path from reference).
def oracle(ranked, scores, p):
    if p is None or p == 1.0:
        return list(ranked)
    vals = [float(scores[i]) for i in ranked]
    m = max(vals)
    ws = [Fraction(math.exp(v - m)) for v in vals]  # exact f64 values
    total = sum(ws)
    probs = [w / total for w in ws]
    order = sorted(range(len(ranked)), key=lambda j: (-probs[j], ranked[j]))
    fp = Fraction(float(p))
    for cut in range(1, len(order) + 1):
        if sum(probs[j] for j in order[:cut]) >= fp:
            return [ranked[j] for j in order[:cut]]
    return [ranked[j] for j in order]

rng = random.Random(536)
mism = checked = 0
examples = []
def check(ranked, scores, p):
    global mism, checked
    checked += 1
    got = R.top_p_filter(ranked, scores, p)
    want = oracle(ranked, scores, p)
    if got != want:
        mism += 1
        vals=[float(scores[i]) for i in ranked]; m=max(vals)
        ws=[Fraction(math.exp(v-m)) for v in vals]; tot=sum(ws)
        probs=sorted((w/tot for w in ws), reverse=True)
        cum=Fraction(0); gap=None
        for pr in probs:
            cum+=pr
            if gap is None or abs(cum-Fraction(float(p)))<gap: gap=abs(cum-Fraction(float(p)))
        examples.append((len(ranked),p,len(got),len(want),float(gap)))

PGRID = [1e-9, 0.01, 0.1, 0.25, 1/3, 0.5, 0.7, 0.9, 0.95, 0.99, 0.999999, 1.0, None]
# adversarial fixed
fixed = [
    ([0,1],[0.0,0.0]), ([0,1,2,3],[0.0]*4), ([0,1,2],[0.0]*3),
    ([2,0,1],[5.0,5.0,5.0]), ([0],[3.0]), ([0,1],[0.0,-math.inf]),
    ([1,0],[math.log(0.7),math.log(0.3)]), ([3,1,2,0],[2.0,2.0,1.0,2.0]),
    ([0,1,2],[100.0,0.0,-100.0]), ([0,1,2],[-100.0,-100.0,-100.0]),
]
for ranked, scores in fixed:
    full = [0.0]*(max(ranked)+1)
    for i,v in zip(ranked,scores): full[i]=v
    for p in PGRID: check(ranked, full, p)
for trial in range(2500):
    n = rng.choice([1,2,3,4,5,8,16,40,256])
    style = rng.randrange(4)
    if style==0: scores=[rng.gauss(0,3) for _ in range(n)]
    elif style==1: scores=[rng.choice([0.0,1.0,2.0]) for _ in range(n)]  # ties
    elif style==2: scores=[-math.log(rng.random()+1e-9)*rng.choice([0.5,2.0]) for _ in range(n)]
    else: scores=[rng.uniform(-30,30) for _ in range(n)]
    ranked = R.rank_candidates(scores)
    if rng.random()<0.5 and len(ranked)>2:  # top-k truncated input
        ranked = ranked[:rng.randrange(1,len(ranked))]
    for p in rng.sample(PGRID, 4): check(ranked, scores, p)
log(f"H2 oracle checked={checked} mismatches={mism} examples={examples}")

# invalid p
bad_ok = 0
for bad in [0.0,-0.1,1.0000001,math.nan,math.inf,-math.inf]:
    try: R.top_p_filter([0,1],[0.0,0.0],bad)
    except ValueError: bad_ok += 1
try: R.top_p_filter([],[ ],0.5); empty_ok=False
except ValueError: empty_ok=True
log(f"H2 invalid-p rejected {bad_ok}/6 empty-ranked rejected={empty_ok}")
log(f"H2 dyadic boundary n=2 p=0.5 -> {R.top_p_filter([0,1],[0.,0.],0.5)} "
    f"n=4 p=0.5 -> {R.top_p_filter([0,1,2,3],[0.]*4,0.5)} "
    f"n=3 p=1/3 -> {R.top_p_filter([0,1,2],[0.]*3,1/3)}")

# ---- H3 order / renormalisation
# constructed: full probs .5/.3/.2 ; top_k=2 renorm .625/.375
sc=[math.log(.5),math.log(.3),math.log(.2)]
full=R.top_p_filter([0,1,2],sc,0.6); afterk=R.top_p_filter([0,1],sc,0.6)
log(f"H3 constructed p=0.6 full={full} after_topk2={afterk}")
diff=tot=0
for trial in range(4000):
    n=64; scores=[-math.log(rng.random()+1e-9)*1.5 for _ in range(n)]
    ranked=R.rank_candidates(scores); k=rng.choice([2,4,8])
    a=R.top_p_filter(ranked,scores,0.9); b=R.top_p_filter(ranked[:k],scores,0.9)
    tot+=1; diff += (a!=b)
log(f"H3 renorm diff rate k in 2..8 p=0.9: {diff}/{tot} = {diff/tot:.3f}")

# ---- H4 f32 engine-shaped nucleus vs f64 reference
def nucleus_f32(cand_vals_desc, temp, p):
    """cand already desc-sorted (engine shape); truncate m."""
    if p is None or p>=1.0: return len(cand_vals_desc)
    mx=cand_vals_desc[0]; denom=f32(0.0)
    exps=[]
    for v in cand_vals_desc:
        e=f32(math.exp(f32(f32(v-mx)/f32(temp)))); exps.append(e); denom=f32(denom+e)
    cum=f32(0.0); pf=f32(p)
    for j,e in enumerate(exps):
        cum=f32(cum+f32(e/denom))
        if cum>=pf: return j+1
    return len(cand_vals_desc)

def nucleus_f64_cum(scores_desc, temp, p):
    mx=scores_desc[0]; ws=[math.exp((v-mx)/temp) for v in scores_desc]
    tot=sum(ws); cum=0.0; cums=[]
    for w in ws: cum+=w/tot; cums.append(cum)
    for j,c in enumerate(cums):
        if c>=p: return j+1, cums
    return len(ws), cums

dis=tot4=0; maxgap=0.0; worst=[]
for trial in range(3000):
    n=rng.choice([4,16,64,256]); temp=rng.choice([0.7,1.0,1.5])
    scores=sorted((rng.gauss(0,3) for _ in range(n)), reverse=True)
    scaled=[s/temp for s in scores]
    for p in [0.5,0.9,0.95,0.99]:
        tot4+=1
        m32=nucleus_f32(scores,temp,p)
        m64,cums=nucleus_f64_cum(scaled,1.0,p)
        if m32!=m64:
            dis+=1
            gap=min(abs(c-p) for c in cums)
            maxgap=max(maxgap,gap)
            if len(worst)<3: worst.append((n,temp,p,m32,m64,gap))
log(f"H4 f32-vs-f64 nucleus disagree {dis}/{tot4} = {dis/tot4:.5f} max|boundary gap|={maxgap:.3e} worst={worst}")
log(f"H4 dyadic uniform n=2 p=.5 f32m={nucleus_f32([0.,0.],1.0,0.5)} "
    f"n=4 p=.5 f32m={nucleus_f32([0.]*4,1.0,0.5)} "
    f"n=3 p=1/3 f32m={nucleus_f32([0.]*3,1.0,1/3)} f64m={nucleus_f64_cum([0.]*3,1.0,1/3)[0]}")
log(f"H4 p=1.0 identity f32m={nucleus_f32([3.,1.,0.],0.7,1.0)} (n=3)")

# ---- H5 monotonicity + RNG consumption
mono_ok=True
for trial in range(500):
    scores=sorted((rng.gauss(0,3) for _ in range(64)), reverse=True)
    ms=[nucleus_f32(scores,1.0,p) for p in [0.99,0.95,0.9,0.5,0.1,0.01]]
    if ms!=sorted(ms,reverse=True): mono_ok=False
log(f"H5 nested/monotone support over p grid: {mono_ok}")
# reference draw consumption when nucleus=1 vs engine shape (always 1)
r=R.SplitMix64(42); before=r.state
tok=R.sample([10.0,0.0,0.0],temperature=1.0,top_p=0.5,rng=r)
log(f"H5 reference nucleus-1 sample tok={tok} rng_consumed={r.state!=before} "
    f"(engine shape: rng_next unconditional in sample_token draw)")

# ---- H6 cost shape [VM python, relative only] + nucleus sizes
def bench(fn, reps):
    t0=time.perf_counter()
    for _ in range(reps): fn()
    return (time.perf_counter()-t0)/reps*1e6
cand256=sorted((rng.gauss(0,3) for _ in range(256)),reverse=True)
vocab=[rng.gauss(0,3) for _ in range(151936)]
t_scan=bench(lambda: nucleus_f32(cand256,1.0,0.95),2000)
t_sort=bench(lambda: sorted(vocab,reverse=True),20)
log(f"H6 [VM python shape] m=256 nucleus scan {t_scan:.1f}us vs full-vocab sort {t_sort:.0f}us ratio {t_sort/t_scan:.0f}x")
for temp in [0.7,1.0]:
    sizes=[]
    for trial in range(300):
        # Zipf-like: prob ~ 1/(rank+2)^1.1 -> logits
        logits=[-1.1*math.log(i+2)+rng.gauss(0,0.3) for i in range(4096)]
        logits.sort(reverse=True)
        sizes.append(nucleus_f32(logits[:256],temp,0.95))
    sizes.sort()
    log(f"H6 Zipf nucleus p=0.95 temp={temp}: median={sizes[len(sizes)//2]} p90={sizes[int(len(sizes)*0.9)]} max={sizes[-1]} (cap 256)")

Path(__file__).with_name("results.txt").write_text("\n".join(out)+"\n")
