"""s513 retry evidence: transcribe select_topk_masked (engine-v19-kvauto
engine.rt:6787-6836) and check vs brute-force oracle sorted by
(logit desc, id asc) over generatable ids. Static scope audit only;
no engine/compiler run."""
import math, random, struct

def f32(x): return struct.unpack('f', struct.pack('f', x))[0]

def kernel(logits, mask, k):
    cand_id, cand_val = [], []
    i = 0
    while len(cand_id) < k and i < len(logits):
        if mask[i] != 0:
            cand_id.append(i); cand_val.append(logits[i])
        i += 1
    a = 1
    while a < len(cand_id):
        id_, v, pos = cand_id[a], cand_val[a], a
        while pos > 0 and v > cand_val[pos-1]:
            cand_id[pos] = cand_id[pos-1]; cand_val[pos] = cand_val[pos-1]; pos -= 1
        cand_id[pos] = id_; cand_val[pos] = v; a += 1
    if len(cand_id) < k:
        return cand_id, cand_val
    thresh = cand_val[k-1]
    while i < len(logits):
        if mask[i] != 0 and logits[i] > thresh:
            v, pos = logits[i], k-1
            while pos > 0 and v > cand_val[pos-1]:
                cand_id[pos] = cand_id[pos-1]; cand_val[pos] = cand_val[pos-1]; pos -= 1
            cand_id[pos] = i; cand_val[pos] = v; thresh = cand_val[k-1]
        i += 1
    return cand_id, cand_val

def oracle(logits, mask, k):
    gen = [i for i in range(len(logits)) if mask[i] != 0]
    gen.sort(key=lambda i: (-logits[i], i))  # finite only; -0.0==0.0 keeps id order via key tie
    sel = gen[:min(k, len(gen))]
    return sel, [logits[i] for i in sel]

rng = random.Random(513)
cases = 0
# directed: ties at threshold, mask holes, k=1, G<k, G=0, +-0.0, extremes
directed = [
    ([1.0,1.0,1.0,1.0],[1,1,1,1],2),
    ([5.0,9.0,9.0,9.0],[0,1,1,1],2),
    ([3.0,2.0,1.0],[1,1,1],1),
    ([3.0,2.0],[1,0],256),
    ([3.0,2.0],[0,0],5),
    ([-0.0,0.0,-0.0,0.0],[1,1,1,1],3),
    ([f32(3.4e38),f32(-3.4e38),f32(1e-45),0.0],[1,1,1,1],4),
    (list(range(300)),[1]*300,256),
    (list(range(299,-1,-1)),[1]*300,256),
]
for logits, mask, k in directed:
    logits = [f32(x) for x in logits]
    assert kernel(logits, mask, k) == oracle(logits, mask, k), (logits, mask, k)
    cases += 1
for _ in range(20000):
    n = rng.randint(0, 40)
    # small value pool forces ties incl +-0.0
    pool = [-2.0,-0.0,0.0,0.5,1.0,1.0,2.0]
    logits = [f32(rng.choice(pool)) for _ in range(n)]
    mask = [rng.choice([0,1,1,2]) for _ in range(n)]
    k = rng.randint(1, 256)
    assert kernel(logits, mask, k) == oracle(logits, mask, k), (logits, mask, k)
    cases += 1
# NaN: strict > never inserts a scanned NaN; a NaN in first-k collect
# stays put unsorted -> finiteness precondition is load-bearing.
ids, vals = kernel([1.0, 2.0, float('nan'), 3.0], [1,1,1,1], 2)
assert ids == [3,1], ids  # scanned NaN excluded by strict >; 3.0 inserts
print(f"oracle cases PASS: {cases} (9 directed + 20000 random, ties/mask/k-edges/+-0)")
print(f"NaN scan case ids={ids} vals={vals}")
ids2, vals2 = kernel([float('nan'), 1.0, 2.0], [1,1,1], 3)
print(f"NaN in first-k collect ids={ids2} (NaN retained, order not sorted-desc) -> requires finite")
assert math.isnan(vals2[ids2.index(0)])
print("PASS")
