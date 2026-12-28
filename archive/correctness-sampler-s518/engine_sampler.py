"""s518: line-faithful replica of shipped engine sampler.

Source: engine-v19-kvauto/engine.rt rng_next / sort_cand_desc /
select_topk_masked / sample_token (read 2026-12-28). Arithmetic
rounded to f32 after each op, as in Rattle. exp: math.exp on the
f32 argument rounded to f32 (engine expf may differ ~1 ulp; the
replica pins algorithm/RNG/order, not libm bits).

This is NOT sampler/reference.py (s162 oracle: SplitMix64, f64,
ascending-id CDF, top-p). Divergences are intentional and tested.
"""
import math
import struct

MASK64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


class Rng:
    """xorshift64* with state-0 remap, exactly as rng_next."""

    def __init__(self, seed):
        self.state = seed & MASK64
        self.draws = 0

    def next(self):
        x = self.state
        if x == 0:
            x = GOLDEN
        x ^= x >> 12
        x &= MASK64
        x ^= (x << 25) & MASK64
        x &= MASK64
        x ^= x >> 27
        self.state = x
        self.draws += 1
        return (x * 0x2545F4914F6CDD1D) & MASK64


def sort_cand_desc(ids, vals):
    """Stable merge sort descending (left wins ties: >=)."""
    pairs = sorted(zip(ids, vals), key=lambda p: -p[1])  # python sort stable
    # -0.0/0.0 and equal vals keep input (ascending id) order, as merge.
    return [p[0] for p in pairs], [p[1] for p in pairs]


def select_topk_masked(logits, mask, k):
    cand_id, cand_val = [], []
    i = 0
    while len(cand_id) < k and i < len(logits):
        if mask[i] != 0:
            cand_id.append(i)
            cand_val.append(logits[i])
        i += 1
    a = 1
    while a < len(cand_id):
        id_, v, pos = cand_id[a], cand_val[a], a
        while pos > 0 and v > cand_val[pos - 1]:
            cand_id[pos] = cand_id[pos - 1]
            cand_val[pos] = cand_val[pos - 1]
            pos -= 1
        cand_id[pos] = id_
        cand_val[pos] = v
        a += 1
    if len(cand_id) < k:
        return cand_id, cand_val
    thresh = cand_val[k - 1]
    while i < len(logits):
        if mask[i] != 0 and logits[i] > thresh:
            v, pos = logits[i], k - 1
            while pos > 0 and v > cand_val[pos - 1]:
                cand_id[pos] = cand_id[pos - 1]
                cand_val[pos] = cand_val[pos - 1]
                pos -= 1
            cand_id[pos] = i
            cand_val[pos] = v
            thresh = cand_val[k - 1]
        i += 1
    return cand_id, cand_val


def sample_token(logits, mask, temp, top_k, rng, want_top5=False,
                 force_full_sort=False):
    """Returns (id, top_id[5], top_val[5]).

    force_full_sort: test-only knob routing 0<k<=256 through the
    collect+sort+truncate path to prove path equivalence (H2).
    """
    temp = f32(temp)
    if temp != temp:
        raise ValueError("guard: sampler temp is NaN")
    assert want_top5 or temp > 0.0
    top_id = [0] * 5
    top_val = [f32(-1000000.0)] * 5
    use_topk = temp > 0.0 and 0 < top_k <= 256 and not force_full_sort
    i = 0
    while want_top5 and not use_topk and i < len(logits):
        if mask[i] != 0 and logits[i] > top_val[4]:
            slot = 4
            while slot > 0 and logits[i] > top_val[slot - 1]:
                top_id[slot] = top_id[slot - 1]
                top_val[slot] = top_val[slot - 1]
                slot -= 1
            top_id[slot] = i
            top_val[slot] = logits[i]
        i += 1
    if temp <= 0.0:
        return top_id[0], top_id, top_val
    if use_topk:
        sel_k = 5 if (want_top5 and top_k < 5) else top_k
        cand_id, cand_val = select_topk_masked(logits, mask, sel_k)
        if want_top5:
            for s2 in range(min(5, len(cand_id))):
                top_id[s2] = cand_id[s2]
                top_val[s2] = cand_val[s2]
        m = min(len(cand_id), top_k)
    else:
        cand_id = [i for i in range(len(logits)) if mask[i] != 0]
        cand_val = [logits[i] for i in cand_id]
        cand_id, cand_val = sort_cand_desc(cand_id, cand_val)
        m = len(cand_id)
        if 0 < top_k < m:
            m = top_k
    if m == 0:
        # Engine indexes cand_val[0] here (panic); replica raises.
        raise IndexError("no generatable candidates (engine: cand_val[0])")
    mx = cand_val[0]
    denom = f32(0.0)
    for j in range(m):
        denom = f32(denom + f32(math.exp(f32(f32(cand_val[j] - mx) / temp))))
    if not denom > 0.0 or f32(denom * 0.0) != 0.0:
        raise ValueError("guard: softmax denom not positive finite")
    r = f32(f32(rng.next() >> 40) / f32(16777216.0))
    cum = f32(0.0)
    for j in range(m):
        cum = f32(cum + f32(f32(math.exp(f32(f32(cand_val[j] - mx) / temp)))
                            / denom))
        if r < cum:
            return cand_id[j], top_id, top_val
    return cand_id[m - 1], top_id, top_val
