"""s111 Qwen3.8 (qwen4exp) correctness reference — synthetic, f64, stdlib only.

Transcribed from local llama.cpp src/models/qwen4exp.cpp (read as text).
Only the deltas over Qwen3.5: HC mix/combine, QSA pooling/score/selection,
PLE hash/gate/conv, MoE routing + shared gate, plus logits-diff / QA /
bench gate logic for the future real run. No model file, no download.
Vectors are plain lists; matrices are row-major [out][in].
"""
import math
import re

U64 = (1 << 64) - 1


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def silu(x):
    return x * sigmoid(x)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def matvec(w, x):
    return [dot(row, x) for row in w]


def rms_norm(x, gamma, eps):
    ms = sum(v * v for v in x) / len(x)
    inv = 1.0 / math.sqrt(ms + eps)
    return [v * inv * g for v, g in zip(x, gamma)]


def grouped_rms_norm(streams, gamma, eps):
    """streams/gamma: [hc][h]. Reduce per stream, gamma per stream."""
    return [rms_norm(s, g, eps) for s, g in zip(streams, gamma)]


# --- hyper-connections -------------------------------------------------

def hc_mix(streams, gamma, down, up, inject_w, eps, fused_down_inject=None):
    """build_hc_mix. Returns (mixed [h], inject [hc]).

    down: [lr][hc_dim], up: [hc_dim][lr], inject_w: [hc][hc_dim].
    fused_down_inject: [lr+hc][hc_dim] replaces down+inject_w.
    """
    hc = len(streams)
    h = len(streams[0])
    xn = grouped_rms_norm(streams, gamma, eps)
    flat = [v for s in xn for v in s]
    if fused_down_inject is not None:
        both = [v / hc for v in matvec(fused_down_inject, flat)]
        lr = len(both) - hc
        lo_raw, inject = both[:lr], both[lr:]
    else:
        lo_raw = [v / hc for v in matvec(down, flat)]
        inject = [v / hc for v in matvec(inject_w, flat)] if inject_w else [0.0] * hc
    lo = [silu(v) for v in lo_raw]
    gate = matvec(up, lo)  # [hc_dim], stream-major
    mixed = [0.0] * h
    for s in range(hc):
        for i in range(h):
            mixed[i] += xn[s][i] * sigmoid(gate[s * h + i])
    mixed = [v / hc for v in mixed]
    return mixed, inject


def hc_combine(residual, block_out, inject):
    """build_hc_combine: residual_s += 2*sigmoid(inject_s) * block_out."""
    return [[v + 2.0 * sigmoid(inject[s]) * block_out[i]
             for i, v in enumerate(stream)]
            for s, stream in enumerate(residual)]


# --- QSA indexer --------------------------------------------------------

def qsa_pool(raw_keys, kpool, k_norm_gamma, eps):
    """Pooled key per complete block: RMSNorm(mean(raw members)).
    RoPE (first member position) is applied by the caller after this."""
    pooled = []
    for b in range(len(raw_keys) // kpool):
        members = raw_keys[b * kpool:(b + 1) * kpool]
        mean = [sum(m[i] for m in members) / kpool
                for i in range(len(raw_keys[0]))]
        pooled.append(rms_norm(mean, k_norm_gamma, eps))
    return pooled


def qsa_score(q_heads, pooled_key):
    """Lightning indexer: sum_h relu(q_h . k) / sqrt(idx_dim)."""
    idx_dim = len(pooled_key)
    return sum(max(dot(q, pooled_key), 0.0) for q in q_heads) / math.sqrt(idx_dim)


def qsa_select(q_heads, raw_keys, t, kpool, top_k, k_norm_gamma, eps):
    """Live selected cells for query at position t (0-based, causal).

    Pools are consecutive kpool blocks; pool b visible iff its last
    member (b+1)*kpool-1 <= t. Tail = incomplete-block cells <= t.
    Returns (sorted cells, scores per pool with -inf for invisible).
    """
    pooled = qsa_pool(raw_keys, kpool, k_norm_gamma, eps)
    scores, visible = [], []
    for b, pk in enumerate(pooled):
        if (b + 1) * kpool - 1 <= t:
            scores.append(qsa_score(q_heads, pk))
            visible.append(b)
        else:
            scores.append(-math.inf)
    n_top = min(len(pooled), top_k // kpool)
    ranked = sorted(visible, key=lambda b: (-scores[b], b))
    picked = ranked[:n_top]
    cells = set()
    for b in picked:
        cells.update(range(b * kpool, (b + 1) * kpool))
    tail_start = (t // kpool) * kpool
    # tail only if t is not itself completing a block that was pooled:
    # llama.cpp tail = members of the open block; if t completes a block
    # that block is a pool (selected or not), not tail.
    if (t + 1) % kpool != 0:
        cells.update(range(tail_start, t + 1))
    return sorted(c for c in cells if c <= t), scores


# --- PLE ----------------------------------------------------------------

def ple_rows(tokens, eos, multipliers, offsets, vocab_sizes, heads_per_ngram):
    """Per-token gathered row ids, llama.cpp PLE set_input semantics."""
    n_gram = len(multipliers)
    out = []
    for i, tok in enumerate(tokens):
        ctx = [tok]
        cut = False
        for s in range(1, n_gram):
            prev = tokens[i - s] if i - s >= 0 else -1
            if cut or prev < 0 or prev == eos:
                cut = True
                ctx.append(eos)
            else:
                ctx.append(prev)
        rows = []
        for n in range(2, n_gram + 1):
            mixed = (ctx[0] * multipliers[0]) & U64
            for j in range(1, n):
                mixed ^= (ctx[j] * multipliers[j]) & U64
            base = (n - 2) * heads_per_ngram
            for g in range(heads_per_ngram):
                h_i = base + g
                rows.append(mixed % vocab_sizes[h_i] + offsets[h_i])
        out.append(rows)
    return out


def ple_gate(key_streams, query_streams):
    """Per-stream signed-sqrt sigmoid gate. key/query: [hc][h] (normed)."""
    h = len(key_streams[0])
    gates = []
    for k, q in zip(key_streams, query_streams):
        s = dot(k, q) / math.sqrt(h)
        mag = math.sqrt(max(abs(s), 1e-6))
        sign = (s > 0) - (s < 0)
        gates.append(sigmoid(sign * mag))
    return gates


def ple_conv(xs, w, dilation, history=None):
    """Depthwise causal dilated conv + silu. xs: [T][C], w: [K][C].
    history: prior xs rows (for chunked == single-shot checks)."""
    hist = list(history or [])
    full = hist + xs
    base = len(hist)
    kern = len(w)
    out = []
    for t in range(len(xs)):
        row = []
        for c in range(len(xs[0])):
            acc = 0.0
            for k in range(kern):
                src = base + t - (kern - 1 - k) * dilation
                if src >= 0:
                    acc += w[k][c] * full[src][c]
            row.append(silu(acc))
        out.append(row)
    return out


# --- MoE ----------------------------------------------------------------

def moe_route(logits, n_used, weights_scale=1.0):
    """Softmax over all, top-k (ties: lower index), renormalise."""
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    total = sum(exps)
    probs = [e / total for e in exps]
    ranked = sorted(range(len(logits)), key=lambda i: (-probs[i], i))
    picked = ranked[:n_used]
    denom = sum(probs[i] for i in picked)
    return [(i, probs[i] / denom * weights_scale) for i in picked]


def shared_gate(gate_w, x):
    return sigmoid(dot(gate_w, x))


# --- comparison / QA / bench gates --------------------------------------

def logits_diff(a, b):
    """a = candidate, b = reference (llama.cpp). KL(a||b) on softmax."""
    n = len(a)
    max_abs = max(abs(x - y) for x, y in zip(a, b))
    rmse = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / n)
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    cosine = dot(a, b) / (na * nb) if na and nb else 0.0

    def log_softmax(v):
        m = max(v)
        lse = m + math.log(sum(math.exp(x - m) for x in v))
        return [x - lse for x in v]

    la, lb = log_softmax(a), log_softmax(b)
    kl = sum(math.exp(x) * (x - y) for x, y in zip(la, lb))
    top_a = sorted(range(n), key=lambda i: (-a[i], i))
    top_b = sorted(range(n), key=lambda i: (-b[i], i))
    k = min(5, n)
    return {
        "max_abs": max_abs, "rmse": rmse, "cosine": cosine, "kl": kl,
        "top1_agree": top_a[0] == top_b[0],
        "top5_overlap": len(set(top_a[:k]) & set(top_b[:k])) / k,
    }


def qa_score(questions, answers):
    """bench-qa semantics: expect_any ci substring, expect_regex cs."""
    per_cat, passed = {}, 0
    for q in questions:
        ans = answers.get(q["id"], "")
        ok = any(s.lower() in ans.lower() for s in q.get("expect_any", [])) or \
            any(re.search(p, ans) for p in q.get("expect_regex", []))
        cat = per_cat.setdefault(q["category"], [0, 0])
        cat[1] += 1
        cat[0] += ok
        passed += ok
    return passed, len(questions), per_cat


def gen_agreement(a_ids, b_ids):
    n = min(len(a_ids), len(b_ids))
    return sum(1 for i in range(n) if a_ids[i] == b_ids[i]), n


def bench_verdict(cand, ref):
    """cand/ref: dicts label, pp, tg, aa_spread (fraction).
    Refuses cross-machine ratios; A/A spread >2% = inconclusive."""
    if cand["label"] != ref["label"]:
        raise ValueError(
            f"cross-machine bench refused: {cand['label']} vs {ref['label']}")
    if cand.get("aa_spread", 0) > 0.02 or ref.get("aa_spread", 0) > 0.02:
        return {"verdict": "inconclusive", "reason": "A/A spread >2%"}
    return {"verdict": "ok", "label": cand["label"],
            "pp_ratio": cand["pp"] / ref["pp"],
            "tg_ratio": cand["tg"] / ref["tg"]}
