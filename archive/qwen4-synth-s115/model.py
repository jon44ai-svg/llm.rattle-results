"""Tiny deterministic qwen4exp trunk reference (s115, synthetic, no download).

Implements the forward semantics of llama.cpp src/models/qwen4exp.cpp
at synthetic geometry: hyper-connections, gated-delta linear layers
(sigmoid output gate), full attention with partial IMROPE + sigmoid
gate + QSA pooled indexer, one PLE n-gram layer, MoE + shared expert,
tied head. Pure stdlib f64. This is a correctness oracle / harness
model, not an engine and not a speed claim.
"""
import copy
import math
import random
from operator import mul

EPS = 1e-6


def default_config():
    return dict(
        hidden=64, hc=4, hc_low_rank=16, n_layer=4, full_interval=4,
        n_head=4, n_head_kv=2, head_dim=32, rope_dim=16,
        rope_sections=(3, 3, 2, 0), rope_base=10000.0,
        ssm_nk=2, ssm_nv=4, ssm_d=16, conv_k=4,
        n_expert=8, n_expert_used=2, ffn_inter=64, shexp_inter=64,
        indexer_heads=2, indexer_dim=32, indexer_top_k=8, compress_ratio=2,
        ple_layer=1, ple_ngram=3, ple_heads_per=2, ple_head_dim=16,
        ple_conv_k=3, ple_eos=2, vocab=128, seed=115,
        dense_moe=False,  # bench variant: compute all experts, weight 0 unselected
        qsa=True,         # False = dense attention path (same cells/order)
    )


def validate_config(c):
    def bad(msg):
        raise ValueError("qwen4-synth config: " + msg)
    if c["hc"] <= 1:
        bad("hyper_connection.count <= 1")
    if c["hc_low_rank"] < 1:
        bad("hyper_connection.low_rank < 1")
    if c["n_expert_used"] < 1 or c["n_expert_used"] > c["n_expert"]:
        bad("expert_used out of range")
    if c["n_head"] % c["n_head_kv"] != 0:
        bad("n_head not multiple of n_head_kv")
    if c["rope_dim"] % 2 or c["rope_dim"] > c["head_dim"]:
        bad("rope_dim odd or > head_dim")
    if sum(c["rope_sections"]) != c["rope_dim"] // 2:
        bad("rope sections sum != rope_dim/2")
    if c["compress_ratio"] > 0 and c["indexer_top_k"] % c["compress_ratio"] != 0:
        bad("indexer_top_k % compress_ratio != 0")
    if c["ssm_nv"] % c["ssm_nk"] != 0:
        bad("ssm_nv not multiple of ssm_nk")
    if c["ple_layer"] is not None:
        if is_recurrent(c, c["ple_layer"]) is False:
            bad("PLE layer is not a linear (recurrent) layer")
        if c["ple_ngram"] < 2:
            bad("ple_ngram < 2")
    return c


def is_recurrent(c, il):
    return (il + 1) % c["full_interval"] != 0


# ---- scalar helpers -------------------------------------------------------
def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return math.log1p(math.exp(x)) if x < 30 else x


def matvec(W, x):
    return [sum(map(mul, row, x)) for row in W]


def rmsnorm(x, w=None):
    ms = sum(v * v for v in x) / len(x)
    s = 1.0 / math.sqrt(ms + EPS)
    if w is None:
        return [v * s for v in x]
    return [v * s * wi for v, wi in zip(x, w)]


def l2norm(x):
    n = math.sqrt(sum(v * v for v in x))
    d = max(n, EPS)  # ggml_l2_norm: x / max(|x|, eps)
    return [v / d for v in x]


def rope(x, pos, c):
    """Partial IMROPE, text positions t=h=w=pos: plain RoPE on the
    first rope_dim entries (pairs interleaved), tail bitwise kept."""
    out = list(x)
    rd = c["rope_dim"]
    for i in range(rd // 2):
        ang = pos * c["rope_base"] ** (-2.0 * i / rd)
        ca, sa = math.cos(ang), math.sin(ang)
        a, b = x[2 * i], x[2 * i + 1]
        out[2 * i] = a * ca - b * sa
        out[2 * i + 1] = a * sa + b * ca
    return out


# ---- weight generation ----------------------------------------------------
class Model:
    def __init__(self, config=None):
        self.c = validate_config(dict(default_config(), **(config or {})))
        c = self.c
        rng = random.Random(c["seed"])
        H, hc, lr = c["hidden"], c["hc"], c["hc_low_rank"]

        def mat(out, inn, scale=None):
            s = scale if scale is not None else 1.0 / math.sqrt(inn)
            return [[rng.gauss(0.0, s) for _ in range(inn)] for _ in range(out)]

        def vec(n, lo=0.8, hi=1.2):
            return [rng.uniform(lo, hi) for _ in range(n)]

        def hc_block():
            return dict(
                norm=[vec(H) for _ in range(hc)],
                down=mat(lr, hc * H), up=mat(hc * H, lr),
                inject=mat(hc, hc * H),
            )

        # small embd + large block outputs: greedy paths are non-degenerate
        # (otherwise tied-embd residual identity collapses gen to a repeat)
        self.tok_embd = mat(c["vocab"], H, 0.2)
        self.hc_head = dict(norm=[vec(H) for _ in range(hc)],
                            down=mat(lr, hc * H), up=mat(hc * H, lr),
                            inject=None)
        # PLE table: head ranges non-overlapping
        self.ple_n_heads = (c["ple_ngram"] - 1) * c["ple_heads_per"]
        self.ple_offsets = [h * 97 for h in range(self.ple_n_heads)]
        self.ple_vocab_sizes = [89 + 13 * h for h in range(self.ple_n_heads)]
        ple_rows = max(o + v for o, v in zip(self.ple_offsets, self.ple_vocab_sizes))
        self.ple_table = mat(ple_rows, c["ple_head_dim"], 0.3)
        self.ple_multipliers = [0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F,
                                0x165667B19E3779F9][:c["ple_ngram"]]

        self.layers = []
        for il in range(c["n_layer"]):
            L = dict(hc_attn=hc_block(), hc_ffn=hc_block())
            if is_recurrent(c, il):
                nk, nv, d = c["ssm_nk"], c["ssm_nv"], c["ssm_d"]
                conv_dim = 2 * nk * d + nv * d
                L.update(
                    wqkv=mat(conv_dim, H), wz=mat(nv * d, H),
                    walpha=mat(nv, H), wbeta=mat(nv, H),
                    conv_w=[[rng.gauss(0, 0.4) for _ in range(conv_dim)]
                            for _ in range(c["conv_k"])],
                    ssm_a=[-math.exp(rng.uniform(-1.0, 0.5)) for _ in range(nv)],
                    ssm_dt=[rng.uniform(-1.0, 1.0) for _ in range(nv)],
                    ssm_norm=vec(d), ssm_out=mat(H, nv * d, 4.0 / math.sqrt(nv * d)),
                )
            else:
                nh, nkv, d = c["n_head"], c["n_head_kv"], c["head_dim"]
                L.update(
                    wq=mat(nh * 2 * d, H), wk=mat(nkv * d, H),
                    wv=mat(nkv * d, H), wo=mat(H, nh * d, 4.0 / math.sqrt(nh * d)),
                    q_norm=vec(d), k_norm=vec(d),
                    idx_q=mat(c["indexer_heads"] * c["indexer_dim"], H),
                    idx_k=mat(c["indexer_dim"], H),
                    idx_q_norm=vec(c["indexer_dim"]),
                    idx_k_norm=vec(c["indexer_dim"]),
                )
            if il == c["ple_layer"]:
                ple_in = c["ple_head_dim"] * self.ple_n_heads
                L.update(
                    ple_key=mat(hc * H, ple_in), ple_value=mat(H, ple_in),
                    ple_norm_key=[vec(H) for _ in range(hc)],
                    ple_norm_query=[vec(H) for _ in range(hc)],
                    ple_norm_conv=[vec(H) for _ in range(hc)],
                    ple_conv_w=[[rng.gauss(0, 0.3) for _ in range(hc * H)]
                                for _ in range(c["ple_conv_k"])],
                )
            E, inter = c["n_expert"], c["ffn_inter"]
            L.update(
                router=mat(E, H),
                experts=[dict(gate=mat(inter, H), up=mat(inter, H),
                              down=mat(H, inter, 4.0 / math.sqrt(inter))) for _ in range(E)],
                shexp=dict(gate=mat(c["shexp_inter"], H),
                           up=mat(c["shexp_inter"], H),
                           down=mat(H, c["shexp_inter"], 4.0 / math.sqrt(c["shexp_inter"]))),
                shexp_gate=mat(1, H),
            )
            self.layers.append(L)
        self.last_selection = None  # cells kept by QSA at last full layer
        self.last_full_input = None  # (x, pos) at last full layer, for oracles

    # ---- state ------------------------------------------------------------
    def new_state(self):
        c = self.c
        layers = []
        for il in range(c["n_layer"]):
            if is_recurrent(c, il):
                nk, nv, d = c["ssm_nk"], c["ssm_nv"], c["ssm_d"]
                conv_dim = 2 * nk * d + nv * d
                layers.append(dict(
                    conv_window=[[0.0] * conv_dim for _ in range(c["conv_k"] - 1)],
                    S=[[[0.0] * d for _ in range(d)] for _ in range(nv)],
                ))
            else:
                layers.append(dict(K=[], V=[], idx_raw=[]))
        hist = (c["ple_conv_k"] - 1) * c["ple_ngram"]
        return dict(pos=0, layers=layers, prev_tokens=[],
                    ple_conv_hist=[[0.0] * (c["hc"] * c["hidden"])
                                   for _ in range(hist)])

    def snapshot(self, state):
        return copy.deepcopy(state)

    def state_floats(self, state):
        n = 0
        def count(x):
            nonlocal n
            if isinstance(x, list):
                for v in x:
                    count(v)
            elif isinstance(x, float):
                n += 1
        for L in state["layers"]:
            for v in L.values():
                count(v)
        count(state["ple_conv_hist"])
        return n

    # ---- hyper-connections --------------------------------------------------
    def hc_mix(self, res, w):
        c = self.c
        hc, H = c["hc"], c["hidden"]
        xn = [rmsnorm(res[s], w["norm"][s]) for s in range(hc)]
        flat = [v for s in range(hc) for v in xn[s]]
        lo = [silu(v / hc) for v in matvec(w["down"], flat)]
        gate = matvec(w["up"], lo)
        mixed = [sum(sigmoid(gate[s * H + i]) * xn[s][i] for s in range(hc)) / hc
                 for i in range(H)]
        inject = None
        if w["inject"] is not None:
            inject = [v / hc for v in matvec(w["inject"], flat)]
        return mixed, inject

    @staticmethod
    def hc_combine(res, cur, inject):
        return [[res[s][i] + 2.0 * sigmoid(inject[s]) * cur[i]
                 for i in range(len(cur))] for s in range(len(res))]

    # ---- PLE ----------------------------------------------------------------
    def ple_rows(self, token, prev_tokens):
        """Hash rows for one token; prev_tokens oldest..newest (past only)."""
        c = self.c
        n, eos = c["ple_ngram"], c["ple_eos"]
        ctx = [token]
        cut = False
        for s in range(1, n):
            t = prev_tokens[-s] if s <= len(prev_tokens) else None
            if cut or t is None or t == eos:
                cut = True
                ctx.append(eos)
            else:
                ctx.append(t)
        rows = []
        for gram in range(2, n + 1):
            mixed = (ctx[0] * self.ple_multipliers[0]) & (2**64 - 1)
            for j in range(1, gram):
                mixed ^= (ctx[j] * self.ple_multipliers[j]) & (2**64 - 1)
            base = (gram - 2) * c["ple_heads_per"]
            for g in range(c["ple_heads_per"]):
                h = base + g
                rows.append(mixed % self.ple_vocab_sizes[h] + self.ple_offsets[h])
        return rows

    def ple_apply(self, res, token, state, L):
        c = self.c
        hc, H = c["hc"], c["hidden"]
        rows = self.ple_rows(token, state["prev_tokens"])
        emb = [v for r in rows for v in self.ple_table[r]]
        key = matvec(L["ple_key"], emb)
        value = matvec(L["ple_value"], emb)

        def grouped(x, w):
            return [v for s in range(hc)
                    for v in rmsnorm(x[s * H:(s + 1) * H], w[s])]

        key_n = grouped(key, L["ple_norm_key"])
        query_n = grouped([v for s in range(hc) for v in res[s]],
                          L["ple_norm_query"])
        gated = []
        for s in range(hc):
            dot = sum(map(mul, key_n[s * H:(s + 1) * H],
                          query_n[s * H:(s + 1) * H])) / math.sqrt(H)
            gate = sigmoid(math.copysign(math.sqrt(max(abs(dot), 1e-6)), dot))
            gated.extend(gate * v for v in value)
        normalized = grouped(gated, L["ple_norm_conv"])
        # depthwise causal conv, dilated by ngram:
        # out[ch] = silu(sum_k w[k][ch] * x_{t-(K-1-k)*dil}[ch])
        hist = state["ple_conv_hist"]  # oldest..newest, len (K-1)*dil
        dil, K = c["ple_ngram"], c["ple_conv_k"]
        conv_out = []
        for ch in range(hc * H):
            acc = 0.0
            for k in range(K):
                back = (K - 1 - k) * dil
                src = normalized if back == 0 else hist[-back]
                acc += L["ple_conv_w"][k][ch] * src[ch]
            conv_out.append(silu(acc))
        state["ple_conv_hist"] = (hist + [normalized])[-len(hist):] if hist else []
        return [[res[s][i] + gated[s * H + i] + conv_out[s * H + i]
                 for i in range(H)] for s in range(hc)]

    # ---- linear (gated delta net) layer -------------------------------------
    def linear_layer(self, x, L, st):
        c = self.c
        nk, nv, d = c["ssm_nk"], c["ssm_nv"], c["ssm_d"]
        qkv = matvec(L["wqkv"], x)
        z = matvec(L["wz"], x)
        alpha = matvec(L["walpha"], x)
        beta_raw = matvec(L["wbeta"], x)
        rows = st["conv_window"] + [qkv]
        conv = [silu(sum(L["conv_w"][k][ch] * rows[k][ch]
                         for k in range(c["conv_k"])))
                for ch in range(len(qkv))]
        st["conv_window"] = rows[-(c["conv_k"] - 1):] if c["conv_k"] > 1 else []
        q = [l2norm(conv[h * d:(h + 1) * d]) for h in range(nk)]
        k_ = [l2norm(conv[(nk + h) * d:(nk + h + 1) * d]) for h in range(nk)]
        v = [conv[(2 * nk + h) * d:(2 * nk + h + 1) * d] for h in range(nv)]
        out = []
        scale = 1.0 / math.sqrt(d)
        for h in range(nv):
            kh, qh = k_[h % nk], q[h % nk]
            S = st["S"][h]  # S[i][j], i=key dim, j=value dim
            decay = math.exp(L["ssm_a"][h] * softplus(alpha[h] + L["ssm_dt"][h]))
            beta = sigmoid(beta_raw[h])
            delta = []
            for j in range(d):
                mem = sum(S[i][j] * kh[i] for i in range(d)) * decay
                delta.append(beta * (v[h][j] - mem))
            for i in range(d):
                for j in range(d):
                    S[i][j] = S[i][j] * decay + kh[i] * delta[j]
            oh = [sum(S[i][j] * qh[i] for i in range(d)) * scale for j in range(d)]
            oh = rmsnorm(oh, L["ssm_norm"])
            out.extend(oh[j] * sigmoid(z[h * d + j]) for j in range(d))
        return matvec(L["ssm_out"], out)

    # ---- full attention + QSA ----------------------------------------------
    def qsa_selection(self, x, L, st, pos):
        """Cells kept for this query: top pooled blocks + incomplete tail."""
        c = self.c
        ratio = c["compress_ratio"]
        n_ctx = pos + 1
        if not c["qsa"] or ratio == 0:
            return list(range(n_ctx))
        n_blocks = n_ctx // ratio
        tail = list(range(n_blocks * ratio, n_ctx))
        if n_blocks == 0:
            return tail
        q_raw = matvec(L["idx_q"], x)
        idim = c["indexer_dim"]
        q = [rope(rmsnorm(q_raw[h * idim:(h + 1) * idim], L["idx_q_norm"]),
                  pos, c) for h in range(c["indexer_heads"])]
        scores = []
        for b in range(n_blocks):
            mean = [sum(st["idx_raw"][b * ratio + m][i] for m in range(ratio)) / ratio
                    for i in range(idim)]
            pooled = rope(rmsnorm(mean, L["idx_k_norm"]), b * ratio, c)
            score = sum(max(sum(map(mul, qh, pooled)), 0.0) for qh in q) \
                / math.sqrt(idim)
            scores.append(score)
        n_top = min(n_blocks, c["indexer_top_k"] // ratio)
        top = sorted(range(n_blocks), key=lambda b: (-scores[b], b))[:n_top]
        cells = sorted([b * ratio + m for b in top for m in range(ratio)] + tail)
        return cells

    def full_layer(self, x, L, st, pos):
        c = self.c
        nh, nkv, d = c["n_head"], c["n_head_kv"], c["head_dim"]
        # indexer raw key for this token enters the cache before selection,
        # so a block completing at this token is visible to it.
        st["idx_raw"].append(matvec(L["idx_k"], x))
        self.last_full_input = (list(x), pos)
        cells = self.qsa_selection(x, L, st, pos)
        self.last_selection = cells
        qfull = matvec(L["wq"], x)
        kraw = matvec(L["wk"], x)
        vraw = matvec(L["wv"], x)
        K = [rope(rmsnorm(kraw[h * d:(h + 1) * d], L["k_norm"]), pos, c)
             for h in range(nkv)]
        V = [vraw[h * d:(h + 1) * d] for h in range(nkv)]
        st["K"].append(K)
        st["V"].append(V)
        out = []
        group = nh // nkv
        for h in range(nh):
            q = rope(rmsnorm(qfull[h * 2 * d:h * 2 * d + d], L["q_norm"]), pos, c)
            gate = qfull[h * 2 * d + d:(h + 1) * 2 * d]
            kvh = h // group
            scores = [sum(map(mul, q, st["K"][t][kvh])) / math.sqrt(d)
                      for t in cells]
            mx = max(scores)
            exps = [math.exp(s - mx) for s in scores]
            denom = sum(exps)
            oh = [sum(exps[n] * st["V"][cells[n]][kvh][j]
                      for n in range(len(cells))) / denom for j in range(d)]
            out.extend(oh[j] * sigmoid(gate[j]) for j in range(d))
        return matvec(L["wo"], out)

    # ---- MoE FFN --------------------------------------------------------------
    @staticmethod
    def expert_ffn(exp, x):
        g = matvec(exp["gate"], x)
        u = matvec(exp["up"], x)
        return matvec(exp["down"], [silu(g[i]) * u[i] for i in range(len(g))])

    def moe_layer(self, x, L):
        c = self.c
        logits = matvec(L["router"], x)
        order = sorted(range(c["n_expert"]), key=lambda e: (-logits[e], e))
        sel = order[:c["n_expert_used"]]
        exps = [math.exp(logits[e] - max(logits[e] for e in sel)) for e in sel]
        weights = {e: exps[i] / sum(exps) for i, e in enumerate(sel)}
        out = [0.0] * c["hidden"]
        todo = range(c["n_expert"]) if c["dense_moe"] else sel
        for e in todo:
            w = weights.get(e, 0.0)
            y = self.expert_ffn(L["experts"][e], x)
            for i in range(c["hidden"]):
                out[i] += w * y[i]
        shared = self.expert_ffn(L["shexp"], x)
        sg = sigmoid(matvec(L["shexp_gate"], x)[0])
        return [out[i] + sg * shared[i] for i in range(c["hidden"])]

    # ---- forward --------------------------------------------------------------
    def step(self, token, state):
        c = self.c
        if not 0 <= token < c["vocab"]:
            raise ValueError(f"token id {token} >= vocab {c['vocab']}")
        emb = self.tok_embd[token]
        res = [list(emb) for _ in range(c["hc"])]
        for il, L in enumerate(self.layers):
            if il == c["ple_layer"]:
                res = self.ple_apply(res, token, state, L)
            mixed, inject = self.hc_mix(res, L["hc_attn"])
            if is_recurrent(c, il):
                cur = self.linear_layer(mixed, L, state["layers"][il])
            else:
                cur = self.full_layer(mixed, L, state["layers"][il], state["pos"])
            res = self.hc_combine(res, cur, inject)
            mixed, inject = self.hc_mix(res, L["hc_ffn"])
            cur = self.moe_layer(mixed, L)
            res = self.hc_combine(res, cur, inject)
        mixed, _ = self.hc_mix(res, self.hc_head)
        logits = matvec(self.tok_embd, mixed)
        state["prev_tokens"].append(token)
        state["pos"] += 1
        return logits

    def run(self, tokens, state=None):
        state = state if state is not None else self.new_state()
        return [self.step(t, state) for t in tokens], state

    def generate(self, prompt, n):
        logits_list, state = self.run(prompt)
        logits = logits_list[-1]
        out = []
        for _ in range(n):
            nxt = max(range(len(logits)), key=lambda i: (logits[i], -i))
            out.append(nxt)
            logits = self.step(nxt, state)
        return out
