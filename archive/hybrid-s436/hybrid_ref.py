"""s436 exact reference for Qwen3.5/Qwen4 hybrid layers. Pure stdlib.

Synthetic/design only: no weights, no download. See README.md for the
contract, hypotheses, and the open checks isolated behind flags here.
All vectors are list[float]; matrices are list of rows.
"""
import math
from fractions import Fraction


# --- scalar helpers -------------------------------------------------------
def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    if x > 20.0:
        return x
    if x < -30.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def rms_norm(x, w, eps=1e-6):
    ms = sum(v * v for v in x) / len(x)
    inv = 1.0 / math.sqrt(ms + eps)
    return [v * inv * wi for v, wi in zip(x, w)]


def l2_norm(x, eps=1e-6):
    inv = 1.0 / math.sqrt(sum(v * v for v in x) + eps)
    return [v * inv for v in x]


def matvec(mat_rows, x):
    """mat_rows: [out][in]; returns [out]."""
    return [sum(w * v for w, v in zip(row, x)) for row in mat_rows]


# --- config / schedule ----------------------------------------------------
class HybridConfig:
    def __init__(self, n_layer, full_attention_interval=4,
                 recurrent_layers=None, nk=16, nv=32, dk=128, dv=128,
                 conv_k=4, head_dim=256, rotary_dim=64,
                 rope_sections=(11, 11, 10), rope_theta=10000000.0):
        if full_attention_interval < 1:
            raise ValueError("full_attention_interval < 1")
        if nk < 1 or nv < 1 or nv % nk != 0:
            raise ValueError("nv must be a positive multiple of nk")
        if dk < 1 or dv < 1 or conv_k < 1:
            raise ValueError("dk/dv/conv_k must be >= 1")
        if rotary_dim % 2 != 0 or rotary_dim > head_dim or rotary_dim < 0:
            raise ValueError("rotary_dim must be even, 0 <= rotary_dim <= head_dim")
        if sum(rope_sections) != rotary_dim // 2:
            raise ValueError("rope_sections must sum to rotary_dim/2")
        if recurrent_layers is not None and len(recurrent_layers) != n_layer:
            raise ValueError("recurrent_layers length != n_layer")
        self.n_layer = n_layer
        self.interval = full_attention_interval
        self.recurrent_layers = recurrent_layers
        self.nk, self.nv, self.dk, self.dv = nk, nv, dk, dv
        self.conv_k = conv_k
        self.head_dim, self.rotary_dim = head_dim, rotary_dim
        self.rope_sections = tuple(rope_sections)
        self.rope_theta = rope_theta

    @property
    def conv_dim(self):
        return 2 * self.nk * self.dk + self.nv * self.dv

    def is_recurrent(self, layer):
        if self.recurrent_layers is not None:
            return bool(self.recurrent_layers[layer])
        return (layer + 1) % self.interval != 0

    def linear_state_floats(self):
        return (self.conv_k - 1) * self.conv_dim + self.nv * self.dk * self.dv

    def linear_state_bytes(self):
        return 4 * self.linear_state_floats()


# --- causal depthwise conv -------------------------------------------------
def conv_step(window, cur, conv_w):
    """window: last K-1 qkv rows (oldest..newest); cur: current row.
    conv_w: [conv_dim][K]. Returns (silu(conv) row, new window)."""
    rows = window + [cur]
    k = len(rows)
    out = []
    for c in range(len(cur)):
        acc = 0.0
        for j in range(k):
            acc += rows[j][c] * conv_w[c][j]
        out.append(silu(acc))
    return out, rows[1:]


# --- gated delta rule ------------------------------------------------------
# Open-check flags (README): GGUF v-head order hk = h % nk; ssm_a already
# -exp(A_log). Flip here only, when a real file / llama.cpp says otherwise.
def key_head(h, nk, nv, gguf_order=True):
    return h % nk if gguf_order else h // (nv // nk)


def delta_step(state, q_heads, k_heads, v_heads, beta, decay):
    """state: [nv][dk][dv] mutated in place. q/k: [nk][dk] already
    L2-normalised (q pre-scaled); v: [nv][dv]; beta/decay: [nv]
    (decay = exp(g) in (0,1]). Returns o: [nv][dv]."""
    nv = len(v_heads)
    nk = len(k_heads)
    out = []
    for h in range(nv):
        hk = h % nk
        k = k_heads[hk]
        q = q_heads[hk]
        v = v_heads[h]
        s = state[h]
        dk = len(k)
        dv = len(v)
        d = decay[h]
        for i in range(dk):
            row = s[i]
            for j in range(dv):
                row[j] *= d
        kv_mem = [sum(s[i][j] * k[i] for i in range(dk)) for j in range(dv)]
        delta = [beta[h] * (v[j] - kv_mem[j]) for j in range(dv)]
        for i in range(dk):
            ki = k[i]
            row = s[i]
            for j in range(dv):
                row[j] += ki * delta[j]
        out.append([sum(s[i][j] * q[i] for i in range(dk)) for j in range(dv)])
    return out


def gated_rms_norm(o_heads, z_heads, w, eps=1e-6):
    """ssm_norm x SiLU(z), per head. No +1 on w."""
    return [[a * silu(b) for a, b in zip(rms_norm(o, w, eps), z)]
            for o, z in zip(o_heads, z_heads)]


class LinearLayerState:
    def __init__(self, cfg):
        self.window = [[0.0] * cfg.conv_dim for _ in range(cfg.conv_k - 1)]
        self.state = [[[0.0] * cfg.dv for _ in range(cfg.dk)]
                      for _ in range(cfg.nv)]

    def element_count(self):
        n = sum(len(r) for r in self.window)
        n += sum(len(row) for head in self.state for row in head)
        return n


def linear_layer_step(cfg, weights, st, x_in):
    """One decode token. weights keys: attn_norm, attn_qkv, attn_gate,
    ssm_conv1d, ssm_alpha, ssm_beta, ssm_a, ssm_dt_bias, ssm_norm,
    ssm_out. Matrices [out][in]. Returns output vector (pre-residual)."""
    x = rms_norm(x_in, weights["attn_norm"])
    qkv = matvec(weights["attn_qkv"], x)
    z = matvec(weights["attn_gate"], x)
    alpha = matvec(weights["ssm_alpha"], x)
    beta_raw = matvec(weights["ssm_beta"], x)
    conv, st.window = conv_step(st.window, qkv, weights["ssm_conv1d"])
    kd = cfg.nk * cfg.dk
    q = [l2_norm(conv[h * cfg.dk:(h + 1) * cfg.dk]) for h in range(cfg.nk)]
    scale = cfg.dk ** -0.5
    q = [[v * scale for v in head] for head in q]
    k = [l2_norm(conv[kd + h * cfg.dk:kd + (h + 1) * cfg.dk])
         for h in range(cfg.nk)]
    v = [conv[2 * kd + h * cfg.dv:2 * kd + (h + 1) * cfg.dv]
         for h in range(cfg.nv)]
    beta = [sigmoid(b) for b in beta_raw]
    decay = [math.exp(weights["ssm_a"][h] *
                      softplus(alpha[h] + weights["ssm_dt_bias"][h]))
             for h in range(cfg.nv)]
    o = delta_step(st.state, q, k, v, beta, decay)
    z_heads = [z[h * cfg.dv:(h + 1) * cfg.dv] for h in range(cfg.nv)]
    o = gated_rms_norm(o, z_heads, weights["ssm_norm"])
    flat = [val for head in o for val in head]
    return matvec(weights["ssm_out"], flat)


def linear_layer_sequence(cfg, weights, xs):
    """Prefill by the same step function; returns (outputs, final state).
    A chunked prefill must match this to its documented tolerance."""
    st = LinearLayerState(cfg)
    return [linear_layer_step(cfg, weights, st, x) for x in xs], st


# --- full-attention pieces --------------------------------------------------
def split_q_gate(q_proj_out, n_head, head_dim):
    """attn_q output [n_head*2*head_dim] -> (q [n_head][head_dim],
    gate [n_head][head_dim]), split per head."""
    q, gate = [], []
    for h in range(n_head):
        base = h * 2 * head_dim
        q.append(q_proj_out[base:base + head_dim])
        gate.append(q_proj_out[base + head_dim:base + 2 * head_dim])
    return q, gate


def apply_output_gate(attn_out_heads, gate_heads):
    return [[a * sigmoid(g) for a, g in zip(o, gate)]
            for o, gate in zip(attn_out_heads, gate_heads)]


def imrope(vec, positions, cfg):
    """Partial interleaved M-RoPE on one head vector.
    positions: (t, h, w). Rotary pairs assigned interleaved across axes
    in proportion to rope_sections: pair j takes axis by cycling
    t,h,w,... skipping exhausted sections. Tail beyond rotary_dim is
    returned bitwise unchanged. Text-only (t==h==w) reduces to RoPE."""
    out = list(vec)
    rd = cfg.rotary_dim
    if rd == 0:
        return out
    remaining = list(cfg.rope_sections)
    axis_of_pair = []
    axis = 0
    while len(axis_of_pair) < rd // 2:
        if remaining[axis] > 0:
            axis_of_pair.append(axis)
            remaining[axis] -= 1
        axis = (axis + 1) % 3
    for pair in range(rd // 2):
        pos = positions[axis_of_pair[pair]]
        freq = cfg.rope_theta ** (-2.0 * pair / rd)
        ang = pos * freq
        c, s = math.cos(ang), math.sin(ang)
        a, b = vec[2 * pair], vec[2 * pair + 1]
        out[2 * pair] = a * c - b * s
        out[2 * pair + 1] = a * s + b * c
    return out


# --- exact rational core (H2) ----------------------------------------------
def delta_step_exact(state, k, v, beta, decay):
    """Single head, Fractions. state [dk][dv] mutated; returns o for q=k
    scaled by 1 (caller supplies exact q separately if needed)."""
    dk, dv = len(k), len(v)
    for i in range(dk):
        for j in range(dv):
            state[i][j] *= decay
    kv_mem = [sum(state[i][j] * k[i] for i in range(dk)) for j in range(dv)]
    delta = [beta * (v[j] - kv_mem[j]) for j in range(dv)]
    for i in range(dk):
        for j in range(dv):
            state[i][j] += k[i] * delta[j]
    return state


def conv_exact(rows, conv_w):
    """rows: K rows of Fractions; conv_w [dim][K]; no SiLU (transcendental)."""
    return [sum(rows[j][c] * conv_w[c][j] for j in range(len(rows)))
            for c in range(len(rows[0]))]
