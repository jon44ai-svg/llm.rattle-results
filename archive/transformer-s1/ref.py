#!/usr/bin/env python3
"""S1 synthetic multi-layer transformer + KV cache + greedy decode oracle.

Python f64 oracle for s1.rt (f32). Dims are PARAMETERS (env-overridable
here, consts in s1.rt; run.sh keeps them in sync for L variants):

  H=64 hidden, D=32 head_dim (NQ*D=128 != H: decoupled, like Qwen3-0.6B
  16*128=2048 != 1024), NQ=4, NKV=2 (GQA group 2), I=192, V=128,
  L=3 layers (env L), CTX cap 64, RoPE theta=1e6 NeoX, eps=1e-6,
  QK-norm per head before RoPE, SwiGLU silu(gate)*up, tied embeddings
  (logits = emb @ rmsnorm(x, output_norm)), no biases anywhere.

Weights: shared LCG spec with s1.rt, generated in f32, forward in f64.
Generation order: emb[V,H]; per layer: attn_norm, Wq, Wk, Wv, q_norm,
k_norm, Wo, ffn_norm, Wgate, Wup, Wdown; output_norm.
Scales 1/sqrt(fan_in); norm weights 1+0.1*(2u-1).

Protocol: prompt tokens PROMPT fed one at a time (prefill-as-decode,
KV cache append per position). After the last prompt token and after
each generated token, logits -> argmax (first-max tie-break) = next
token. GEN=20 greedy tokens produced; total positions 4+20-1 fed...
precisely: feed prompt (4 steps, logits each step, only last step's
argmax kept as gen[0]), then feed gen[0..GEN-2] (19 steps) producing
gen[1..GEN-1]. Dumped: every fed step's logits + argmax + top2 gap.

Dump format (shared with s1.rt):
  step <pos> <in_tok> <argmax> <top1:.10f> <top2:.10f>
  vals logits <pos> <i> <value:.10f>
  gen <i> <tok>
Negative controls via env NEG=skip_qknorm|gqa_interleave|rope_interleaved
(must FAIL compare.py).
"""
import math
import os
import sys

import numpy as np

H = int(os.environ.get("H", 64))
D = int(os.environ.get("D", 32))
NQ = int(os.environ.get("NQ", 4))
NKV = int(os.environ.get("NKV", 2))
I = int(os.environ.get("I", 192))
V = int(os.environ.get("V", 128))
L = int(os.environ.get("L", 3))
CTX = 64
GEN = 20
PROMPT = [3, 17, 42, 5]
THETA, EPS = 1_000_000.0, 1e-6
NEG = os.environ.get("NEG", "")
MASK = (1 << 64) - 1


class Gen:
    def __init__(self, seed=0x9E3779B97F4A7C15):
        self.seed = seed

    def u(self):
        self.seed = (self.seed * 6364136223846793005 + 1442695040888963407) & MASK
        word = self.seed ^ (self.seed >> 33)
        return np.float32(word >> 40) / np.float32(16777216.0)

    def mat(self, rows, cols):
        s = np.float32(1.0 / math.sqrt(cols))
        return np.array(
            [float((np.float32(2.0) * self.u() - np.float32(1.0)) * s)
             for _ in range(rows * cols)], dtype=np.float64).reshape(rows, cols)

    def normw(self, n):
        return np.array(
            [float(np.float32(1.0) + np.float32(0.1) *
                   (np.float32(2.0) * self.u() - np.float32(1.0)))
             for _ in range(n)], dtype=np.float64)


def rmsnorm(x, w):
    return x * w / math.sqrt(float(np.mean(x * x)) + EPS)


def rope(v, pos, nheads):
    out = v.copy()
    for j in range(nheads):
        base = j * D
        for i in range(D // 2):
            freq = THETA ** (-2.0 * i / D)
            c, s = math.cos(pos * freq), math.sin(pos * freq)
            if NEG == "rope_interleaved":
                a, b = v[base + 2 * i], v[base + 2 * i + 1]
                out[base + 2 * i] = a * c - b * s
                out[base + 2 * i + 1] = b * c + a * s
            else:  # NeoX rotate-half (DESIGN trap #3)
                a, b = v[base + i], v[base + i + D // 2]
                out[base + i] = a * c - b * s
                out[base + i + D // 2] = b * c + a * s
    return out


def main():
    assert NQ % NKV == 0 and D % 2 == 0
    g = Gen()
    emb = g.mat(V, H)
    layers = []
    for _ in range(L):
        layers.append(dict(
            attn_norm=g.normw(H), wq=g.mat(NQ * D, H), wk=g.mat(NKV * D, H),
            wv=g.mat(NKV * D, H), q_norm=g.normw(D), k_norm=g.normw(D),
            wo=g.mat(H, NQ * D), ffn_norm=g.normw(H),
            wgate=g.mat(I, H), wup=g.mat(I, H), wdown=g.mat(H, I)))
    output_norm = g.normw(H)

    # KV cache [layer][kv_head][pos][D], f64 here / f32 in Rattle.
    kcache = np.zeros((L, NKV, CTX, D))
    vcache = np.zeros((L, NKV, CTX, D))
    group = NQ // NKV
    lines = []

    def forward(tok, pos):
        assert pos < CTX
        x = emb[tok].copy()  # tied embedding row, no scale (trap #7)
        for li, ly in enumerate(layers):
            h = rmsnorm(x, ly["attn_norm"])
            q, k, v = ly["wq"] @ h, ly["wk"] @ h, ly["wv"] @ h
            if NEG != "skip_qknorm":  # QK-norm before RoPE (trap #2)
                q = np.concatenate([rmsnorm(q[j*D:(j+1)*D], ly["q_norm"])
                                    for j in range(NQ)])
                k = np.concatenate([rmsnorm(k[j*D:(j+1)*D], ly["k_norm"])
                                    for j in range(NKV)])
            q, k = rope(q, pos, NQ), rope(k, pos, NKV)  # v not roped
            for j in range(NKV):
                kcache[li, j, pos] = k[j*D:(j+1)*D]
                vcache[li, j, pos] = v[j*D:(j+1)*D]
            attn = np.zeros(NQ * D)
            for j in range(NQ):
                kv = (j % NKV) if NEG == "gqa_interleave" else j // group
                scores = np.array(
                    [float(q[j*D:(j+1)*D] @ kcache[li, kv, s]) / math.sqrt(D)
                     for s in range(pos + 1)])
                e = np.exp(scores - scores.max())
                p = e / e.sum()
                for s in range(pos + 1):
                    attn[j*D:(j+1)*D] += p[s] * vcache[li, kv, s]
            x = x + ly["wo"] @ attn
            h2 = rmsnorm(x, ly["ffn_norm"])
            gate, up = ly["wgate"] @ h2, ly["wup"] @ h2
            act = (gate / (1.0 + np.exp(-gate))) * up  # silu(gate)*up
            x = x + ly["wdown"] @ act
        return emb @ rmsnorm(x, output_norm)  # tied output projection

    gen = []
    pos = 0
    feed = list(PROMPT)
    while len(gen) < GEN:
        tok = feed.pop(0)
        logits = forward(tok, pos)
        order = np.argsort(-logits, kind="stable")
        nxt, top1, top2 = int(order[0]), logits[order[0]], logits[order[1]]
        lines.append(f"step {pos} {tok} {nxt} {top1:.10f} {top2:.10f}")
        for i, val in enumerate(logits):
            lines.append(f"vals logits {pos} {i} {val:.10f}")
        pos += 1
        if pos >= len(PROMPT):  # prompt consumed: this argmax is generated
            gen.append(nxt)
            if len(gen) < GEN:
                feed.append(nxt)
    for i, t in enumerate(gen):
        lines.append(f"gen {i} {t}")
    sys.stdout.write("\n".join(lines) + "\n")
    print(f"# ref ok L={L} gen={gen}", file=sys.stderr)


if __name__ == "__main__":
    main()
