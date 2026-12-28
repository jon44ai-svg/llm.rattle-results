#!/usr/bin/env python3
"""s108 oracle: naive Qwen3.5 hybrid reference (stand-in for llama.cpp).

Per-token, per-head loops; full attention recomputed over all past
positions; explicit delta-rule state. Semantics from llama.cpp
qwen35.cpp graph + ggml CPU gated_delta_net / ssm_conv / IMRoPE
(see README). Shares no math code with candidate.py.
"""
from __future__ import annotations

import math

import numpy as np


def _rms(x, w, eps):
    return x / math.sqrt(float(np.mean(x * x)) + eps) * w


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x):
    return np.logaddexp(0.0, x)


def _rope(vec, pos4, cfg):
    """Partial IMRoPE, NEOX pairing, on one head vector."""
    out = vec.copy()
    half = cfg.rope_dim // 2
    for i in range(half):
        sector = i
        if sector % 3 == 1 and sector < 3 * cfg.sections[1]:
            p = pos4[1]
        elif sector % 3 == 2 and sector < 3 * cfg.sections[2]:
            p = pos4[2]
        elif sector % 3 == 0 and sector < 3 * cfg.sections[0]:
            p = pos4[0]
        else:
            p = pos4[3]
        ang = p * cfg.theta ** (-2.0 * i / cfg.rope_dim)
        c, s = math.cos(ang), math.sin(ang)
        a, b = vec[i], vec[i + half]
        out[i] = a * c - b * s
        out[i + half] = a * s + b * c
    return out


def logits_all(cfg, w, tokens, positions=None):
    """Next-token logits after each token: list of (vocab,) arrays."""
    if positions is None:
        positions = [(t, t, t, t) for t in range(len(tokens))]
    else:
        positions = [tuple(p) if isinstance(p, (tuple, list))
                     else (p, p, p, p) for p in positions]
    # Per-layer state, rebuilt from scratch every call.
    conv_hist = [np.zeros((cfg.conv_k - 1, cfg.conv_dim))
                 if cfg.recurrent[i] else None for i in range(cfg.n_layer)]
    delta_s = [np.zeros((cfg.n_v, cfg.state, cfg.state))
               if cfg.recurrent[i] else None for i in range(cfg.n_layer)]
    kv = [([], []) if not cfg.recurrent[i] else None
          for i in range(cfg.n_layer)]  # (K list, V list) per full layer

    results = []
    for t, tok in enumerate(tokens):
        x = w["token_embd.weight"][tok].copy()
        for i in range(cfg.n_layer):
            p = f"blk.{i}."
            residual = x
            xn = _rms(x, w[p + "attn_norm.weight"], cfg.eps)
            if cfg.recurrent[i]:
                if p + "attn_qkv_gate.weight" in w:
                    qkvz = w[p + "attn_qkv_gate.weight"] @ xn
                    qkv, z = qkvz[:cfg.conv_dim], qkvz[cfg.conv_dim:]
                else:
                    qkv = w[p + "attn_qkv.weight"] @ xn
                    z = w[p + "attn_gate.weight"] @ xn
                if p + "ssm_beta_alpha.weight" in w:
                    ba = w[p + "ssm_beta_alpha.weight"] @ xn
                    beta_raw, alpha = ba[:cfg.n_v], ba[cfg.n_v:]
                else:
                    beta_raw = w[p + "ssm_beta.weight"] @ xn
                    alpha = w[p + "ssm_alpha.weight"] @ xn
                beta = _sigmoid(beta_raw)
                gate = w[p + "ssm_a"] * _softplus(alpha + w[p + "ssm_dt.bias"])
                window = np.vstack([conv_hist[i], qkv[None, :]])
                conv_hist[i] = window[1:]
                conv_w = w[p + "ssm_conv1d.weight"]  # (conv_dim, k)
                conv_out = _silu(np.sum(window.T * conv_w, axis=1))
                q = conv_out[:cfg.key_dim].reshape(cfg.n_k, cfg.state)
                k = conv_out[cfg.key_dim:2 * cfg.key_dim].reshape(
                    cfg.n_k, cfg.state)
                v = conv_out[2 * cfg.key_dim:].reshape(cfg.n_v, cfg.state)
                q = q / np.sqrt(np.sum(q * q, axis=1, keepdims=True) + cfg.eps)
                k = k / np.sqrt(np.sum(k * k, axis=1, keepdims=True) + cfg.eps)
                head_out = np.zeros((cfg.n_v, cfg.state))
                for hv in range(cfg.n_v):
                    hk = hv % cfg.n_k  # tiled broadcast (Qwen3.5)
                    s = delta_s[i][hv] * math.exp(gate[hv])
                    delta = beta[hv] * (v[hv] - s.T @ k[hk])
                    s = s + np.outer(k[hk], delta)
                    delta_s[i][hv] = s
                    head_out[hv] = (s.T @ q[hk]) / math.sqrt(cfg.state)
                z_h = z.reshape(cfg.n_v, cfg.state)
                normed = np.stack([
                    _rms(head_out[hv], w[p + "ssm_norm.weight"], cfg.eps)
                    * _silu(z_h[hv]) for hv in range(cfg.n_v)])
                attn_out = w[p + "ssm_out.weight"] @ normed.reshape(-1)
            else:
                d = cfg.head_dim
                if p + "attn_qkv.weight" in w:
                    qkv = w[p + "attn_qkv.weight"] @ xn
                    qg = qkv[:2 * cfg.nq * d]
                    kk = qkv[2 * cfg.nq * d:2 * cfg.nq * d + cfg.nkv * d]
                    vv = qkv[2 * cfg.nq * d + cfg.nkv * d:]
                else:
                    qg = w[p + "attn_q.weight"] @ xn
                    kk = w[p + "attn_k.weight"] @ xn
                    vv = w[p + "attn_v.weight"] @ xn
                q_heads, gate_heads = [], []
                for hd in range(cfg.nq):
                    seg = qg[hd * 2 * d:(hd + 1) * 2 * d]
                    q_heads.append(_rope(
                        _rms(seg[:d], w[p + "attn_q_norm.weight"], cfg.eps),
                        positions[t], cfg))
                    gate_heads.append(seg[d:])
                k_heads = [_rope(_rms(kk[hd * d:(hd + 1) * d],
                                      w[p + "attn_k_norm.weight"], cfg.eps),
                                 positions[t], cfg)
                           for hd in range(cfg.nkv)]
                v_heads = [vv[hd * d:(hd + 1) * d] for hd in range(cfg.nkv)]
                kv[i][0].append(k_heads)
                kv[i][1].append(v_heads)
                group = cfg.nq // cfg.nkv
                out_heads = []
                for hd in range(cfg.nq):
                    kvh = hd // group
                    scores = np.array([
                        float(q_heads[hd] @ kv[i][0][j][kvh])
                        / math.sqrt(d) for j in range(t + 1)])
                    scores = scores - scores.max()
                    probs = np.exp(scores) / np.sum(np.exp(scores))
                    acc = np.zeros(d)
                    for j in range(t + 1):
                        acc = acc + probs[j] * kv[i][1][j][kvh]
                    out_heads.append(acc * _sigmoid(gate_heads[hd]))
                attn_out = (w[p + "attn_output.weight"]
                            @ np.concatenate(out_heads))
            residual = residual + attn_out
            xn2 = _rms(residual, w[p + "post_attention_norm.weight"], cfg.eps)
            ffn = w[p + "ffn_down.weight"] @ (
                _silu(w[p + "ffn_gate.weight"] @ xn2)
                * (w[p + "ffn_up.weight"] @ xn2))
            x = residual + ffn
        x = _rms(x, w["output_norm.weight"], cfg.eps)
        head = w.get("output.weight", w["token_embd.weight"])
        results.append(head @ x)
    return results


def greedy(cfg, w, prompt, n_gen):
    """Oracle greedy answer: (gen_ids, per-step logits incl. prompt last)."""
    ids, step_logits = [], []
    for _ in range(n_gen):
        logits = logits_all(cfg, w, prompt + ids)[-1]
        step_logits.append(logits)
        ids.append(int(np.argmax(logits)))
    return ids, step_logits
