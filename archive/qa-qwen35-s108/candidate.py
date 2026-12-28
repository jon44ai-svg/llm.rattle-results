#!/usr/bin/env python3
"""s108 candidate: engine-shaped Qwen3.5 hybrid forward.

Batched prefill / chunked prefill / 1-token decode with KV cache on
full layers and conv-window + delta state on linear layers, fused
and separate tensor forms, state snapshot/restore. Mutation flags
exist only as negative controls for check.py H6; default is the
correct semantics (README). Shares no math code with oracle.py.
"""
from __future__ import annotations

import copy
import math

import numpy as np

MUTATIONS = frozenset({
    "grouped_v", "no_gate", "conv_flip", "norm_plus1",
    "delta_pre_read", "rope_normal", "beta_alpha_swap",
    "ffn_residual_post",
})


class Candidate:
    def __init__(self, cfg, w, mutations=frozenset()):
        unknown = set(mutations) - MUTATIONS
        if unknown:
            raise ValueError(f"unknown mutations {unknown}")
        self.cfg, self.w, self.mut = cfg, w, frozenset(mutations)
        self.reset()

    def reset(self):
        cfg = self.cfg
        self.pos = 0
        self.kv = [None if cfg.recurrent[i] else (None, None)
                   for i in range(cfg.n_layer)]
        self.conv_hist = [np.zeros((cfg.conv_k - 1, cfg.conv_dim))
                          if cfg.recurrent[i] else None
                          for i in range(cfg.n_layer)]
        self.delta_s = [np.zeros((cfg.n_v, cfg.state, cfg.state))
                        if cfg.recurrent[i] else None
                        for i in range(cfg.n_layer)]

    def snapshot(self):
        return copy.deepcopy((self.pos, self.kv, self.conv_hist,
                              self.delta_s))

    def restore(self, snap):
        self.pos, self.kv, self.conv_hist, self.delta_s = copy.deepcopy(snap)

    def state_arrays(self):
        out = {}
        for i in range(self.cfg.n_layer):
            if self.cfg.recurrent[i]:
                out[f"conv{i}"] = self.conv_hist[i]
                out[f"delta{i}"] = self.delta_s[i]
            else:
                out[f"k{i}"], out[f"v{i}"] = self.kv[i]
        return out

    # -- helpers -----------------------------------------------------
    def _norm_w(self, name):
        w = self.w[name]
        return w + 1.0 if "norm_plus1" in self.mut else w

    def _rms(self, x, name):
        cfg = self.cfg
        return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + cfg.eps)
                * self._norm_w(name))

    @staticmethod
    def _silu(x):
        return x / (1.0 + np.exp(-x))

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    def _rope(self, x, positions):
        """x: (T, heads, head_dim); positions: (T, 4). Partial IMRoPE."""
        cfg = self.cfg
        half = cfg.rope_dim // 2
        pos = np.asarray(positions, dtype=np.float64)  # (T,4)
        chosen = np.empty((len(positions), half))
        for i in range(half):
            if i % 3 == 1 and i < 3 * cfg.sections[1]:
                chosen[:, i] = pos[:, 1]
            elif i % 3 == 2 and i < 3 * cfg.sections[2]:
                chosen[:, i] = pos[:, 2]
            elif i % 3 == 0 and i < 3 * cfg.sections[0]:
                chosen[:, i] = pos[:, 0]
            else:
                chosen[:, i] = pos[:, 3]
        freqs = cfg.theta ** (-2.0 * np.arange(half) / cfg.rope_dim)
        ang = chosen * freqs[None, :]                    # (T,half)
        cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        out = x.copy()
        if "rope_normal" in self.mut:  # adjacent pairs (wrong for qwen35)
            a, b = x[..., 0:2 * half:2], x[..., 1:2 * half:2]
            out[..., 0:2 * half:2] = a * cos - b * sin
            out[..., 1:2 * half:2] = a * sin + b * cos
        else:                          # NEOX pairs (i, i+half)
            a, b = x[..., :half], x[..., half:2 * half]
            out[..., :half] = a * cos - b * sin
            out[..., half:2 * half] = a * sin + b * cos
        return out

    # -- layers ------------------------------------------------------
    def _linear(self, i, xn):
        cfg, w, p = self.cfg, self.w, f"blk.{i}."
        if p + "attn_qkv_gate.weight" in w:
            qkvz = xn @ w[p + "attn_qkv_gate.weight"].T
            qkv, z = qkvz[:, :cfg.conv_dim], qkvz[:, cfg.conv_dim:]
        else:
            qkv = xn @ w[p + "attn_qkv.weight"].T
            z = xn @ w[p + "attn_gate.weight"].T
        if p + "ssm_beta_alpha.weight" in w:
            ba = xn @ w[p + "ssm_beta_alpha.weight"].T
            beta_raw, alpha = ba[:, :cfg.n_v], ba[:, cfg.n_v:]
        else:
            beta_raw = xn @ w[p + "ssm_beta.weight"].T
            alpha = xn @ w[p + "ssm_alpha.weight"].T
        if "beta_alpha_swap" in self.mut:
            beta_raw, alpha = alpha, beta_raw
        beta = self._sigmoid(beta_raw)                              # (T,n_v)
        gate = w[p + "ssm_a"][None, :] * np.logaddexp(
            0.0, alpha + w[p + "ssm_dt.bias"][None, :])             # (T,n_v)
        padded = np.vstack([self.conv_hist[i], qkv])
        conv_w = w[p + "ssm_conv1d.weight"]                         # (cd,k)
        if "conv_flip" in self.mut:
            conv_w = conv_w[:, ::-1]
        conv_out = np.zeros_like(qkv)
        for tap in range(cfg.conv_k):
            conv_out += padded[tap:tap + len(qkv)] * conv_w[None, :, tap]
        conv_out = self._silu(conv_out)
        self.conv_hist[i] = padded[-(cfg.conv_k - 1):].copy()
        t = len(xn)
        q = conv_out[:, :cfg.key_dim].reshape(t, cfg.n_k, cfg.state)
        k = conv_out[:, cfg.key_dim:2 * cfg.key_dim].reshape(
            t, cfg.n_k, cfg.state)
        v = conv_out[:, 2 * cfg.key_dim:].reshape(t, cfg.n_v, cfg.state)
        q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + cfg.eps)
        k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + cfg.eps)
        if "grouped_v" in self.mut:
            head_map = [hv // (cfg.n_v // cfg.n_k) for hv in range(cfg.n_v)]
        else:
            head_map = [hv % cfg.n_k for hv in range(cfg.n_v)]
        s = self.delta_s[i]
        head_out = np.zeros((t, cfg.n_v, cfg.state))
        for j in range(t):
            qh, kh = q[j][head_map], k[j][head_map]                 # (n_v,st)
            s = s * np.exp(gate[j])[:, None, None]
            if "delta_pre_read" in self.mut:
                head_out[j] = np.einsum("hij,hi->hj", s, qh)
            delta = beta[j][:, None] * (
                v[j] - np.einsum("hij,hi->hj", s, kh))
            s = s + kh[:, :, None] * delta[:, None, :]
            if "delta_pre_read" not in self.mut:
                head_out[j] = np.einsum("hij,hi->hj", s, qh)
        self.delta_s[i] = s
        head_out = head_out / math.sqrt(cfg.state)
        normed = self._rms(head_out, p + "ssm_norm.weight") * self._silu(
            z.reshape(t, cfg.n_v, cfg.state))
        return normed.reshape(t, cfg.value_dim) @ w[p + "ssm_out.weight"].T

    def _full(self, i, xn, positions):
        cfg, w, p = self.cfg, self.w, f"blk.{i}."
        d, t = cfg.head_dim, len(xn)
        if p + "attn_qkv.weight" in w:
            qkv = xn @ w[p + "attn_qkv.weight"].T
            qg = qkv[:, :2 * cfg.nq * d]
            kk = qkv[:, 2 * cfg.nq * d:2 * cfg.nq * d + cfg.nkv * d]
            vv = qkv[:, 2 * cfg.nq * d + cfg.nkv * d:]
        else:
            qg = xn @ w[p + "attn_q.weight"].T
            kk = xn @ w[p + "attn_k.weight"].T
            vv = xn @ w[p + "attn_v.weight"].T
        qg = qg.reshape(t, cfg.nq, 2 * d)
        q, gate = qg[:, :, :d], qg[:, :, d:]
        k = kk.reshape(t, cfg.nkv, d)
        v = vv.reshape(t, cfg.nkv, d)
        q = self._rope(self._rms(q, p + "attn_q_norm.weight"), positions)
        k = self._rope(self._rms(k, p + "attn_k_norm.weight"), positions)
        k_cache, v_cache = self.kv[i]
        k_all = k if k_cache is None else np.concatenate([k_cache, k], axis=0)
        v_all = v if v_cache is None else np.concatenate([v_cache, v], axis=0)
        self.kv[i] = (k_all, v_all)
        group = cfg.nq // cfg.nkv
        q_g = q.reshape(t, cfg.nkv, group, d)
        # q_g (T,nkv,group,d), k_all (S,nkv,d) -> (T,nkv,group,S)
        scores = np.einsum("tghd,sgd->tghs", q_g, k_all) / math.sqrt(d)
        q_idx = self.pos + np.arange(t)
        mask = np.arange(k_all.shape[0])[None, :] > q_idx[:, None]
        scores = np.where(mask[:, None, None, :], -np.inf, scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / probs.sum(axis=-1, keepdims=True)
        out = np.einsum("tghs,sgd->tghd", probs, v_all)
        out = out.reshape(t, cfg.nq, d)
        if "no_gate" not in self.mut:
            out = out * self._sigmoid(gate)
        return out.reshape(t, cfg.nq * d) @ w[p + "attn_output.weight"].T

    def step(self, tokens, positions=None):
        """Consume tokens, return (T, vocab) next-token logits."""
        cfg, w = self.cfg, self.w
        tokens = list(tokens)
        if positions is None:
            positions = [(self.pos + j,) * 4 for j in range(len(tokens))]
        else:
            positions = [tuple(p) if isinstance(p, (tuple, list))
                         else (p, p, p, p) for p in positions]
        x = w["token_embd.weight"][tokens].copy()
        for i in range(cfg.n_layer):
            p = f"blk.{i}."
            xn = self._rms(x, p + "attn_norm.weight")
            attn_out = (self._linear(i, xn) if cfg.recurrent[i]
                        else self._full(i, xn, positions))
            residual = x + attn_out
            xn2 = self._rms(residual, p + "post_attention_norm.weight")
            ffn = (self._silu(xn2 @ w[p + "ffn_gate.weight"].T)
                   * (xn2 @ w[p + "ffn_up.weight"].T)) \
                @ w[p + "ffn_down.weight"].T
            base = xn2 if "ffn_residual_post" in self.mut else residual
            x = base + ffn
        self.pos += len(tokens)
        x = self._rms(x, "output_norm.weight")
        head = w.get("output.weight", w["token_embd.weight"])
        return x @ head.T

    def greedy(self, prompt, n_gen):
        logits = self.step(prompt)[-1]
        ids, step_logits = [], []
        for j in range(n_gen):
            step_logits.append(logits)
            nxt = int(np.argmax(logits))
            ids.append(nxt)
            if j + 1 < n_gen:
                logits = self.step([nxt])[-1]
        return ids, step_logits
