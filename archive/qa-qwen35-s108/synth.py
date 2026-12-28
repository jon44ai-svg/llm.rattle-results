#!/usr/bin/env python3
"""s108 synthetic Qwen3.5 config + seeded weights (no download).

Weights are a dict of GGUF-layout tensors (names/shapes per the s106
loader contract), stored as numpy arrays with shape = reversed GGUF
dims, i.e. matvec weights are (out, in) and ssm_conv1d is
(conv_dim, conv_kernel) with [:, 0] the oldest tap. Norm weights are
stored values (already +1 by the converter, except ssm_norm);
ssm_a is negative (-exp(A_log)); V heads are in post-converter tiled
order. This module is the only code oracle and candidate share.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    h: int = 32
    n_layer: int = 8
    interval: int = 4            # layers 3,7 full-attn, rest linear
    nq: int = 4
    nkv: int = 2
    head_dim: int = 16
    rope_dim: int = 8            # partial RoPE: first 8 of 16 dims
    sections: tuple = (2, 1, 1, 0)
    theta: float = 1e7
    ffn: int = 64
    vocab: int = 97
    state: int = 8               # ssm head dim (key = value)
    n_k: int = 2
    n_v: int = 4
    conv_k: int = 4
    eps: float = 1e-6

    @property
    def recurrent(self):
        return tuple((i + 1) % self.interval != 0
                     for i in range(self.n_layer))

    @property
    def key_dim(self):
        return self.state * self.n_k

    @property
    def value_dim(self):
        return self.state * self.n_v

    @property
    def conv_dim(self):
        return 2 * self.key_dim + self.value_dim


def make_weights(cfg: Config, seed: int = 108, tied: bool = True):
    rng = np.random.default_rng(seed)
    h, d = cfg.h, cfg.head_dim

    def mat(out, inn, gain=0.5):
        return rng.standard_normal((out, inn)) * (gain / np.sqrt(inn))

    def norm(n):
        return 1.0 + 0.15 * rng.standard_normal(n)

    w = {"token_embd.weight": rng.standard_normal((cfg.vocab, h)) * 0.3,
         "output_norm.weight": norm(h)}
    if not tied:
        w["output.weight"] = mat(cfg.vocab, h)
    for i in range(cfg.n_layer):
        p = f"blk.{i}."
        w[p + "attn_norm.weight"] = norm(h)
        w[p + "post_attention_norm.weight"] = norm(h)
        if cfg.recurrent[i]:
            w[p + "attn_qkv_gate.weight"] = mat(
                2 * cfg.key_dim + 2 * cfg.value_dim, h)
            w[p + "ssm_beta_alpha.weight"] = mat(2 * cfg.n_v, h, gain=1.0)
            w[p + "ssm_conv1d.weight"] = (
                rng.standard_normal((cfg.conv_dim, cfg.conv_k)) * 0.5)
            w[p + "ssm_dt.bias"] = 0.5 * rng.standard_normal(cfg.n_v)
            w[p + "ssm_a"] = -np.exp(0.5 * rng.standard_normal(cfg.n_v) - 0.5)
            w[p + "ssm_norm.weight"] = norm(cfg.state)
            w[p + "ssm_out.weight"] = mat(h, cfg.value_dim)
        else:
            w[p + "attn_q.weight"] = mat(2 * cfg.nq * d, h)
            w[p + "attn_k.weight"] = mat(cfg.nkv * d, h)
            w[p + "attn_v.weight"] = mat(cfg.nkv * d, h)
            w[p + "attn_output.weight"] = mat(h, cfg.nq * d)
            w[p + "attn_q_norm.weight"] = norm(d)
            w[p + "attn_k_norm.weight"] = norm(d)
        w[p + "ffn_gate.weight"] = mat(cfg.ffn, h)
        w[p + "ffn_up.weight"] = mat(cfg.ffn, h)
        w[p + "ffn_down.weight"] = mat(h, cfg.ffn)
    return w


def to_separate(cfg: Config, w):
    """Fused -> separate tensor forms (the other s106-accepted layout)."""
    out = dict(w)
    for i in range(cfg.n_layer):
        p = f"blk.{i}."
        if cfg.recurrent[i]:
            qkvz = out.pop(p + "attn_qkv_gate.weight")
            out[p + "attn_qkv.weight"] = qkvz[:cfg.conv_dim].copy()
            out[p + "attn_gate.weight"] = qkvz[cfg.conv_dim:].copy()
            ba = out.pop(p + "ssm_beta_alpha.weight")
            out[p + "ssm_beta.weight"] = ba[:cfg.n_v].copy()
            out[p + "ssm_alpha.weight"] = ba[cfg.n_v:].copy()
    return out


def to_full_fused(cfg: Config, w):
    """Separate full-attn q/k/v -> fused attn_qkv (s106 other form)."""
    out = dict(w)
    for i in range(cfg.n_layer):
        if cfg.recurrent[i]:
            continue
        p = f"blk.{i}."
        out[p + "attn_qkv.weight"] = np.concatenate(
            [out.pop(p + "attn_q.weight"), out.pop(p + "attn_k.weight"),
             out.pop(p + "attn_v.weight")], axis=0)
    return out


def qa_prompts(cfg: Config):
    """30 deterministic synthetic QA prompts (token-id sequences)."""
    rng = np.random.default_rng(20261228)
    prompts = [
        ("qa-01-single", [42]),
        ("qa-02-pair", [1, 96]),
        ("qa-03-repeated", [7] * 12),
        ("qa-04-extremes", [0, 96, 0, 96, 48]),
        ("qa-05-long", [int(x) for x in rng.integers(0, cfg.vocab, 40)]),
    ]
    for j in range(6, 31):
        n = 2 + (j * 7) % 23
        prompts.append((f"qa-{j:02d}",
                        [int(x) for x in rng.integers(0, cfg.vocab, n)]))
    return prompts
