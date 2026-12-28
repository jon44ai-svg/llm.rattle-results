"""s542 Qwen3.5 hybrid full-stack engine candidate. Pure stdlib.

Synthetic only: no weights, no download. Composes hybrid-s436
linear-layer step with full-attention layers (GQA KV cache,
partial IMROPE, sigmoid output gate), post_attention_norm +
SwiGLU MLP, residuals, embedding/final-norm/output, greedy
decode. Tensor adapter takes GGUF names from the loader-qwen35
(s106) contract; matrices are Python [out][in] (GGUF dims are
(in, out)), ssm_conv1d is [conv_dim][K] (GGUF (K, conv_dim)),
token_embd/output are [vocab][h] (GGUF (h, vocab)).

Open-check split orders (README): attn_qkv_gate = [qkv; gate],
ssm_beta_alpha = [beta; alpha], attn_qkv = [q+gate; k; v].
"""
import copy
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "hybrid-s436"))
from hybrid_ref import (HybridConfig, LinearLayerState, apply_output_gate,
                        imrope, linear_layer_step, matvec, rms_norm, silu,
                        split_q_gate)


class HybridEngineError(ValueError):
    pass


class EngineConfig:
    """Metadata-driven dims (CLAUDE rule 10); defaults = check.py geometry."""

    def __init__(self, h=32, n_layer=8, ffn=64, nq=4, nkv=2, head_dim=16,
                 rotary_dim=8, rope_sections=(2, 1, 1, 0),
                 rope_theta=10000000.0, eps=1e-6, vocab=97,
                 full_attention_interval=4, recurrent_layers=None,
                 nk=2, nv=4, dk=8, dv=8, conv_k=4):
        if h < 1 or ffn < 1 or vocab < 1 or n_layer < 1:
            raise HybridEngineError("h/ffn/vocab/n_layer must be >= 1")
        if nkv < 1 or nq % nkv:
            raise HybridEngineError(f"head_count {nq} not multiple of kv {nkv}")
        if head_dim < 2 or head_dim % 2:
            raise HybridEngineError("head_dim must be even >= 2")
        if len(rope_sections) != 4:
            raise HybridEngineError("rope.dimension_sections must have 4 elems")
        if rope_sections[3] != 0:
            raise HybridEngineError(
                "rope.dimension_sections[3] nonzero unsupported "
                "(3-axis IMROPE only)")
        if not (0.0 < eps < 1.0):
            raise HybridEngineError("rms eps not in (0,1)")
        self.h, self.n_layer, self.ffn = h, n_layer, ffn
        self.nq, self.nkv, self.head_dim = nq, nkv, head_dim
        self.rotary_dim, self.rope_sections = rotary_dim, tuple(rope_sections)
        self.rope_theta, self.eps, self.vocab = rope_theta, eps, vocab
        try:
            self.hybrid = HybridConfig(
                n_layer, full_attention_interval, recurrent_layers,
                nk=nk, nv=nv, dk=dk, dv=dv, conv_k=conv_k,
                head_dim=head_dim, rotary_dim=rotary_dim,
                rope_sections=tuple(rope_sections[:3]),
                rope_theta=rope_theta)
        except ValueError as e:
            raise HybridEngineError(str(e)) from e

    @property
    def key_dim(self):
        return self.hybrid.nk * self.hybrid.dk

    @property
    def value_dim(self):
        return self.hybrid.nv * self.hybrid.dv

    @property
    def conv_dim(self):
        return self.hybrid.conv_dim

    def layer_kinds(self):
        return tuple("L" if self.hybrid.is_recurrent(i) else "F"
                     for i in range(self.n_layer))

    def state_floats(self, pos):
        kinds = self.layer_kinds()
        return (kinds.count("L") * self.hybrid.linear_state_floats()
                + kinds.count("F") * 2 * self.nkv * self.head_dim * pos)


def _shape(t):
    if isinstance(t, list) and t and isinstance(t[0], list):
        return (len(t), len(t[0]))
    if isinstance(t, list):
        return (len(t),)
    return ()


def _check_rect(name, t):
    if isinstance(t, list) and t and isinstance(t[0], list):
        w = len(t[0])
        if any(not isinstance(r, list) or len(r) != w for r in t):
            raise HybridEngineError(f"tensor {name} ragged")


class HybridEngine:
    """One sequence. State: per linear layer LinearLayerState, per
    full layer KV lists [nkv][pos][head_dim], plus position."""

    def __init__(self, cfg, tensors):
        self.cfg = cfg
        self.layers = self._adapt(tensors)  # per-layer weight dicts
        self.embd = tensors["token_embd.weight"]
        self.output_norm = tensors["output_norm.weight"]
        self.output = tensors.get("output.weight", self.embd)
        self.reset()

    # -- tensor adapter (strict, s106 contract at float level) -----------
    def _adapt(self, tensors):
        cfg = self.cfg
        h, ffn, d = cfg.h, cfg.ffn, cfg.head_dim
        expected = {"token_embd.weight": (cfg.vocab, h),
                    "output_norm.weight": (h,)}
        if "output.weight" in tensors:
            expected["output.weight"] = (cfg.vocab, h)
        layers = []
        for i, kind in enumerate(cfg.layer_kinds()):
            p = f"blk.{i}."
            w = {"kind": kind}
            exp = {p + "attn_norm.weight": (h,),
                   p + "post_attention_norm.weight": (h,),
                   p + "ffn_gate.weight": (ffn, h),
                   p + "ffn_up.weight": (ffn, h),
                   p + "ffn_down.weight": (h, ffn)}
            if kind == "L":
                self._adapt_linear(p, tensors, exp, w)
            else:
                self._adapt_full(p, tensors, exp, w)
            expected.update(exp)
            layers.append(w)
        for name, shape in expected.items():
            if name not in tensors:
                raise HybridEngineError(f"missing tensor {name}")
            _check_rect(name, tensors[name])
            if _shape(tensors[name]) != shape:
                raise HybridEngineError(
                    f"tensor {name} shape {_shape(tensors[name])} "
                    f"expected {shape}")
        for name in tensors:
            if name not in expected:
                raise HybridEngineError(f"unexpected tensor {name}")
        # Resolve short keys now that shapes are validated.
        for i, w in enumerate(layers):
            p = f"blk.{i}."
            for short in ("attn_norm", "post_attention_norm", "ffn_gate",
                          "ffn_up", "ffn_down"):
                w[short] = tensors[p + short + ".weight"]
        return layers

    def _adapt_linear(self, p, tensors, exp, w):
        cfg, h = self.cfg, self.cfg.h
        nv = cfg.hybrid.nv
        fused, separate = p + "attn_qkv_gate.weight", p + "attn_qkv.weight"
        if fused in tensors and separate in tensors:
            raise HybridEngineError(f"{p}attn_qkv_gate and attn_qkv both "
                                    "present (ambiguous)")
        if fused in tensors:
            if p + "attn_gate.weight" in tensors:
                raise HybridEngineError(
                    f"{p}attn_gate present beside fused attn_qkv_gate")
            exp[fused] = (cfg.conv_dim + cfg.value_dim, h)
            rows = tensors[fused]
            w["attn_qkv"] = rows[:cfg.conv_dim]
            w["attn_gate"] = rows[cfg.conv_dim:]
        else:
            exp[separate] = (cfg.conv_dim, h)
            exp[p + "attn_gate.weight"] = (cfg.value_dim, h)
            w["attn_qkv"] = tensors.get(separate)
            w["attn_gate"] = tensors.get(p + "attn_gate.weight")
        cat, beta = p + "ssm_beta_alpha.weight", p + "ssm_beta.weight"
        if cat in tensors and beta in tensors:
            raise HybridEngineError(f"{p}ssm_beta_alpha and ssm_beta both "
                                    "present (ambiguous)")
        if cat in tensors:
            if p + "ssm_alpha.weight" in tensors:
                raise HybridEngineError(
                    f"{p}ssm_alpha present beside fused ssm_beta_alpha")
            exp[cat] = (2 * nv, h)
            rows = tensors[cat]
            w["ssm_beta"], w["ssm_alpha"] = rows[:nv], rows[nv:]
        else:
            exp[beta] = (nv, h)
            exp[p + "ssm_alpha.weight"] = (nv, h)
            w["ssm_beta"] = tensors.get(beta)
            w["ssm_alpha"] = tensors.get(p + "ssm_alpha.weight")
        exp[p + "ssm_conv1d.weight"] = (cfg.conv_dim, cfg.hybrid.conv_k)
        exp[p + "ssm_dt.bias"] = (nv,)
        exp[p + "ssm_a"] = (nv,)
        exp[p + "ssm_norm.weight"] = (cfg.hybrid.dv,)
        exp[p + "ssm_out.weight"] = (h, cfg.value_dim)
        for short, suffix in (("ssm_conv1d", "ssm_conv1d.weight"),
                              ("ssm_dt_bias", "ssm_dt.bias"),
                              ("ssm_a", "ssm_a"),
                              ("ssm_norm", "ssm_norm.weight"),
                              ("ssm_out", "ssm_out.weight")):
            w[short] = tensors.get(p + suffix)

    def _adapt_full(self, p, tensors, exp, w):
        cfg, h, d = self.cfg, self.cfg.h, self.cfg.head_dim
        q_rows, kv_rows = 2 * cfg.nq * d, cfg.nkv * d
        fused, separate = p + "attn_qkv.weight", p + "attn_q.weight"
        if fused in tensors and separate in tensors:
            raise HybridEngineError(f"{p}attn_qkv and attn_q both present "
                                    "(ambiguous)")
        if fused in tensors:
            exp[fused] = (q_rows + 2 * kv_rows, h)
            rows = tensors[fused]
            w["attn_q"] = rows[:q_rows]
            w["attn_k"] = rows[q_rows:q_rows + kv_rows]
            w["attn_v"] = rows[q_rows + kv_rows:]
        else:
            exp[separate] = (q_rows, h)
            exp[p + "attn_k.weight"] = (kv_rows, h)
            exp[p + "attn_v.weight"] = (kv_rows, h)
            w["attn_q"] = tensors.get(separate)
            w["attn_k"] = tensors.get(p + "attn_k.weight")
            w["attn_v"] = tensors.get(p + "attn_v.weight")
        exp[p + "attn_output.weight"] = (h, cfg.nq * d)
        exp[p + "attn_q_norm.weight"] = (d,)
        exp[p + "attn_k_norm.weight"] = (d,)
        for short in ("attn_output", "attn_q_norm", "attn_k_norm"):
            w[short] = tensors.get(p + short + ".weight")

    # -- state ------------------------------------------------------------
    def reset(self):
        self.pos = 0
        self.state = [
            LinearLayerState(self.cfg.hybrid) if w["kind"] == "L"
            else {"k": [[] for _ in range(self.cfg.nkv)],
                  "v": [[] for _ in range(self.cfg.nkv)]}
            for w in self.layers]

    def snapshot(self):
        return {"pos": self.pos, "state": copy.deepcopy(self.state)}

    def restore(self, snap):
        if len(snap["state"]) != self.cfg.n_layer:
            raise HybridEngineError("snapshot layer count mismatch")
        self.pos = snap["pos"]
        self.state = copy.deepcopy(snap["state"])

    def allocated_state_floats(self):
        n = 0
        for w, st in zip(self.layers, self.state):
            if w["kind"] == "L":
                n += st.element_count()
            else:
                n += sum(len(head) * self.cfg.head_dim
                         for head in st["k"] + st["v"])
        return n

    # -- forward ----------------------------------------------------------
    def step(self, token_id):
        """One token -> logits. Advances carried state by one."""
        cfg = self.cfg
        if not (0 <= token_id < cfg.vocab):
            raise HybridEngineError(f"token id {token_id} out of vocab")
        x = list(self.embd[token_id])
        for w, st in zip(self.layers, self.state):
            if w["kind"] == "L":
                attn = linear_layer_step(cfg.hybrid, w, st, x)
            else:
                attn = self._full_attn_step(w, st, x)
            x = [a + b for a, b in zip(x, attn)]
            y = rms_norm(x, w["post_attention_norm"], cfg.eps)
            gate = matvec(w["ffn_gate"], y)
            up = matvec(w["ffn_up"], y)
            mlp = matvec(w["ffn_down"],
                         [silu(g) * u for g, u in zip(gate, up)])
            x = [a + b for a, b in zip(x, mlp)]
        self.pos += 1
        return matvec(self.output, rms_norm(x, self.output_norm, cfg.eps))

    def _full_attn_step(self, w, st, x_in):
        cfg, d = self.cfg, self.cfg.head_dim
        x = rms_norm(x_in, w["attn_norm"], cfg.eps)
        q_heads, gate_heads = split_q_gate(matvec(w["attn_q"], x),
                                           cfg.nq, d)
        k_flat, v_flat = matvec(w["attn_k"], x), matvec(w["attn_v"], x)
        pos3 = (self.pos, self.pos, self.pos)  # text-only IMROPE
        q_heads = [imrope(rms_norm(q, w["attn_q_norm"], cfg.eps), pos3,
                          cfg.hybrid) for q in q_heads]
        for j in range(cfg.nkv):
            k = rms_norm(k_flat[j * d:(j + 1) * d], w["attn_k_norm"],
                         cfg.eps)
            st["k"][j].append(imrope(k, pos3, cfg.hybrid))
            st["v"][j].append(v_flat[j * d:(j + 1) * d])
        group = cfg.nq // cfg.nkv
        scale = d ** -0.5
        out_heads = []
        for head in range(cfg.nq):
            kv = head // group
            scores = [sum(a * b for a, b in zip(q_heads[head], k)) * scale
                      for k in st["k"][kv]]
            m = max(scores)
            exps = [math.exp(s - m) for s in scores]
            denom = sum(exps)
            out_heads.append([
                sum(exps[t] * st["v"][kv][t][j] for t in range(len(exps)))
                / denom for j in range(d)])
        flat = [v for head in apply_output_gate(out_heads, gate_heads)
                for v in head]
        return matvec(w["attn_output"], flat)

    def prefill(self, ids):
        """Sequence API: logits per position, same step function."""
        return [self.step(i) for i in ids]

    def generate(self, prompt, n):
        """Greedy: returns (generated_ids, all_logits incl. prompt)."""
        logits = self.prefill(prompt)
        gen = []
        for _ in range(n):
            nxt = max(range(len(logits[-1])),
                      key=lambda i: (logits[-1][i], -i))
            gen.append(nxt)
            logits.append(self.step(nxt))
        return gen, logits
