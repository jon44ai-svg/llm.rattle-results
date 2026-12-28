#!/usr/bin/env python3
"""Replay real KV dump (transform.py --dump-kv) through s150 variants.

Metrics vs f32 attention, per (decode step, layer, q-head):
cos of attention output, KL(p_f32 || p_var) as in perf-kvq8,
global relL2, max |score err|. Quantizers match perf-kvq8/kvq8.c:
per-(layer,kvhead,token) row scale amax/127, round-nearest clip
+-127; q8i also quantizes q (amax/127), q8m q at amax/63.
Integer-dot variants are replayed as exact dequant dots (the
integer dot equals dequant(q).dequant(K) exactly).
Gate (s150): cos_min >= 0.99 and KL_max <= 1e-2.
"""
import struct
import sys

import numpy as np

VARIANTS = ["f16", "q8f", "q8i", "q8m", "hybrid-kq8i-vf16", "q8g-headscale",
            "kchan-vtok", "kchan128-vtok", "kchan-vf16"]


def quant_rows(x, levels=127):
    """x [..., d] -> dequantized, per-row symmetric scale."""
    amax = np.abs(x).max(axis=-1, keepdims=True)
    scale = amax / levels
    safe = np.where(scale > 0, scale, 1.0)
    q = np.clip(np.rint(x / safe), -levels, levels)
    return (q * scale).astype(np.float32)


def quant_headscale(x):
    """x [nkv, ctx, d] -> one scale per kv head (not streamable)."""
    amax = np.abs(x).max(axis=(1, 2), keepdims=True)
    scale = amax / 127.0
    safe = np.where(scale > 0, scale, 1.0)
    q = np.clip(np.rint(x / safe), -127, 127)
    return (q * scale).astype(np.float32)


def quant_channel(x, block=None):
    """K [nkv,ctx,d]: scale per (kvhead,channel), optionally per
    block of `block` tokens (streamable with block buffering)."""
    nkv, ctx, d = x.shape
    if block is None:
        amax = np.abs(x).max(axis=1, keepdims=True)
        scale = amax / 127.0
        safe = np.where(scale > 0, scale, 1.0)
        return (np.clip(np.rint(x / safe), -127, 127) * scale).astype(np.float32)
    pad = (-ctx) % block
    xp = np.pad(x, ((0, 0), (0, pad), (0, 0)))
    xb = xp.reshape(nkv, -1, block, d)
    amax = np.abs(xb).max(axis=2, keepdims=True)
    scale = amax / 127.0
    safe = np.where(scale > 0, scale, 1.0)
    out = (np.clip(np.rint(xb / safe), -127, 127) * scale).reshape(nkv, -1, d)
    return out[:, :ctx].astype(np.float32)


def variant_kv(name, K, V, Q):
    """K,V [nkv,ctx,d] f32; Q [steps,nq,d] -> K,V,Q as variant sees."""
    if name == "f16":
        return (K.astype(np.float16).astype(np.float32),
                V.astype(np.float16).astype(np.float32), Q)
    if name == "q8f":
        return quant_rows(K), quant_rows(V), Q
    if name == "q8i":
        return quant_rows(K), quant_rows(V), quant_rows(Q, 127)
    if name == "q8m":
        return quant_rows(K), quant_rows(V), quant_rows(Q, 63)
    if name == "hybrid-kq8i-vf16":
        return quant_rows(K), V.astype(np.float16).astype(np.float32), \
            quant_rows(Q, 127)
    if name == "q8g-headscale":
        return quant_headscale(K), quant_headscale(V), Q
    if name == "kchan-vtok":
        return quant_channel(K), quant_rows(V), Q
    if name == "kchan128-vtok":
        return quant_channel(K, 128), quant_rows(V), Q
    if name == "kchan-vf16":
        return quant_channel(K), V.astype(np.float16).astype(np.float32), Q
    raise ValueError(name)


def attn(Q, K, V, prompt_len, group, scale):
    """Q [steps,nq,d], K,V [nkv,ctx,d]. Returns out [steps,nq,d],
    probs list per step [nq, pos+1], scores list likewise (f64)."""
    steps, nq, d = Q.shape
    outs, probs, scores = [], [], []
    for s in range(steps):
        length = prompt_len + s + 1  # causal incl. own position
        sc = np.empty((nq, length), dtype=np.float64)
        for j in range(nq):
            sc[j] = K[j // group, :length].astype(np.float64) @ \
                Q[s, j].astype(np.float64) * scale
        m = sc.max(axis=1, keepdims=True)
        e = np.exp(sc - m)
        p = e / e.sum(axis=1, keepdims=True)
        out = np.empty((nq, d), dtype=np.float64)
        for j in range(nq):
            out[j] = p[j] @ V[j // group, :length].astype(np.float64)
        outs.append(out)
        probs.append(p)
        scores.append(sc)
    return outs, probs, scores


def main():
    path = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else path
    with open(path, "rb") as f:
        head = f.read(40)
    assert head[:8] == b"KVQ8DMP1", head[:8]
    layers, nkv, nq, d, cap, prompt_len, filled, qfloats = \
        struct.unpack("<8I", head[8:40])
    steps = qfloats // (layers * nq * d)
    assert steps * layers * nq * d == qfloats and steps > 0
    group = nq // nkv
    scale = 1.0 / np.sqrt(d)
    kv_floats = layers * nkv * cap * d
    data = np.memmap(path, dtype="<f4", mode="r", offset=40)
    assert data.size == 2 * kv_floats + qfloats, (data.size, kv_floats)
    K_all = data[:kv_floats].reshape(layers, nkv, cap, d)
    V_all = data[kv_floats:2 * kv_floats].reshape(layers, nkv, cap, d)
    Q_all = data[2 * kv_floats:].reshape(steps, layers, nq, d)
    print(f"{label}: layers={layers} nkv={nkv} nq={nq} d={d} cap={cap} "
          f"prompt_len={prompt_len} filled={filled} qsteps={steps} "
          f"ctx_at_last_q={prompt_len + steps}")

    # Row stats (real distribution vs s150 synthetic assumptions).
    for nm, A in (("K", K_all), ("V", V_all)):
        amax = np.abs(A[:, :, :filled]).max(axis=3)          # [L,nkv,ctx]
        rms = np.sqrt((A[:, :, :filled].astype(np.float64) ** 2)
                      .mean(axis=3))
        ratio = amax / np.maximum(rms, 1e-30)
        print(f"{nm} rows: amax p50={np.median(amax):.3f} "
              f"p99={np.percentile(amax, 99):.3f} max={amax.max():.3f} | "
              f"rms p50={np.median(rms):.3f} | amax/rms "
              f"p50={np.median(ratio):.2f} p99={np.percentile(ratio, 99):.2f} "
              f"max={ratio.max():.2f}")

    agg = {v: dict(cosmin=2.0, cossum=0.0, n=0, num=0.0, den=0.0,
                   klmax=0.0, serr=0.0, worst_cos=None, worst_kl=None,
                   layer_cosmin=[2.0] * layers, layer_klmax=[0.0] * layers)
           for v in VARIANTS}
    for li in range(layers):
        K = np.asarray(K_all[li, :, :filled], dtype=np.float32)
        V = np.asarray(V_all[li, :, :filled], dtype=np.float32)
        Q = np.asarray(Q_all[:, li], dtype=np.float32)
        ref_out, ref_p, ref_sc = attn(Q, K, V, prompt_len, group, scale)
        for v in VARIANTS:
            Kv, Vv, Qv = variant_kv(v, K, V, Q)
            out, p, sc = attn(Qv, Kv, Vv, prompt_len, group, scale)
            a = agg[v]
            for s in range(steps):
                for j in range(nq):
                    r, o = ref_out[s][j], out[s][j]
                    cos = float(r @ o / (np.linalg.norm(r) *
                                         np.linalg.norm(o) + 1e-300))
                    pr, pv = ref_p[s][j], p[s][j]
                    mask = pr > 1e-12
                    kl = float(np.sum(pr[mask] *
                                      np.log(pr[mask] /
                                             np.maximum(pv[mask], 1e-300))))
                    a["cossum"] += cos
                    a["n"] += 1
                    a["num"] += float(np.sum((o - r) ** 2))
                    a["den"] += float(np.sum(r ** 2))
                    a["serr"] = max(a["serr"],
                                    float(np.abs(sc[s][j] - ref_sc[s][j]).max()))
                    if cos < a["cosmin"]:
                        a["cosmin"] = cos
                        a["worst_cos"] = (s, li, j)
                    if kl > a["klmax"]:
                        a["klmax"] = kl
                        a["worst_kl"] = (s, li, j)
                    a["layer_cosmin"][li] = min(a["layer_cosmin"][li], cos)
                    a["layer_klmax"][li] = max(a["layer_klmax"][li], kl)
    print(f"{'variant':<18} {'cos_min':>8} {'cos_mean':>9} {'relL2':>9} "
          f"{'scoreErr':>9} {'KL_max':>9}  gate(cos>=.99,KL<=1e-2)")
    for v in VARIANTS:
        a = agg[v]
        gate = "PASS" if a["cosmin"] >= 0.99 and a["klmax"] <= 1e-2 else "FAIL"
        print(f"{v:<18} {a['cosmin']:8.5f} {a['cossum'] / a['n']:9.5f} "
              f"{np.sqrt(a['num'] / a['den']):9.2e} {a['serr']:9.4f} "
              f"{a['klmax']:9.2e}  {gate} "
              f"worst_cos(step,layer,head)={a['worst_cos']} "
              f"worst_kl={a['worst_kl']}")
    for v in ("q8f", "kchan-vtok"):
        a = agg[v]
        print(f"{v} per-layer cosmin: " +
              " ".join(f"{c:.3f}" for c in a["layer_cosmin"]))
        print(f"{v} per-layer KLmax:  " +
              " ".join(f"{c:.3f}" for c in a["layer_klmax"]))


if __name__ == "__main__":
    main()
