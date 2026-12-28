#!/usr/bin/env python3
"""s422: per-dimension q8 KV + f16 recent tail, replayed on a real
KV dump (s203 format, perf-real-kv/transform.py --dump-kv).

Variants: K q8 scale per (kvhead, channel, 128-token block),
V q8 scale per (kvhead, token) row [or per channel block, control];
tokens newer than the tail T stay f16. A 128-block is quantized
only once fully aged out of the tail (effective tail T..T+127);
block scales come from that block's tokens only. Per-row control
quantizes per token, so its tail boundary is exact.
Metrics per (step, layer, q-head) vs f32 AND vs f16 attention:
cos_min/mean, KL(p_ref||p_var) max/mean, relL2, max |score err|.
Gate (s150): cos_min >= 0.99 and KL_max <= 1e-2.
Quality proxy only -- not ppl/QA (see README H6).
"""
import struct
import sys

import numpy as np

BLOCK = 128
# name, k_scheme, v_scheme, tail   scheme: chan128|row|f16
# Exact token-granular tail requires tail >= scale-block size (the
# block must be complete before its first token ages out); a smaller
# tail with block128 scales rounds up to an effective 128 tail.
VARIANTS = [
    ("f16", "f16", "f16", 10**9),
    ("perdim-tail0", "chan128", "row", 0),
    ("perdim32-tail64", "chan32", "row", 64),
    ("perdim-tail128", "chan128", "row", 128),
    ("perdim-tail256", "chan128", "row", 256),
    ("perdim-tail512", "chan128", "row", 512),
    ("perdimV-tail128", "chan128", "chan128", 128),
    ("perrow-tail128", "row", "row", 128),
]


def quant_rows(x):
    amax = np.abs(x).max(axis=-1, keepdims=True)
    scale = amax / 127.0
    safe = np.where(scale > 0, scale, 1.0)
    return (np.clip(np.rint(x / safe), -127, 127) * scale).astype(np.float32)


def quant_channel_block(x, block=BLOCK):
    """x [nkv,ctx,d]: scale per (kvhead,channel,block of tokens)."""
    nkv, ctx, d = x.shape
    pad = (-ctx) % block
    xp = np.pad(x, ((0, 0), (0, pad), (0, 0)))
    xb = xp.reshape(nkv, -1, block, d)
    amax = np.abs(xb).max(axis=2, keepdims=True)
    scale = amax / 127.0
    safe = np.where(scale > 0, scale, 1.0)
    out = (np.clip(np.rint(xb / safe), -127, 127) * scale).reshape(nkv, -1, d)
    return out[:, :ctx].astype(np.float32)


def scheme(x, name):
    if name == "f16":
        return x.astype(np.float16).astype(np.float32)
    if name == "row":
        return quant_rows(x)
    if name == "chan128":
        return quant_channel_block(x, 128)
    if name == "chan32":
        return quant_channel_block(x, 32)
    raise ValueError(name)


def attn_step(q, segments, group, scale):
    """q [nq,d] f32; segments [(K,V)] each [nkv,t,d] f32 covering
    positions in order. Returns out [nq,d], p [nq,L], sc [nq,L] f64."""
    nq, d = q.shape
    nkv = segments[0][0].shape[0]
    qg = q.reshape(nkv, group, d).astype(np.float64)
    scs = [np.einsum("hgd,htd->hgt", qg, K.astype(np.float64)) * scale
           for K, _ in segments if K.shape[1] > 0]
    sc = np.concatenate(scs, axis=2).reshape(nq, -1)
    m = sc.max(axis=1, keepdims=True)
    e = np.exp(sc - m)
    p = e / e.sum(axis=1, keepdims=True)
    pg = p.reshape(nkv, group, -1)
    out = np.zeros((nkv, group, d), dtype=np.float64)
    off = 0
    for K, V in segments:
        t = K.shape[1]
        if t == 0:
            continue
        out += np.einsum("hgt,htd->hgd", pg[:, :, off:off + t],
                         V.astype(np.float64))
        off += t
    return out.reshape(nq, d), p, sc


def bytes_table(layers=28, nkv=8, d=128):
    """Exact stored bytes. q8 data 1B/elem; scales f16 (2B):
    K per (layer,kvhead,channel,block128), V per (layer,kvhead,token)
    [perdim] or per (layer,kvhead,channel,block128) [perdimV];
    tail tokens f16 K+V. Exact tail (requires T >= K block size;
    smaller T rounds up to one block). K scale blocks counted
    ceil(q/block)."""
    elems = layers * nkv * d            # per token, K or V alone
    f16_tok = 2 * elems * 2
    print(f"bytes: elems/token/KorV={elems} f16={f16_tok} B/tok "
          f"f32={2 * elems * 4} B/tok")
    for vname, kblock, vscale in (("perdim Kchan128 Vrow", 128,
                                   layers * nkv * 2),
                                  ("perdimV Kchan128 Vchan128", 128,
                                   elems * 2 // BLOCK),
                                  ("perdim32 Kchan32 Vrow", 32,
                                   layers * nkv * 2)):
        kscale = elems * 2 // kblock
        q8_tok = 2 * elems + kscale + vscale
        print(f"  {vname}: q8 region {q8_tok} B/tok "
              f"(data {2 * elems} + K scales {kscale} + V scales {vscale})")
        for ctx in (1024, 2048, 4096, 8192, 32768):
            row = []
            for tail in (0, 64, 128, 256, 512):
                if tail and tail < kblock:
                    row.append(f"T{tail}=n/a(tail<block{kblock})")
                    continue
                q = ctx - tail
                # K scales for ceil(q/kblock) blocks (partial last
                # block's scales exist once block starts filling)
                total = q * (2 * elems + vscale) + \
                    (-(-q // kblock)) * elems * 2 + tail * f16_tok
                row.append(f"T{tail}={total / ctx:.1f}B/tok"
                           f"({f16_tok * ctx / total:.3f}x vs f16)")
            print(f"    ctx{ctx}: " + " ".join(row))


def main():
    path, label = sys.argv[1], sys.argv[2]
    with open(path, "rb") as f:
        head = f.read(40)
    assert head[:8] == b"KVQ8DMP1", head[:8]
    layers, nkv, nq, d, cap, prompt_len, filled, qfloats = \
        struct.unpack("<8I", head[8:40])
    steps = qfloats // (layers * nq * d)
    group, scale = nq // nkv, 1.0 / np.sqrt(d)
    kv_floats = layers * nkv * cap * d
    data = np.memmap(path, dtype="<f4", mode="r", offset=40)
    assert data.size == 2 * kv_floats + qfloats
    K_all = data[:kv_floats].reshape(layers, nkv, cap, d)
    V_all = data[kv_floats:2 * kv_floats].reshape(layers, nkv, cap, d)
    Q_all = data[2 * kv_floats:].reshape(steps, layers, nq, d)
    print(f"{label}: layers={layers} nkv={nkv} nq={nq} d={d} cap={cap} "
          f"prompt_len={prompt_len} filled={filled} qsteps={steps} "
          f"ctx_at_last_q={prompt_len + steps}")

    refs = ("f32", "f16")
    agg = {(v[0], r): dict(cosmin=2.0, cossum=0.0, n=0, num=0.0, den=0.0,
                           klmax=0.0, klsum=0.0, serr=0.0, worst=None)
           for v in VARIANTS for r in refs}
    for li in range(layers):
        K = np.asarray(K_all[li, :, :filled], dtype=np.float32)
        V = np.asarray(V_all[li, :, :filled], dtype=np.float32)
        Q = np.asarray(Q_all[:, li], dtype=np.float32)
        Kf16, Vf16 = scheme(K, "f16"), scheme(V, "f16")
        # reference attention per step
        ref = {}
        for rname, (Kr, Vr) in (("f32", (K, V)), ("f16", (Kf16, Vf16))):
            ref[rname] = [attn_step(Q[s], [(Kr[:, :prompt_len + s + 1],
                                            Vr[:, :prompt_len + s + 1])],
                                    group, scale) for s in range(steps)]
        for name, ks, vs, tail in VARIANTS:
            Kq, Vq = scheme(K, ks), scheme(V, vs)
            for s in range(steps):
                L = prompt_len + s + 1
                if tail >= L:
                    qpos = 0
                elif tail == 0:
                    qpos = L
                else:
                    qpos = max(0, L - tail)  # exact; tail>=block
                segs = [(Kq[:, :qpos], Vq[:, :qpos]),
                        (Kf16[:, qpos:L], Vf16[:, qpos:L])]
                out, p, sc = attn_step(Q[s], segs, group, scale)
                for rname in refs:
                    rout, rp, rsc = ref[rname][s]
                    a = agg[(name, rname)]
                    cos = np.sum(rout * out, axis=1) / (
                        np.linalg.norm(rout, axis=1) *
                        np.linalg.norm(out, axis=1) + 1e-300)
                    mask = rp > 1e-12
                    kl = np.where(mask, rp * np.log(
                        rp / np.maximum(p, 1e-300)), 0.0).sum(axis=1)
                    a["cossum"] += float(cos.sum())
                    a["n"] += nq
                    a["num"] += float(np.sum((out - rout) ** 2))
                    a["den"] += float(np.sum(rout ** 2))
                    a["klsum"] += float(kl.sum())
                    a["serr"] = max(a["serr"],
                                    float(np.abs(sc - rsc).max()))
                    j = int(np.argmin(cos))
                    if cos[j] < a["cosmin"]:
                        a["cosmin"] = float(cos[j])
                        a["worst"] = (s, li, j)
                    a["klmax"] = max(a["klmax"], float(kl.max()))
    for rname in refs:
        print(f"-- vs {rname} --")
        print(f"{'variant':<18} {'cos_min':>8} {'cos_mean':>9} "
              f"{'relL2':>9} {'scoreErr':>9} {'KL_max':>9} {'KL_mean':>9} "
              f"gate worst(step,layer,head)")
        for name, *_ in VARIANTS:
            a = agg[(name, rname)]
            gate = "PASS" if a["cosmin"] >= 0.99 and a["klmax"] <= 1e-2 \
                else "FAIL"
            print(f"{name:<18} {a['cosmin']:8.5f} {a['cossum'] / a['n']:9.5f} "
                  f"{np.sqrt(a['num'] / a['den']):9.2e} {a['serr']:9.4f} "
                  f"{a['klmax']:9.2e} {a['klsum'] / a['n']:9.2e} "
                  f"{gate} {a['worst']}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--bytes":
        bytes_table()
    else:
        main()
