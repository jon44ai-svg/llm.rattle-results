#!/usr/bin/env python3
"""s499: KV f16/f32 tail hybrids, replayed on a real KV dump
(s203 format, perf-real-kv/transform.py --dump-kv; adapted from
s422 perf-kvq8tail/replay_tail.py).

Variant = (name, K_old, K_tail, V_old, V_tail, tail_T); scheme
f16 = RNE round-trip, f32 = exact. Tail = most recent T tokens
at each decode step. Metrics per (step, layer, q-head) vs f32:
cos_min/mean, KL(p_f32||p_var) max/mean, relL2, max |score err|.
Also mean f32 attention mass in last-128. Quality proxy only.
"""
import struct
import sys

import numpy as np

# name, k_first, k_rest, v_first, v_rest, T, kind
# kind=tail: first=old segment, rest=recent T; kind=head: first=head T, rest=remaining
VARIANTS = [
    ("f16-all", "f16", "f16", "f16", "f16", 0, "tail"),
    ("f16old-f32tail32", "f16", "f32", "f16", "f32", 32, "tail"),
    ("f16old-f32tail64", "f16", "f32", "f16", "f32", 64, "tail"),
    ("f16old-f32tail128", "f16", "f32", "f16", "f32", 128, "tail"),
    ("f16old-f32tail256", "f16", "f32", "f16", "f32", 256, "tail"),
    ("f16old-f32tail512", "f16", "f32", "f16", "f32", 512, "tail"),
    ("f32old-f16tail128", "f32", "f16", "f32", "f16", 128, "tail"),
    ("f32old-f16tail256", "f32", "f16", "f32", "f16", 256, "tail"),
    ("Kf16-only", "f16", "f16", "f32", "f32", 0, "tail"),
    ("Vf16-only", "f32", "f32", "f16", "f16", 0, "tail"),
    ("Kf32tail128-Vf16", "f16", "f32", "f16", "f16", 128, "tail"),
    ("Kf16-Vf32tail128", "f16", "f16", "f16", "f32", 128, "tail"),
    ("f32head32-f16rest", "f32", "f16", "f32", "f16", 32, "head"),
    ("f32head128-f16rest", "f32", "f16", "f32", "f16", 128, "head"),
    ("f32head256-f16rest", "f32", "f16", "f32", "f16", 256, "head"),
    ("Kf32head128-Vf16", "f32", "f16", "f16", "f16", 128, "head"),
]


def scheme(x, name):
    if name == "f16":
        return x.astype(np.float16).astype(np.float32)
    assert name == "f32"
    return x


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
    elems = layers * nkv * d  # per token, K or V alone
    f16_tok, f32_tok = 2 * elems * 2, 2 * elems * 4
    print(f"bytes: elems/token/KorV={elems} f16={f16_tok} B/tok "
          f"f32={f32_tok} B/tok")
    for ctx in (1024, 2048, 4096, 8192, 32768):
        row = []
        for tail in (32, 64, 128, 256, 512):
            if tail >= ctx:
                continue
            avg = ((ctx - tail) * f16_tok + tail * f32_tok) / ctx
            row.append(f"f16old-f32tail{tail}={avg:.0f}B/tok"
                       f"(+{100 * (avg / f16_tok - 1):.2f}% vs f16,"
                       f" {f32_tok / avg:.3f}x vs f32)")
        print(f"  ctx{ctx}: " + " ".join(row))
        for tail in (128, 256):
            avg = ((ctx - tail) * f32_tok + tail * f16_tok) / ctx
            print(f"  ctx{ctx}: f32old-f16tail{tail}={avg:.0f}B/tok"
                  f"(-{100 * (1 - avg / f32_tok):.2f}% vs f32)")
        # half-tail: K f32 tail128 + V f16 all
        avg = ((ctx - 128) * elems * 2 + 128 * elems * 4
               + ctx * elems * 2) / ctx
        print(f"  ctx{ctx}: Kf32tail128-Vf16={avg:.0f}B/tok"
              f"(+{100 * (avg / f16_tok - 1):.2f}% vs f16)")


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

    agg = {v[0]: dict(cosmin=2.0, cossum=0.0, n=0, num=0.0, den=0.0,
                      klmax=0.0, klsum=0.0, serr=0.0, worst=None)
           for v in VARIANTS}
    tail_mass = {t: [0.0, 0] for t in (32, 64, 128, 256, 512)}
    for li in range(layers):
        K = np.asarray(K_all[li, :, :filled], dtype=np.float32)
        V = np.asarray(V_all[li, :, :filled], dtype=np.float32)
        Q = np.asarray(Q_all[:, li], dtype=np.float32)
        Kf16, Vf16 = scheme(K, "f16"), scheme(V, "f16")
        store = {"K": {"f32": K, "f16": Kf16},
                 "V": {"f32": V, "f16": Vf16}}
        ref = [attn_step(Q[s], [(K[:, :prompt_len + s + 1],
                                 V[:, :prompt_len + s + 1])],
                         group, scale) for s in range(steps)]
        for s in range(steps):
            L = prompt_len + s + 1
            for t in tail_mass:
                tail_mass[t][0] += float(ref[s][1][:, max(0, L - t):]
                                         .sum(axis=1).sum())
                tail_mass[t][1] += nq
        for name, ko, kt, vo, vt, tail, kind in VARIANTS:
            for s in range(steps):
                L = prompt_len + s + 1
                if kind == "head":
                    qpos = min(tail, L)
                else:
                    qpos = max(0, L - tail) if tail else L
                segs = [(store["K"][ko][:, :qpos],
                         store["V"][vo][:, :qpos]),
                        (store["K"][kt][:, qpos:L],
                         store["V"][vt][:, qpos:L])]
                out, p, sc = attn_step(Q[s], segs, group, scale)
                rout, rp, rsc = ref[s]
                a = agg[name]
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
    print("mean f32 attention mass in tail: " + " ".join(
        f"T{t}={v[0] / v[1]:.4f}" for t, v in tail_mass.items()))
    print("-- vs f32 --")
    print(f"{'variant':<20} {'cos_min':>8} {'cos_mean':>9} "
          f"{'relL2':>9} {'scoreErr':>9} {'KL_max':>9} {'KL_mean':>9} "
          f"{'KLm/f16':>8} {'relL2/f16':>9} worst(step,layer,head)")
    base_kl = agg["f16-all"]["klsum"] / agg["f16-all"]["n"]
    base_rel = np.sqrt(agg["f16-all"]["num"] / agg["f16-all"]["den"])
    for name, *_ in VARIANTS:
        a = agg[name]
        klm = a["klsum"] / a["n"]
        rel = np.sqrt(a["num"] / a["den"])
        print(f"{name:<20} {a['cosmin']:8.5f} {a['cossum'] / a['n']:9.5f} "
              f"{rel:9.2e} {a['serr']:9.4f} "
              f"{a['klmax']:9.2e} {klm:9.2e} "
              f"{klm / base_kl:8.3f} {rel / base_rel:9.3f} {a['worst']}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--bytes":
        bytes_table()
    else:
        main()
