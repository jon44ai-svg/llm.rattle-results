#!/usr/bin/env python3
"""s500: shipped engine-v19-kvauto + opt-in --kv q8tail.

s422 design in-engine: K q8 per-(layer,kvhead,channel,32-token
block) f16 scales, V q8 per-(layer,kvhead,token) row f16
scales, f16 tail ring 96 tokens; a K block quantizes at write
pos=block+96 (64-token tail past block end) from ring contents
only. q8tail disables chunked prefill (streaming semantics for
score/decode alike). Default f32, f16/auto unchanged.
Anchor-asserted; disjoint dir, candidate only, no promotion.
"""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")

Q8_CODE = r'''
// ---------- s500 KV q8 per-dim + f16 tail (candidate) ----------
// K: i8 [L][NKV][cap][D], scale f16 per (layer,kvhead,channel,
// 32-token block). V: i8 same shape, scale f16 per
// (layer,kvhead,token) row. Tail: f16 ring [L][NKV][96][D]
// for K and V. Block b quantizes at write pos=b+96 (block32 +
// tail64), from ring only: no future-token leakage, and ring96
// cannot be overwritten before age-out (next overwrite of block
// b's first slot is pos=b+128). s422: V per-dimension fails the
// quality gate; V stays per-row. Per-dim K scales forfeit the
// integer dot (s203 caveat): dequant is i8->f32 cast + scale mul.

fn kvq8_upto(pos: usize) -> usize {
    // First s NOT yet quantized at query pos: blocks with
    // b + 96 <= pos are q8, the rest read the f16 tail ring.
    if pos >= 96 {
        ((pos - 96) / 32 + 1) * 32
    } else {
        0
    }
}

fn kvq8_quant(x: f32, sf: f32) -> i8 {
    if sf <= 0.0 {
        return 0;
    }
    let v = x / sf;
    let mut q = if v >= 0.0 {
        (v + 0.5) as i32
    } else {
        (v - 0.5) as i32
    };
    if q > 127 {
        q = 127;
    }
    if q < -127 {
        q = -127;
    }
    q as i8
}

/// Age-out trigger, called on every q8tail KV write for layer
/// li at pos (before the current token's ring write; the block
/// being quantized is entirely older ring contents).
fn kvq8_age_out(li: usize, nkv: usize, cap: usize, d: usize,
                pos: usize, kq8: &mut [i8], vq8: &mut [i8],
                kscale: &mut [u16], vscale: &mut [u16],
                ktail: &[u16], vtail: &[u16]) {
    if pos < 96 || (pos - 96) % 32 != 0 {
        return;
    }
    let b = pos - 96;
    let qcap = if cap > 64 { cap - 64 } else { 1 };
    let nblocks = (qcap + 31) / 32;
    let mut j = 0;
    while j < nkv {
        let qbase = (li * nkv + j) * qcap * d;
        let tbase = (li * nkv + j) * 96 * d;
        let ksbase = (li * nkv + j) * nblocks * d;
        let vsbase = (li * nkv + j) * qcap;
        // K per-dimension: one scale per channel over the block.
        let mut i = 0;
        while i < d {
            let mut amax = 0.0f32;
            let mut t = b;
            while t < b + 32 {
                let x = f16_to_f32(ktail[tbase + (t % 96) * d + i]);
                let ax = if x < 0.0 { -x } else { x };
                if ax > amax {
                    amax = ax;
                }
                t += 1;
            }
            guard_finite(amax, "kvq8 K amax");
            let sh = f32_to_f16(amax / 127.0);
            kscale[ksbase + (b / 32) * d + i] = sh;
            let sf = f16_to_f32(sh);
            t = b;
            while t < b + 32 {
                let x = f16_to_f32(ktail[tbase + (t % 96) * d + i]);
                kq8[qbase + t * d + i] = kvq8_quant(x, sf);
                t += 1;
            }
            i += 1;
        }
        // V per-row: one scale per token over d.
        let mut t = b;
        while t < b + 32 {
            let mut amax = 0.0f32;
            let mut i = 0;
            while i < d {
                let x = f16_to_f32(vtail[tbase + (t % 96) * d + i]);
                let ax = if x < 0.0 { -x } else { x };
                if ax > amax {
                    amax = ax;
                }
                i += 1;
            }
            guard_finite(amax, "kvq8 V amax");
            let sh = f32_to_f16(amax / 127.0);
            vscale[vsbase + t] = sh;
            let sf = f16_to_f32(sh);
            i = 0;
            while i < d {
                let x = f16_to_f32(vtail[tbase + (t % 96) * d + i]);
                vq8[qbase + t * d + i] = kvq8_quant(x, sf);
                i += 1;
            }
            t += 1;
        }
        j += 1;
    }
}

fn kvq8_k_elem(kq8: &[i8], kscale: &[u16], ktail: &[u16],
               qbase: usize, tbase: usize, ksbase: usize,
               d: usize, s: usize, i: usize,
               q8_upto: usize) -> f32 {
    if s < q8_upto {
        (kq8[qbase + s * d + i] as f32)
            * f16_to_f32(kscale[ksbase + (s / 32) * d + i])
    } else {
        f16_to_f32(ktail[tbase + (s % 96) * d + i])
    }
}

fn kvq8_v_elem(vq8: &[i8], vscale: &[u16], vtail: &[u16],
               qbase: usize, tbase: usize, vsbase: usize,
               d: usize, s: usize, i: usize,
               q8_upto: usize) -> f32 {
    if s < q8_upto {
        (vq8[qbase + s * d + i] as f32)
            * f16_to_f32(vscale[vsbase + s])
    } else {
        f16_to_f32(vtail[tbase + (s % 96) * d + i])
    }
}

/// Scalar q8tail attention, generic d/group, exact-order dot
/// (same order as --attn exact given dequantized values).
fn attn_q8tail_scalar(q: &[f32], attn: &mut [f32], li: usize,
                      nq: usize, nkv: usize, group: usize,
                      d: usize, cap: usize, pos: usize,
                      scale: f32, scores: &mut [f32],
                      probs: &mut [f32], kq8: &[i8],
                      vq8: &[i8], kscale: &[u16],
                      vscale: &[u16], ktail: &[u16],
                      vtail: &[u16]) {
    let qcap = if cap > 64 { cap - 64 } else { 1 };
    let nblocks = (qcap + 31) / 32;
    let q8_upto = kvq8_upto(pos);
    let mut j = 0;
    while j < nq {
        let kv = j / group;
        let qbase = (li * nkv + kv) * qcap * d;
        let tbase = (li * nkv + kv) * 96 * d;
        let ksbase = (li * nkv + kv) * nblocks * d;
        let vsbase = (li * nkv + kv) * qcap;
        let mut mx = -1000000.0f32;
        let mut s = 0;
        while s <= pos {
            let mut dot = 0.0f32;
            let mut i = 0;
            while i < d {
                dot += q[j * d + i] * kvq8_k_elem(
                    kq8, kscale, ktail, qbase, tbase, ksbase,
                    d, s, i, q8_upto);
                i += 1;
            }
            scores[s] = dot * scale;
            if scores[s] > mx {
                mx = scores[s];
            }
            s += 1;
        }
        let mut denom = 0.0f32;
        s = 0;
        while s <= pos {
            probs[s] = (scores[s] - mx).exp();
            denom += probs[s];
            s += 1;
        }
        guard_denom(denom);
        let mut i = 0;
        while i < d {
            attn[j * d + i] = 0.0;
            i += 1;
        }
        s = 0;
        while s <= pos {
            let ps = probs[s] / denom;
            i = 0;
            while i < d {
                attn[j * d + i] += ps * kvq8_v_elem(
                    vq8, vscale, vtail, qbase, tbase, vsbase,
                    d, s, i, q8_upto);
                i += 1;
            }
            s += 1;
        }
        j += 1;
    }
}

#[inline]
fn kvq8_k_load(kq8: &[i8], kscale: &[u16], ktail: &[u16],
               qbase: usize, tbase: usize, ksbase: usize,
               s: usize, c: usize,
               q8_upto: usize) -> Simd<f32, 16> {
    if s < q8_upto {
        Simd::<i8, 16>::from_slice(
            &kq8[qbase + s * 128 + c..qbase + s * 128 + c + 16])
            .cast::<i16>().cast::<i32>().cast::<f32>()
            * kv16_load(kscale, ksbase + (s / 32) * 128 + c)
    } else {
        kv16_load(ktail, tbase + (s % 96) * 128 + c)
    }
}

#[inline]
fn kvq8_v_load(vq8: &[i8], vscale: &[u16], vtail: &[u16],
               qbase: usize, tbase: usize, vsbase: usize,
               s: usize, c: usize,
               q8_upto: usize) -> Simd<f32, 16> {
    if s < q8_upto {
        Simd::<i8, 16>::from_slice(
            &vq8[qbase + s * 128 + c..qbase + s * 128 + c + 16])
            .cast::<i16>().cast::<i32>().cast::<f32>()
            * Simd::<f32, 16>::splat(f16_to_f32(vscale[vsbase + s]))
    } else {
        kv16_load(vtail, tbase + (s % 96) * 128 + c)
    }
}

/// SIMD pair q8tail decode attention, d==128, group==2: clone
/// of attn_decode_pair_f16 arithmetic/order with dequant loads
/// shared across the GQA pair. scalar_dot (--attn w): exact
/// order dots over dequantized K, SIMD weighted-V.
fn attn_decode_pair_q8tail(q: &[f32], attn: &mut [f32],
                    li: usize, nkv: usize, cap: usize,
                    pos: usize, scale: f32,
                    scores: &mut [f32], probs: &mut [f32],
                    scores_b: &mut [f32], probs_b: &mut [f32],
                    scalar_dot: bool, kq8: &[i8], vq8: &[i8],
                    kscale: &[u16], vscale: &[u16],
                    ktail: &[u16], vtail: &[u16]) {
    let d = 128usize;
    let qcap = if cap > 64 { cap - 64 } else { 1 };
    let nblocks = (qcap + 31) / 32;
    let q8_upto = kvq8_upto(pos);
    let mut kv = 0;
    while kv < nkv {
        let qbase = (li * nkv + kv) * qcap * d;
        let tbase = (li * nkv + kv) * 96 * d;
        let ksbase = (li * nkv + kv) * nblocks * d;
        let vsbase = (li * nkv + kv) * qcap;
        let qb = (2 * kv) * d;
        let rb = qb + d;
        let q0 = Simd::<f32, 16>::from_slice(&q[qb..qb + 16]);
        let q1 = Simd::<f32, 16>::from_slice(&q[qb + 16..qb + 32]);
        let q2 = Simd::<f32, 16>::from_slice(&q[qb + 32..qb + 48]);
        let q3 = Simd::<f32, 16>::from_slice(&q[qb + 48..qb + 64]);
        let q4 = Simd::<f32, 16>::from_slice(&q[qb + 64..qb + 80]);
        let q5 = Simd::<f32, 16>::from_slice(&q[qb + 80..qb + 96]);
        let q6 = Simd::<f32, 16>::from_slice(&q[qb + 96..qb + 112]);
        let q7 = Simd::<f32, 16>::from_slice(&q[qb + 112..qb + 128]);
        let r0 = Simd::<f32, 16>::from_slice(&q[rb..rb + 16]);
        let r1 = Simd::<f32, 16>::from_slice(&q[rb + 16..rb + 32]);
        let r2 = Simd::<f32, 16>::from_slice(&q[rb + 32..rb + 48]);
        let r3 = Simd::<f32, 16>::from_slice(&q[rb + 48..rb + 64]);
        let r4 = Simd::<f32, 16>::from_slice(&q[rb + 64..rb + 80]);
        let r5 = Simd::<f32, 16>::from_slice(&q[rb + 80..rb + 96]);
        let r6 = Simd::<f32, 16>::from_slice(&q[rb + 96..rb + 112]);
        let r7 = Simd::<f32, 16>::from_slice(&q[rb + 112..rb + 128]);
        let mut mx = -1000000.0f32;
        let mut mx_b = -1000000.0f32;
        let mut s = 0;
        while s <= pos {
            if scalar_dot {
                let mut dot = 0.0f32;
                let mut dot_b = 0.0f32;
                let mut i = 0;
                while i < d {
                    let kval = kvq8_k_elem(
                        kq8, kscale, ktail, qbase, tbase, ksbase,
                        d, s, i, q8_upto);
                    dot += q[qb + i] * kval;
                    dot_b += q[rb + i] * kval;
                    i += 1;
                }
                scores[s] = dot * scale;
                scores_b[s] = dot_b * scale;
                if scores[s] > mx {
                    mx = scores[s];
                }
                if scores_b[s] > mx_b {
                    mx_b = scores_b[s];
                }
                s += 1;
                continue;
            }
            let mut a0 = Simd::<f32, 16>::splat(0.0);
            let mut a1 = Simd::<f32, 16>::splat(0.0);
            let mut a2 = Simd::<f32, 16>::splat(0.0);
            let mut a3 = Simd::<f32, 16>::splat(0.0);
            let mut b0 = Simd::<f32, 16>::splat(0.0);
            let mut b1 = Simd::<f32, 16>::splat(0.0);
            let mut b2 = Simd::<f32, 16>::splat(0.0);
            let mut b3 = Simd::<f32, 16>::splat(0.0);
            let k0 = kvq8_k_load(kq8, kscale, ktail, qbase,
                                 tbase, ksbase, s, 0, q8_upto);
            a0 += k0 * q0;
            b0 += k0 * r0;
            let k1 = kvq8_k_load(kq8, kscale, ktail, qbase,
                                 tbase, ksbase, s, 16, q8_upto);
            a0 += k1 * q1;
            b0 += k1 * r1;
            let k2 = kvq8_k_load(kq8, kscale, ktail, qbase,
                                 tbase, ksbase, s, 32, q8_upto);
            a1 += k2 * q2;
            b1 += k2 * r2;
            let k3 = kvq8_k_load(kq8, kscale, ktail, qbase,
                                 tbase, ksbase, s, 48, q8_upto);
            a1 += k3 * q3;
            b1 += k3 * r3;
            let k4 = kvq8_k_load(kq8, kscale, ktail, qbase,
                                 tbase, ksbase, s, 64, q8_upto);
            a2 += k4 * q4;
            b2 += k4 * r4;
            let k5 = kvq8_k_load(kq8, kscale, ktail, qbase,
                                 tbase, ksbase, s, 80, q8_upto);
            a2 += k5 * q5;
            b2 += k5 * r5;
            let k6 = kvq8_k_load(kq8, kscale, ktail, qbase,
                                 tbase, ksbase, s, 96, q8_upto);
            a3 += k6 * q6;
            b3 += k6 * r6;
            let k7 = kvq8_k_load(kq8, kscale, ktail, qbase,
                                 tbase, ksbase, s, 112, q8_upto);
            a3 += k7 * q7;
            b3 += k7 * r7;
            scores[s] = ((a0 + a1) + (a2 + a3)).reduce_sum() * scale;
            scores_b[s] = ((b0 + b1) + (b2 + b3)).reduce_sum() * scale;
            if scores[s] > mx {
                mx = scores[s];
            }
            if scores_b[s] > mx_b {
                mx_b = scores_b[s];
            }
            s += 1;
        }
        let mut denom = 0.0f32;
        let mut denom_b = 0.0f32;
        s = 0;
        while s <= pos {
            probs[s] = (scores[s] - mx).exp();
            denom += probs[s];
            probs_b[s] = (scores_b[s] - mx_b).exp();
            denom_b += probs_b[s];
            s += 1;
        }
        guard_denom(denom);
        guard_denom(denom_b);
        let mut o0 = Simd::<f32, 16>::splat(0.0);
        let mut o1 = Simd::<f32, 16>::splat(0.0);
        let mut o2 = Simd::<f32, 16>::splat(0.0);
        let mut o3 = Simd::<f32, 16>::splat(0.0);
        let mut o4 = Simd::<f32, 16>::splat(0.0);
        let mut o5 = Simd::<f32, 16>::splat(0.0);
        let mut o6 = Simd::<f32, 16>::splat(0.0);
        let mut o7 = Simd::<f32, 16>::splat(0.0);
        let mut w0 = Simd::<f32, 16>::splat(0.0);
        let mut w1 = Simd::<f32, 16>::splat(0.0);
        let mut w2 = Simd::<f32, 16>::splat(0.0);
        let mut w3 = Simd::<f32, 16>::splat(0.0);
        let mut w4 = Simd::<f32, 16>::splat(0.0);
        let mut w5 = Simd::<f32, 16>::splat(0.0);
        let mut w6 = Simd::<f32, 16>::splat(0.0);
        let mut w7 = Simd::<f32, 16>::splat(0.0);
        s = 0;
        while s <= pos {
            let pa = Simd::<f32, 16>::splat(probs[s] / denom);
            let pb = Simd::<f32, 16>::splat(probs_b[s] / denom_b);
            let v0 = kvq8_v_load(vq8, vscale, vtail, qbase,
                                 tbase, vsbase, s, 0, q8_upto);
            o0 += v0 * pa;
            w0 += v0 * pb;
            let v1 = kvq8_v_load(vq8, vscale, vtail, qbase,
                                 tbase, vsbase, s, 16, q8_upto);
            o1 += v1 * pa;
            w1 += v1 * pb;
            let v2 = kvq8_v_load(vq8, vscale, vtail, qbase,
                                 tbase, vsbase, s, 32, q8_upto);
            o2 += v2 * pa;
            w2 += v2 * pb;
            let v3 = kvq8_v_load(vq8, vscale, vtail, qbase,
                                 tbase, vsbase, s, 48, q8_upto);
            o3 += v3 * pa;
            w3 += v3 * pb;
            let v4 = kvq8_v_load(vq8, vscale, vtail, qbase,
                                 tbase, vsbase, s, 64, q8_upto);
            o4 += v4 * pa;
            w4 += v4 * pb;
            let v5 = kvq8_v_load(vq8, vscale, vtail, qbase,
                                 tbase, vsbase, s, 80, q8_upto);
            o5 += v5 * pa;
            w5 += v5 * pb;
            let v6 = kvq8_v_load(vq8, vscale, vtail, qbase,
                                 tbase, vsbase, s, 96, q8_upto);
            o6 += v6 * pa;
            w6 += v6 * pb;
            let v7 = kvq8_v_load(vq8, vscale, vtail, qbase,
                                 tbase, vsbase, s, 112, q8_upto);
            o7 += v7 * pa;
            w7 += v7 * pb;
            s += 1;
        }
        o0.copy_to_slice(&mut attn[qb..qb + 16]);
        o1.copy_to_slice(&mut attn[qb + 16..qb + 32]);
        o2.copy_to_slice(&mut attn[qb + 32..qb + 48]);
        o3.copy_to_slice(&mut attn[qb + 48..qb + 64]);
        o4.copy_to_slice(&mut attn[qb + 64..qb + 80]);
        o5.copy_to_slice(&mut attn[qb + 80..qb + 96]);
        o6.copy_to_slice(&mut attn[qb + 96..qb + 112]);
        o7.copy_to_slice(&mut attn[qb + 112..qb + 128]);
        w0.copy_to_slice(&mut attn[rb..rb + 16]);
        w1.copy_to_slice(&mut attn[rb + 16..rb + 32]);
        w2.copy_to_slice(&mut attn[rb + 32..rb + 48]);
        w3.copy_to_slice(&mut attn[rb + 48..rb + 64]);
        w4.copy_to_slice(&mut attn[rb + 64..rb + 80]);
        w5.copy_to_slice(&mut attn[rb + 80..rb + 96]);
        w6.copy_to_slice(&mut attn[rb + 96..rb + 112]);
        w7.copy_to_slice(&mut attn[rb + 112..rb + 128]);
        kv += 1;
    }
}

'''


def sub(s, old, new, what, count=1):
    assert s.count(old) == count, (what, s.count(old))
    return s.replace(old, new)


def main():
    src = open(SRC).read()
    base = hashlib.sha256(src.encode()).hexdigest()

    # Insert q8tail kernels before the f16 pair kernel.
    src = sub(src, "fn attn_decode_pair_f16(",
              Q8_CODE + "fn attn_decode_pair_f16(", "insert kernels")

    # qk_norm_rope_kv: extra q8 params.
    src = sub(src,
              "                   kcache16: &mut [u16],\n"
              "                   vcache16: &mut [u16], kv_f16: bool,\n"
              "                   li: usize, cap: usize) {",
              "                   kcache16: &mut [u16],\n"
              "                   vcache16: &mut [u16], kv_f16: bool,\n"
              "                   kv_q8: bool, kq8: &mut [i8],\n"
              "                   vq8: &mut [i8], kscale: &mut [u16],\n"
              "                   vscale: &mut [u16], ktail: &mut [u16],\n"
              "                   vtail: &mut [u16],\n"
              "                   li: usize, cap: usize) {",
              "qk signature")

    # d != 128 write path: q8 ring write + age-out.
    src = sub(src,
              """        let mut j = 0;
        while j < nkv {
            let base = ((li * nkv + j) * cap + pos) * d;
            let mut i = 0;
            while i < d {
                if kv_f16 {""",
              """        if kv_q8 {
            kvq8_age_out(li, nkv, cap, d, pos, kq8, vq8,
                         kscale, vscale, ktail, vtail);
        }
        let mut j = 0;
        while j < nkv {
            let base = ((li * nkv + j) * cap + pos) * d;
            let tbase = ((li * nkv + j) * 96 + pos % 96) * d;
            let mut i = 0;
            while i < d {
                if kv_q8 {
                    ktail[tbase + i] =
                        f32_to_f16(k[j * d + i]);
                    vtail[tbase + i] =
                        f32_to_f16(v[j * d + i]);
                } else if kv_f16 {""",
              "qk scalar write")

    # d == 128 write path: age-out once before the K head loop.
    src = sub(src,
              """    j = 0;
    while j < nkv {
        let base = j * d;
        let kvbase = ((li * nkv + j) * cap + pos) * d;""",
              """    if kv_q8 {
        kvq8_age_out(li, nkv, cap, d, pos, kq8, vq8,
                     kscale, vscale, ktail, vtail);
    }
    j = 0;
    while j < nkv {
        let base = j * d;
        let kvbase = ((li * nkv + j) * cap + pos) * d;
        let tbase = ((li * nkv + j) * 96 + pos % 96) * d;""",
              "qk simd age-out")

    # d == 128 store: q8 writes the same f16 values to the ring.
    src = sub(src,
              """            if kv_f16 {
                // s234/s192: same f32 values, RNE to f16.
                let klo = (an * cv - bn * sv).to_array();
                let khi = (bn * cv + an * sv).to_array();
                let vlo = Simd::<f32, 16>::from_slice(
                    &v[base + c..base + c + 16]).to_array();
                let vhi = Simd::<f32, 16>::from_slice(
                    &v[base + half + c..base + half + c + 16])
                    .to_array();
                let mut lane = 0;
                while lane < 16 {
                    kcache16[kvbase + c + lane] =
                        f32_to_f16(klo[lane]);
                    kcache16[kvbase + half + c + lane] =
                        f32_to_f16(khi[lane]);
                    vcache16[kvbase + c + lane] =
                        f32_to_f16(vlo[lane]);
                    vcache16[kvbase + half + c + lane] =
                        f32_to_f16(vhi[lane]);
                    lane += 1;
                }
            } else {""",
              """            if kv_q8 || kv_f16 {
                // s234/s192 f16 / s500 q8tail ring: same f32
                // values, RNE to f16; q8tail destination is
                // the tail ring slot, not the full cache.
                let klo = (an * cv - bn * sv).to_array();
                let khi = (bn * cv + an * sv).to_array();
                let vlo = Simd::<f32, 16>::from_slice(
                    &v[base + c..base + c + 16]).to_array();
                let vhi = Simd::<f32, 16>::from_slice(
                    &v[base + half + c..base + half + c + 16])
                    .to_array();
                let kdst = if kv_q8 { tbase } else { kvbase };
                let mut lane = 0;
                while lane < 16 {
                    if kv_q8 {
                        ktail[kdst + c + lane] =
                            f32_to_f16(klo[lane]);
                        ktail[kdst + half + c + lane] =
                            f32_to_f16(khi[lane]);
                        vtail[kdst + c + lane] =
                            f32_to_f16(vlo[lane]);
                        vtail[kdst + half + c + lane] =
                            f32_to_f16(vhi[lane]);
                    } else {
                        kcache16[kdst + c + lane] =
                            f32_to_f16(klo[lane]);
                        kcache16[kdst + half + c + lane] =
                            f32_to_f16(khi[lane]);
                        vcache16[kdst + c + lane] =
                            f32_to_f16(vlo[lane]);
                        vcache16[kdst + half + c + lane] =
                            f32_to_f16(vhi[lane]);
                    }
                    lane += 1;
                }
            } else {""",
              "qk simd store")

    # Usage strings (2) + decl + parse.
    usage = "[--attn simd|w|exact] [--kv f32|f16|auto]"
    assert src.count(usage) == 2, ("usage", src.count(usage))
    src = src.replace(usage, usage.replace("auto]", "auto|q8tail]"))
    src = sub(src, "    let mut kv_auto = false; // s314: --kv auto, T=4096",
              "    let mut kv_auto = false; // s314: --kv auto, T=4096\n"
              "    let mut kv_q8 = false; // s500: --kv q8tail candidate",
              "decl")
    src = sub(src,
              """            } else if arg == "--kv" {
                if val == "f32" {
                    kv_f16 = false;
                    kv_auto = false;
                } else if val == "f16" {
                    kv_f16 = true;
                    kv_auto = false;
                } else if val == "auto" {
                    kv_auto = true;
                } else {
                    fail(format!("bad --kv \\"{}\\" (f32|f16|auto)",
                                 val));
                }""",
              """            } else if arg == "--kv" {
                if val == "f32" {
                    kv_f16 = false;
                    kv_auto = false;
                    kv_q8 = false;
                } else if val == "f16" {
                    kv_f16 = true;
                    kv_auto = false;
                    kv_q8 = false;
                } else if val == "auto" {
                    kv_auto = true;
                    kv_q8 = false;
                } else if val == "q8tail" {
                    kv_q8 = true;
                    kv_f16 = false;
                    kv_auto = false;
                } else {
                    fail(format!(
                        "bad --kv \\"{}\\" (f32|f16|auto|q8tail)",
                        val));
                }""",
              "parse")

    # Banner: name, kv value, bytes/token (allocated/cap ceil).
    src = sub(src, 'println!("v19-kvauto attn=',
              'println!("v19-kvq8perdim attn=', "banner name")
    src = sub(src, '             if kv_f16 { "f16" } else { "f32" },',
              '             if kv_q8 { "q8tail" }\n'
              '             else if kv_f16 { "f16" } else { "f32" },',
              "banner kv")
    src = sub(src,
              """             cfg.layers * nkv * d
                 * if kv_f16 { 4 } else { 8 });""",
              """             if kv_q8 {
                 // s500 allocated bytes / cap, ceil: q8 data
                 // + K block scales + V row scales + tail rings.
                 (2 * cfg.layers * nkv
                      * (if cap > 64 { cap - 64 } else { 1 }) * d
                  + cfg.layers * nkv
                      * (((if cap > 64 { cap - 64 } else { 1 })
                          + 31) / 32) * d * 2
                  + cfg.layers * nkv
                      * (if cap > 64 { cap - 64 } else { 1 }) * 2
                  + 2 * cfg.layers * nkv * 96 * d * 2
                  + cap - 1) / cap
             } else {
                 cfg.layers * nkv * d
                     * if kv_f16 { 4 } else { 8 }
             });""",
              "banner bytes")

    # Allocation: only the selected storage is allocated.
    src = sub(src,
              """    let mut kcache32 =
        vec![0.0f32; if kv_f16 { 0 } else { kv_elems }];
    let mut vcache32 =
        vec![0.0f32; if kv_f16 { 0 } else { kv_elems }];
    let mut kcache16 =
        vec![0u16; if kv_f16 { kv_elems } else { 0 }];
    let mut vcache16 =
        vec![0u16; if kv_f16 { kv_elems } else { 0 }];""",
              """    let mut kcache32 =
        vec![0.0f32; if kv_f16 || kv_q8 { 0 } else { kv_elems }];
    let mut vcache32 =
        vec![0.0f32; if kv_f16 || kv_q8 { 0 } else { kv_elems }];
    let mut kcache16 =
        vec![0u16; if kv_f16 { kv_elems } else { 0 }];
    let mut vcache16 =
        vec![0u16; if kv_f16 { kv_elems } else { 0 }];
    // s500 q8tail storage (empty unless --kv q8tail).
    let kv_qcap = if cap > 64 { cap - 64 } else { 1 };
    let kv_nblocks = (kv_qcap + 31) / 32;
    let mut kq8 = vec![0i8; if kv_q8 {
        cfg.layers * nkv * kv_qcap * d
    } else {
        0
    }];
    let mut vq8 = vec![0i8; if kv_q8 {
        cfg.layers * nkv * kv_qcap * d
    } else {
        0
    }];
    let mut kscale = vec![0u16; if kv_q8 {
        cfg.layers * nkv * kv_nblocks * d
    } else {
        0
    }];
    let mut vscale = vec![0u16; if kv_q8 {
        cfg.layers * nkv * kv_qcap
    } else {
        0
    }];
    let mut ktail = vec![0u16; if kv_q8 {
        cfg.layers * nkv * 96 * d
    } else {
        0
    }];
    let mut vtail = vec![0u16; if kv_q8 {
        cfg.layers * nkv * 96 * d
    } else {
        0
    }];""",
              "alloc")

    # Streaming semantics: no chunked prefill under q8tail.
    src = sub(src,
              "    let can_batch = !score && h % 256 == 0"
              " && (nq * d) % 256 == 0 && ffn % 256 == 0;",
              "    let can_batch = !score && !kv_q8 && h % 256 == 0"
              " && (nq * d) % 256 == 0 && ffn % 256 == 0;",
              "can_batch")

    # qk call sites (prefill chunk + decode loop): pass q8 bufs.
    src = sub(src, "kv_f16, li, cap);",
              "kv_f16, kv_q8, &mut kq8, &mut vq8,\n"
              "                        &mut kscale, &mut vscale,\n"
              "                        &mut ktail, &mut vtail, li, cap);",
              "qk call sites", count=2)

    # Decode attention dispatch: q8tail branch first.
    src = sub(src,
              """            if attn_mode != 2 && d == 128 {
                if kv_f16 {
                    attn_decode_simd_f16(&q, &kcache16, &vcache16,""",
              """            if kv_q8 {
                if attn_mode != 2 && d == 128 && group == 2 {
                    attn_decode_pair_q8tail(
                        &q, &mut attn, li, nkv, cap, pos,
                        attn_scale, &mut scores, &mut probs,
                        &mut scores_b, &mut probs_b,
                        attn_mode == 1, &kq8, &vq8, &kscale,
                        &vscale, &ktail, &vtail);
                } else {
                    attn_q8tail_scalar(
                        &q, &mut attn, li, nq, nkv, group, d,
                        cap, pos, attn_scale, &mut scores,
                        &mut probs, &kq8, &vq8, &kscale,
                        &vscale, &ktail, &vtail);
                }
            } else if attn_mode != 2 && d == 128 {
                if kv_f16 {
                    attn_decode_simd_f16(&q, &kcache16, &vcache16,""",
              "decode dispatch")

    open(OUT, "w").write(src)
    print(f"kvq8perdim: base {base[:12]} -> "
          f"{hashlib.sha256(src.encode()).hexdigest()[:12]}, "
          f"{src.count(chr(10))} lines")


if __name__ == "__main__":
    main()
