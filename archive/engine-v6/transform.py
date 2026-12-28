#!/usr/bin/env python3
"""Derive engine-v6/engine.rt from ../engine-v5/engine.rt.

Change: vectorize PREFILL attention (v5: scalar per token/head;
profile 17.9% of prefill, 5.23 ms/tok). Chunk stays T=32.
Per layer/chunk the KV-fill loop (head-norm, RoPE, KV store) now
runs for all chunk tokens first, then one attention phase:
- default (--attn simd): per query token, SIMD f32 dot over KV
  (4 accumulators x Simd<f32,16>, same chunking/reduce order as
  v5 decode attn_decode_simd) + 8-accumulator SIMD weighted-V,
  scalar softmax. GQA share: when group==2 (Qwen3-0.6B: NQ=16,
  NKV=8) the two query heads sharing a KV head are computed as a
  pair, each K/V vector loaded once for both heads. Other group
  sizes use the same SIMD kernels one head at a time.
- --attn w: exact-order scalar dot (paired heads share the K
  load, per-dot i order unchanged) + SIMD weighted-V, in prefill
  AND decode => bit-identical to v5 --attn w / v4 (per-element
  weighted-V s order kept, probs pre-divided as in v5 decode w).
- --attn exact: original v5 scalar prefill loop, extracted
  verbatim below and kept as the fallback (also d!=128).
KV store copy is SIMD when d==128 (bit-identical). Decode,
matmat, norms, RoPE, sampler unchanged from v5.
Default SIMD prefill reorders the dot sum vs v5 scalar prefill
(~1e-6 rel), so gen ids may diverge from v5 default; w is exact.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "..", "engine-v5", "engine.rt")).read()


def sub(s, old, new, n=1):
    assert s.count(old) == n, f"anchor count {s.count(old)} != {n}: {old[:90]!r}"
    return s.replace(old, new)


# ---- header / usage / mode line ----
src = sub(src, "// Engine-v5: engine-v4 (n4 prefill) + engine-v3 decode cuts:",
"""// Engine-v6: engine-v5 + SIMD prefill attention (chunk T=32,
// per query token SIMD dot over KV + weighted V, GQA pair share
// when group==2; '--attn w' exact-order dot + SIMD weighted-V
// in prefill and decode, bit-identical; '--attn exact' scalar).
// Base:
// Engine-v5: engine-v4 (n4 prefill) + engine-v3 decode cuts:""")
src = sub(src, "engine_v5 <file.gguf>", "engine_v6 <file.gguf>", n=2)
src = sub(src,
    "    let mut attn_mode: usize = 0; // 0 simd, 1 w (exact dot), 2 exact",
    "    let mut attn_mode: usize = 0; // 0 simd, 1 w (exact dot), 2 exact; prefill+decode")
src = sub(src, 'println!("v5 attn={} debug={} rope_table_bytes={}",',
               'println!("v6 attn={} debug={} rope_table_bytes={}",')

# ---- prefill attention kernels, before argmax ----
KERNELS = r'''
// ---------- engine-v6 prefill attention kernels ----------

/// One query head, d==128: SIMD dot (4 accumulators, same order
/// as attn_decode_simd) + SIMD weighted-V over s<=pos in the KV
/// cache at kbase. scalar_dot (--attn w): exact-order scalar dot
/// + SIMD weighted-V => bit-identical to the scalar loop.
fn attn_head_prefill_simd(q: &[f32], kcache: &[f32], vcache: &[f32],
                          attn: &mut [f32], kbase: usize, pos: usize,
                          scale: f32, scores: &mut [f32],
                          probs: &mut [f32], scalar_dot: bool) {
    let d = 128usize;
    let q0 = Simd::<f32, 16>::from_slice(&q[0..16]);
    let q1 = Simd::<f32, 16>::from_slice(&q[16..32]);
    let q2 = Simd::<f32, 16>::from_slice(&q[32..48]);
    let q3 = Simd::<f32, 16>::from_slice(&q[48..64]);
    let q4 = Simd::<f32, 16>::from_slice(&q[64..80]);
    let q5 = Simd::<f32, 16>::from_slice(&q[80..96]);
    let q6 = Simd::<f32, 16>::from_slice(&q[96..112]);
    let q7 = Simd::<f32, 16>::from_slice(&q[112..128]);
    let mut mx = -1000000.0f32;
    let mut s = 0;
    while s <= pos {
        let kb = kbase + s * d;
        if scalar_dot {
            let mut dot = 0.0f32;
            let mut i = 0;
            while i < d {
                dot += q[i] * kcache[kb + i];
                i += 1;
            }
            scores[s] = dot * scale;
            if scores[s] > mx {
                mx = scores[s];
            }
            s += 1;
            continue;
        }
        let mut a0 = Simd::<f32, 16>::splat(0.0);
        let mut a1 = Simd::<f32, 16>::splat(0.0);
        let mut a2 = Simd::<f32, 16>::splat(0.0);
        let mut a3 = Simd::<f32, 16>::splat(0.0);
        a0 += Simd::<f32, 16>::from_slice(&kcache[kb..kb + 16]) * q0;
        a0 += Simd::<f32, 16>::from_slice(&kcache[kb + 16..kb + 32]) * q1;
        a1 += Simd::<f32, 16>::from_slice(&kcache[kb + 32..kb + 48]) * q2;
        a1 += Simd::<f32, 16>::from_slice(&kcache[kb + 48..kb + 64]) * q3;
        a2 += Simd::<f32, 16>::from_slice(&kcache[kb + 64..kb + 80]) * q4;
        a2 += Simd::<f32, 16>::from_slice(&kcache[kb + 80..kb + 96]) * q5;
        a3 += Simd::<f32, 16>::from_slice(&kcache[kb + 96..kb + 112]) * q6;
        a3 += Simd::<f32, 16>::from_slice(&kcache[kb + 112..kb + 128]) * q7;
        let dot = ((a0 + a1) + (a2 + a3)).reduce_sum();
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
    s = 0;
    while s <= pos {
        probs[s] = probs[s] / denom;
        s += 1;
    }
    let mut o0 = Simd::<f32, 16>::splat(0.0);
    let mut o1 = Simd::<f32, 16>::splat(0.0);
    let mut o2 = Simd::<f32, 16>::splat(0.0);
    let mut o3 = Simd::<f32, 16>::splat(0.0);
    let mut o4 = Simd::<f32, 16>::splat(0.0);
    let mut o5 = Simd::<f32, 16>::splat(0.0);
    let mut o6 = Simd::<f32, 16>::splat(0.0);
    let mut o7 = Simd::<f32, 16>::splat(0.0);
    s = 0;
    while s <= pos {
        let vb = kbase + s * d;
        let p = Simd::<f32, 16>::splat(probs[s]);
        o0 += Simd::<f32, 16>::from_slice(&vcache[vb..vb + 16]) * p;
        o1 += Simd::<f32, 16>::from_slice(&vcache[vb + 16..vb + 32]) * p;
        o2 += Simd::<f32, 16>::from_slice(&vcache[vb + 32..vb + 48]) * p;
        o3 += Simd::<f32, 16>::from_slice(&vcache[vb + 48..vb + 64]) * p;
        o4 += Simd::<f32, 16>::from_slice(&vcache[vb + 64..vb + 80]) * p;
        o5 += Simd::<f32, 16>::from_slice(&vcache[vb + 80..vb + 96]) * p;
        o6 += Simd::<f32, 16>::from_slice(&vcache[vb + 96..vb + 112]) * p;
        o7 += Simd::<f32, 16>::from_slice(&vcache[vb + 112..vb + 128]) * p;
        s += 1;
    }
    o0.copy_to_slice(&mut attn[0..16]);
    o1.copy_to_slice(&mut attn[16..32]);
    o2.copy_to_slice(&mut attn[32..48]);
    o3.copy_to_slice(&mut attn[48..64]);
    o4.copy_to_slice(&mut attn[64..80]);
    o5.copy_to_slice(&mut attn[80..96]);
    o6.copy_to_slice(&mut attn[96..112]);
    o7.copy_to_slice(&mut attn[112..128]);
}

/// Chunk prefill attention, d==128, group==2: per query token t
/// and KV head kv, the two GQA query heads (2*kv, 2*kv+1) share
/// each K/V vector load. Dot/weighted-V arithmetic per head is
/// identical to attn_head_prefill_simd (4-acc dot, 8-acc V,
/// scalar softmax); scalar_dot keeps exact dot order per head.
fn attn_prefill_pair(q_c: &[f32], kcache: &[f32], vcache: &[f32],
                     attn_c: &mut [f32], li: usize, nq: usize,
                     nkv: usize, cap: usize, chunk_start: usize,
                     n: usize, scale: f32, scores: &mut [f32],
                     probs: &mut [f32], scores_b: &mut [f32],
                     probs_b: &mut [f32], scalar_dot: bool) {
    let d = 128usize;
    let mut t = 0;
    while t < n {
        let pos = chunk_start + t;
        let mut kv = 0;
        while kv < nkv {
            let kbase = (li * nkv + kv) * cap * d;
            let qb = t * nq * d + (2 * kv) * d;
            let rb = qb + d;
            let q0 = Simd::<f32, 16>::from_slice(&q_c[qb..qb + 16]);
            let q1 = Simd::<f32, 16>::from_slice(&q_c[qb + 16..qb + 32]);
            let q2 = Simd::<f32, 16>::from_slice(&q_c[qb + 32..qb + 48]);
            let q3 = Simd::<f32, 16>::from_slice(&q_c[qb + 48..qb + 64]);
            let q4 = Simd::<f32, 16>::from_slice(&q_c[qb + 64..qb + 80]);
            let q5 = Simd::<f32, 16>::from_slice(&q_c[qb + 80..qb + 96]);
            let q6 = Simd::<f32, 16>::from_slice(&q_c[qb + 96..qb + 112]);
            let q7 = Simd::<f32, 16>::from_slice(&q_c[qb + 112..qb + 128]);
            let r0 = Simd::<f32, 16>::from_slice(&q_c[rb..rb + 16]);
            let r1 = Simd::<f32, 16>::from_slice(&q_c[rb + 16..rb + 32]);
            let r2 = Simd::<f32, 16>::from_slice(&q_c[rb + 32..rb + 48]);
            let r3 = Simd::<f32, 16>::from_slice(&q_c[rb + 48..rb + 64]);
            let r4 = Simd::<f32, 16>::from_slice(&q_c[rb + 64..rb + 80]);
            let r5 = Simd::<f32, 16>::from_slice(&q_c[rb + 80..rb + 96]);
            let r6 = Simd::<f32, 16>::from_slice(&q_c[rb + 96..rb + 112]);
            let r7 = Simd::<f32, 16>::from_slice(&q_c[rb + 112..rb + 128]);
            let mut mx = -1000000.0f32;
            let mut mx_b = -1000000.0f32;
            let mut s = 0;
            while s <= pos {
                let kb = kbase + s * d;
                if scalar_dot {
                    // Exact-order dots, K element shared.
                    let mut dot = 0.0f32;
                    let mut dot_b = 0.0f32;
                    let mut i = 0;
                    while i < d {
                        let kval = kcache[kb + i];
                        dot += q_c[qb + i] * kval;
                        dot_b += q_c[rb + i] * kval;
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
                let k0 = Simd::<f32, 16>::from_slice(&kcache[kb..kb + 16]);
                a0 += k0 * q0;
                b0 += k0 * r0;
                let k1 = Simd::<f32, 16>::from_slice(&kcache[kb + 16..kb + 32]);
                a0 += k1 * q1;
                b0 += k1 * r1;
                let k2 = Simd::<f32, 16>::from_slice(&kcache[kb + 32..kb + 48]);
                a1 += k2 * q2;
                b1 += k2 * r2;
                let k3 = Simd::<f32, 16>::from_slice(&kcache[kb + 48..kb + 64]);
                a1 += k3 * q3;
                b1 += k3 * r3;
                let k4 = Simd::<f32, 16>::from_slice(&kcache[kb + 64..kb + 80]);
                a2 += k4 * q4;
                b2 += k4 * r4;
                let k5 = Simd::<f32, 16>::from_slice(&kcache[kb + 80..kb + 96]);
                a2 += k5 * q5;
                b2 += k5 * r5;
                let k6 = Simd::<f32, 16>::from_slice(&kcache[kb + 96..kb + 112]);
                a3 += k6 * q6;
                b3 += k6 * r6;
                let k7 = Simd::<f32, 16>::from_slice(&kcache[kb + 112..kb + 128]);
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
            s = 0;
            while s <= pos {
                probs[s] = probs[s] / denom;
                probs_b[s] = probs_b[s] / denom_b;
                s += 1;
            }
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
                let vb = kbase + s * d;
                let pa = Simd::<f32, 16>::splat(probs[s]);
                let pb = Simd::<f32, 16>::splat(probs_b[s]);
                let v0 = Simd::<f32, 16>::from_slice(&vcache[vb..vb + 16]);
                o0 += v0 * pa;
                w0 += v0 * pb;
                let v1 = Simd::<f32, 16>::from_slice(&vcache[vb + 16..vb + 32]);
                o1 += v1 * pa;
                w1 += v1 * pb;
                let v2 = Simd::<f32, 16>::from_slice(&vcache[vb + 32..vb + 48]);
                o2 += v2 * pa;
                w2 += v2 * pb;
                let v3 = Simd::<f32, 16>::from_slice(&vcache[vb + 48..vb + 64]);
                o3 += v3 * pa;
                w3 += v3 * pb;
                let v4 = Simd::<f32, 16>::from_slice(&vcache[vb + 64..vb + 80]);
                o4 += v4 * pa;
                w4 += v4 * pb;
                let v5 = Simd::<f32, 16>::from_slice(&vcache[vb + 80..vb + 96]);
                o5 += v5 * pa;
                w5 += v5 * pb;
                let v6 = Simd::<f32, 16>::from_slice(&vcache[vb + 96..vb + 112]);
                o6 += v6 * pa;
                w6 += v6 * pb;
                let v7 = Simd::<f32, 16>::from_slice(&vcache[vb + 112..vb + 128]);
                o7 += v7 * pa;
                w7 += v7 * pb;
                s += 1;
            }
            o0.copy_to_slice(&mut attn_c[qb..qb + 16]);
            o1.copy_to_slice(&mut attn_c[qb + 16..qb + 32]);
            o2.copy_to_slice(&mut attn_c[qb + 32..qb + 48]);
            o3.copy_to_slice(&mut attn_c[qb + 48..qb + 64]);
            o4.copy_to_slice(&mut attn_c[qb + 64..qb + 80]);
            o5.copy_to_slice(&mut attn_c[qb + 80..qb + 96]);
            o6.copy_to_slice(&mut attn_c[qb + 96..qb + 112]);
            o7.copy_to_slice(&mut attn_c[qb + 112..qb + 128]);
            w0.copy_to_slice(&mut attn_c[rb..rb + 16]);
            w1.copy_to_slice(&mut attn_c[rb + 16..rb + 32]);
            w2.copy_to_slice(&mut attn_c[rb + 32..rb + 48]);
            w3.copy_to_slice(&mut attn_c[rb + 48..rb + 64]);
            w4.copy_to_slice(&mut attn_c[rb + 64..rb + 80]);
            w5.copy_to_slice(&mut attn_c[rb + 80..rb + 96]);
            w6.copy_to_slice(&mut attn_c[rb + 96..rb + 112]);
            w7.copy_to_slice(&mut attn_c[rb + 112..rb + 128]);
            kv += 1;
        }
        t += 1;
    }
}

/// Chunk prefill attention dispatch, d==128 (caller keeps the
/// scalar loop for --attn exact / d!=128). Causal: query token t
/// reads s <= chunk_start+t, incl. earlier chunks via KV cache.
fn attn_prefill_simd(q_c: &[f32], kcache: &[f32], vcache: &[f32],
                     attn_c: &mut [f32], li: usize, nq: usize,
                     nkv: usize, group: usize, cap: usize,
                     chunk_start: usize, n: usize, scale: f32,
                     scores: &mut [f32], probs: &mut [f32],
                     scores_b: &mut [f32], probs_b: &mut [f32],
                     scalar_dot: bool) {
    if group == 2 {
        attn_prefill_pair(q_c, kcache, vcache, attn_c, li, nq, nkv,
                          cap, chunk_start, n, scale, scores, probs,
                          scores_b, probs_b, scalar_dot);
        return;
    }
    let d = 128usize;
    let mut t = 0;
    while t < n {
        let pos = chunk_start + t;
        let mut j = 0;
        while j < nq {
            let kv = j / group;
            let kbase = (li * nkv + kv) * cap * d;
            let qb = t * nq * d + j * d;
            attn_head_prefill_simd(&q_c[qb..qb + d], kcache, vcache,
                                   &mut attn_c[qb..qb + d], kbase, pos,
                                   scale, scores, probs, scalar_dot);
            j += 1;
        }
        t += 1;
    }
}

'''
src = sub(src, "/// Masked SIMD argmax", KERNELS + "/// Masked SIMD argmax")

# ---- second scores/probs pair for GQA-paired heads ----
src = sub(src,
    "    let mut scores = vec![0.0f32; cap];\n    let mut probs = vec![0.0f32; cap];",
    "    let mut scores = vec![0.0f32; cap];\n    let mut probs = vec![0.0f32; cap];\n"
    "    let mut scores_b = vec![0.0f32; cap]; // v6 GQA pair head\n"
    "    let mut probs_b = vec![0.0f32; cap];")

# ---- SIMD KV store copy in prefill fill loop (bit-identical) ----
KV_OLD = """                    let mut j = 0;
                    while j < nkv {
                        let base = ((li * nkv + j) * cap + pos_t) * d;
                        let mut i = 0;
                        while i < d {
                            kcache[base + i] = k_c[t * nkv * d + j * d + i];
                            vcache[base + i] = v_c[t * nkv * d + j * d + i];
                            i += 1;
                        }
                        j += 1;
                    }
"""
KV_NEW = """                    let mut j = 0;
                    while j < nkv {
                        let base = ((li * nkv + j) * cap + pos_t) * d;
                        if d == 128 {
                            let kb_c = t * nkv * d + j * d;
                            let mut c = 0;
                            while c < 128 {
                                Simd::<f32, 16>::from_slice(
                                    &k_c[kb_c + c..kb_c + c + 16])
                                    .copy_to_slice(
                                        &mut kcache[base + c..base + c + 16]);
                                Simd::<f32, 16>::from_slice(
                                    &v_c[kb_c + c..kb_c + c + 16])
                                    .copy_to_slice(
                                        &mut vcache[base + c..base + c + 16]);
                                c += 16;
                            }
                        } else {
                            let mut i = 0;
                            while i < d {
                                kcache[base + i] = k_c[t * nkv * d + j * d + i];
                                vcache[base + i] = v_c[t * nkv * d + j * d + i];
                                i += 1;
                            }
                        }
                        j += 1;
                    }
"""
src = sub(src, KV_OLD, KV_NEW)

# ---- split fill loop from attention; dispatch SIMD vs scalar ----
# Extract the original scalar prefill attention block verbatim and
# keep it as the --attn exact / d!=128 fallback, in its own t loop.
START = "                    j = 0;\n                    while j < nq {"
END = ("                        j += 1;\n                    }\n"
       "                    t += 1;\n                }\n"
       "                quantize_repack(&attn_c")
assert src.count(START) == 1 and src.count(END) == 1
a = src.index(START)
b = src.index(END)
scalar_block = src[a:b] + "                        j += 1;\n                    }\n"
# j was declared in the fill loop in v5; declare it here now.
scalar_block = scalar_block.replace("                    j = 0;",
                                    "                    let mut j = 0;", 1)
dispatch = (
    "                    t += 1;\n"
    "                }\n"
    "                // v6: attention phase over the filled chunk KV.\n"
    "                if attn_mode != 2 && d == 128 {\n"
    "                    attn_prefill_simd(&q_c, &kcache, &vcache,\n"
    "                                      &mut attn_c, li, nq, nkv,\n"
    "                                      group, cap, chunk_start, n,\n"
    "                                      attn_scale, &mut scores,\n"
    "                                      &mut probs, &mut scores_b,\n"
    "                                      &mut probs_b, attn_mode == 1);\n"
    "                } else {\n"
    "                t = 0;\n"
    "                while t < n {\n"
    "                    let pos_t = chunk_start + t;\n"
    + scalar_block +
    "                    t += 1;\n"
    "                }\n"
    "                }\n"
    "                quantize_repack(&attn_c")
src = src[:a] + dispatch + src[b + len(END):]

out = os.path.join(HERE, "engine.rt")
open(out, "w").write(src)
print(f"wrote {out} lines={src.count(chr(10)) + 1}")
