#!/usr/bin/env python3
"""Derive engine-v3/engine.rt from ../engine-repack/engine.rt.

Decode non-matvec overhead cuts (anchor-asserted):
- arg4 flags: 'd' = debug top5+checksum in timed loop (default OFF:
  SIMD argmax only), 'e' = exact-order scalar attention (default:
  SIMD f32 attention, d==128; reorders f32 sums).
- Attention decode: Simd<f32,16> dot (4 accumulators, one
  reduce_sum) + weighted-V sum (8 accumulators), softmax scalar.
  (mul_add avoided: Simd StdFloat::mul_add gave wrong logits
  here, ~2% top1 shift; plain mul+add used.)
- RoPE cos/sin table precomputed once for cap positions with the
  original powf/cos/sin formula (bit-identical values), SIMD apply
  when (d/2)%16==0; used in prefill + decode.
- RMSNorm+Q8_K quantize fused per 256-block in decode (attn/ffn/
  output norms): same ss order, same y=x*w*inv, same quantize_block
  on the same y values => bit-identical. Norm weights extracted to
  a flat f32 Vec at load (no per-element byte loads); head-norm
  in-place from extracted weights, no scratch copy.
- Argmax SIMD lane-max + index select, first-max tie-break exact.
Prefill matmat/attention unchanged.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "..", "engine-repack", "engine.rt")).read()


def sub(s, old, new, n=1):
    assert s.count(old) == n, f"anchor count {s.count(old)} != {n}: {old[:90]!r}"
    return s.replace(old, new)


src = sub(src, "use std::simd::prelude::*;",
"use std::simd::prelude::*;\nuse std::simd::StdFloat;")

src = sub(src,
"// Engine-repack: engine-prefill + repacked decode matvec, unproved.",
"""// Engine-v3: engine-repack + decode non-matvec cuts, unproved.
// SIMD f32 attention (d==128; 'e' flag = exact-order scalar),
// RoPE table, fused RMSNorm+quantize, extracted norm weights,
// SIMD argmax; top5/checksum only under 'd' debug flag (arg4).
// Engine-repack: engine-prefill + repacked decode matvec, unproved.""")

# ---- new kernels, inserted before parse_usize ----
kernels = r'''
// ---------- engine-v3 decode non-matvec kernels ----------

/// Append an F32 norm weight's values to dst (load-time extraction).
fn extract_norm(arena: &[u8], w: Weight, dst: &mut Vec<f32>) {
    let mut i = 0;
    while i < w.cols {
        dst.push(norm_at(arena, w, i));
        i += 1;
    }
}

/// Fused RMSNorm + Q8_K quantize (decode): y = rmsnorm(x, w) with
/// the original scalar ss order and y[i]=x[i]*w[i]*inv, quantizing
/// each 256-block of y as soon as it is computed (same values into
/// the same quantize_block => bit-identical acts). y stays filled
/// for the cols%256!=0 scalar-matvec fallback. Stats time only the
/// quantize_block calls, as quantize_input did.
fn rmsnorm_quant_fused(x: &[f32], w: &[f32], y: &mut [f32], n: usize,
                       eps: f32, acts: &mut [Q8K],
                       stats: &mut QuantStats) {
    let mut ss = 0.0f32;
    let mut i = 0;
    while i < n {
        ss += x[i] * x[i];
        i += 1;
    }
    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    if n % 256 != 0 {
        i = 0;
        while i < n {
            y[i] = x[i] * w[i] * inv;
            i += 1;
        }
        return;
    }
    assert!(acts.len() >= n / 256);
    let mut b = 0;
    while b < n / 256 {
        i = 0;
        while i < 256 {
            y[b * 256 + i] = x[b * 256 + i] * w[b * 256 + i] * inv;
            i += 1;
        }
        let t = Instant::now();
        quantize_block(&y[b * 256..(b + 1) * 256], &mut acts[b]);
        stats.ns += t.elapsed().as_nanos();
        b += 1;
    }
    stats.calls += 1;
    stats.blocks += n / 256;
}

/// Per-head RMSNorm in place from extracted weights (decode):
/// same scalar ss order / arithmetic as head_norm_inplace, no
/// scratch copy, no per-element byte loads.
fn head_norm_fast(v: &mut [f32], w: &[f32], nheads: usize, d: usize,
                  eps: f32) {
    let mut j = 0;
    while j < nheads {
        let mut ss = 0.0f32;
        let mut i = 0;
        while i < d {
            ss += v[j * d + i] * v[j * d + i];
            i += 1;
        }
        let inv = 1.0 / (ss / (d as f32) + eps).sqrt();
        i = 0;
        while i < d {
            v[j * d + i] = v[j * d + i] * w[i] * inv;
            i += 1;
        }
        j += 1;
    }
}

/// RoPE from precomputed cos/sin tables [pos][d/2] (values computed
/// with the original powf/cos/sin formula => bit-identical);
/// SIMD apply when (d/2)%16==0, else scalar table apply. Same
/// per-element a*c-b*s / b*c+a*s arithmetic as rope_inplace.
fn rope_table_inplace(v: &mut [f32], cos: &[f32], sin: &[f32],
                      pos: usize, nheads: usize, d: usize) {
    let half = d / 2;
    let mut j = 0;
    while j < nheads {
        let base = j * d;
        if half % 16 == 0 {
            let mut c = 0;
            while c < half {
                let a = Simd::<f32, 16>::from_slice(&v[base + c..base + c + 16]);
                let b = Simd::<f32, 16>::from_slice(
                    &v[base + half + c..base + half + c + 16]);
                let cv = Simd::<f32, 16>::from_slice(
                    &cos[pos * half + c..pos * half + c + 16]);
                let sv = Simd::<f32, 16>::from_slice(
                    &sin[pos * half + c..pos * half + c + 16]);
                (a * cv - b * sv).copy_to_slice(&mut v[base + c..base + c + 16]);
                (b * cv + a * sv).copy_to_slice(
                    &mut v[base + half + c..base + half + c + 16]);
                c += 16;
            }
        } else {
            let mut i = 0;
            while i < half {
                let c = cos[pos * half + i];
                let s = sin[pos * half + i];
                let a = v[base + i];
                let b = v[base + i + half];
                v[base + i] = a * c - b * s;
                v[base + i + half] = b * c + a * s;
                i += 1;
            }
        }
        j += 1;
    }
}

/// SIMD f32 decode attention, d==128 (caller falls back to the
/// exact-order scalar loop otherwise / under 'e'). Dot: 4
/// accumulators over 16-lane chunks + one reduce_sum; weighted V:
/// 8 accumulators. Softmax exp/denom scalar, same formula.
/// NOTE: f32 summation order differs from scalar (dot chunking,
/// reduce_sum tree, ps pre-divided) => logits differ in low
/// bits; gen ids are the acceptance check, 'e' keeps exact order.
fn attn_decode_simd(q: &[f32], kcache: &[f32], vcache: &[f32],
                    attn: &mut [f32], li: usize, nq: usize,
                    nkv: usize, group: usize, cap: usize, pos: usize,
                    scale: f32, scores: &mut [f32],
                    probs: &mut [f32], scalar_dot: bool) {
    let d = 128usize;
    let mut j = 0;
    while j < nq {
        let kv = j / group;
        let kbase = (li * nkv + kv) * cap * d;
        let qb = j * d;
        let q0 = Simd::<f32, 16>::from_slice(&q[qb..qb + 16]);
        let q1 = Simd::<f32, 16>::from_slice(&q[qb + 16..qb + 32]);
        let q2 = Simd::<f32, 16>::from_slice(&q[qb + 32..qb + 48]);
        let q3 = Simd::<f32, 16>::from_slice(&q[qb + 48..qb + 64]);
        let q4 = Simd::<f32, 16>::from_slice(&q[qb + 64..qb + 80]);
        let q5 = Simd::<f32, 16>::from_slice(&q[qb + 80..qb + 96]);
        let q6 = Simd::<f32, 16>::from_slice(&q[qb + 96..qb + 112]);
        let q7 = Simd::<f32, 16>::from_slice(&q[qb + 112..qb + 128]);
        let mut mx = -1000000.0f32;
        let mut s = 0;
        while s <= pos {
            let kb = kbase + s * d;
            if scalar_dot {
                // Exact-order scalar dot (same i order/ops as the
                // original loop); weighted-V below stays SIMD.
                let mut dot = 0.0f32;
                let mut i = 0;
                while i < d {
                    dot += q[qb + i] * kcache[kb + i];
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
        o0.copy_to_slice(&mut attn[qb..qb + 16]);
        o1.copy_to_slice(&mut attn[qb + 16..qb + 32]);
        o2.copy_to_slice(&mut attn[qb + 32..qb + 48]);
        o3.copy_to_slice(&mut attn[qb + 48..qb + 64]);
        o4.copy_to_slice(&mut attn[qb + 64..qb + 80]);
        o5.copy_to_slice(&mut attn[qb + 80..qb + 96]);
        o6.copy_to_slice(&mut attn[qb + 96..qb + 112]);
        o7.copy_to_slice(&mut attn[qb + 112..qb + 128]);
        j += 1;
    }
}

/// SIMD argmax, first-max tie-break (exact): lane-wise max + index
/// select under strict >, then smallest index among max lanes.
fn argmax_simd(logits: &[f32], vocab: usize) -> usize {
    if vocab % 16 != 0 {
        let mut best = 0usize;
        let mut i = 1;
        while i < vocab {
            if logits[i] > logits[best] {
                best = i;
            }
            i += 1;
        }
        return best;
    }
    let mut bv = Simd::<f32, 16>::splat(-1000000.0);
    let mut bi = Simd::<i32, 16>::splat(0);
    let mut cur = Simd::<i32, 16>::from_array(
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
    let step = Simd::<i32, 16>::splat(16);
    let mut i = 0;
    while i < vocab {
        let v = Simd::<f32, 16>::from_slice(&logits[i..i + 16]);
        let m = v.simd_gt(bv);
        bv = m.select(v, bv);
        bi = m.select(cur, bi);
        cur += step;
        i += 16;
    }
    let vals = bv.to_array();
    let idxs = bi.to_array();
    let mut best = idxs[0] as usize;
    let mut best_val = vals[0];
    let mut lane = 1;
    while lane < 16 {
        if vals[lane] > best_val
            || (vals[lane] == best_val && (idxs[lane] as usize) < best) {
            best_val = vals[lane];
            best = idxs[lane] as usize;
        }
        lane += 1;
    }
    best
}

fn parse_usize'''
src = sub(src, "\nfn parse_usize", kernels)

# ---- flags arg4 ----
src = sub(src, """    if prompt.is_empty() {
        fail("empty prompt".to_string());
    }""",
"""    if prompt.is_empty() {
        fail("empty prompt".to_string());
    }
    // arg4 flags: 'd' debug top5+checksum in timed loop (default
    // off), 'e' exact-order scalar attention (default SIMD).
    let mut debug = false;
    let mut exact_attn = false;
    let mut compare_attn = false;
    let mut wsimd_attn = false;
    if let Some(flags) = std::env::args().nth(4) {
        let fb = flags.as_bytes();
        let mut fi = 0;
        while fi < fb.len() {
            if fb[fi] == b'd' {
                debug = true;
            } else if fb[fi] == b'e' {
                exact_attn = true;
            } else if fb[fi] == b'c' {
                compare_attn = true;
            } else if fb[fi] == b'w' {
                wsimd_attn = true;
            } else {
                fail(format!("bad flag in \\"{}\\" (want d/e)", flags));
            }
            fi += 1;
        }
    }""")

# ---- norms extraction + rope table after attn_scale ----
src = sub(src, """    let group = nq / nkv;
    let attn_scale = 1.0 / (d as f32).sqrt();""",
"""    let group = nq / nkv;
    let attn_scale = 1.0 / (d as f32).sqrt();

    // v3: extracted norm weights, flat [layer][attn h|ffn h|q d|k d]
    // then output_norm h; and RoPE cos/sin tables [cap][d/2] built
    // with the original powf/cos/sin formula (bit-identical values).
    let nstride = 2 * h + 2 * d;
    let mut norms: Vec<f32> = Vec::new();
    li = 0;
    while li < cfg.layers {
        extract_norm(arena, layers[li].attn_norm, &mut norms);
        extract_norm(arena, layers[li].ffn_norm, &mut norms);
        extract_norm(arena, layers[li].q_norm, &mut norms);
        extract_norm(arena, layers[li].k_norm, &mut norms);
        li += 1;
    }
    extract_norm(arena, output_norm, &mut norms);
    assert!(norms.len() == cfg.layers * nstride + h);
    let half = d / 2;
    let mut rope_cos = vec![0.0f32; cap * half];
    let mut rope_sin = vec![0.0f32; cap * half];
    let mut rp = 0;
    while rp < cap {
        let mut ri = 0;
        while ri < half {
            let freq = cfg.theta.powf(-(2.0 * (ri as f32)) / (d as f32));
            let ang = (rp as f32) * freq;
            rope_cos[rp * half + ri] = ang.cos();
            rope_sin[rp * half + ri] = ang.sin();
            ri += 1;
        }
        rp += 1;
    }
    println!("v3 debug={} exact_attn={} norms_f32={} rope_table_bytes={}",
             debug, exact_attn, norms.len(), cap * half * 8);""")

src = sub(src, "    let mut attn = vec![0.0f32; nq * d];",
"    let mut attn = vec![0.0f32; nq * d];\n    let mut attn2 = vec![0.0f32; nq * d]; // v3 compare mode")

src = sub(src, """    println!("prompt_len={} gen_count={} eos={}",
             prompt.len(), gen_count, fmt_opt(cfg.eos));""",
"""    println!("prompt_len={} gen_count={} eos={} debug={} exact_attn={}",
             prompt.len(), gen_count, fmt_opt(cfg.eos), debug, exact_attn);""")

# ---- prefill rope -> table ----
src = sub(src, """                    rope_inplace(&mut q_c[t * nq * d..(t + 1) * nq * d],
                                 pos_t, nq, d, cfg.theta);
                    rope_inplace(&mut k_c[t * nkv * d..(t + 1) * nkv * d],
                                 pos_t, nkv, d, cfg.theta); // v NOT roped""",
"""                    rope_table_inplace(&mut q_c[t * nq * d..(t + 1) * nq * d],
                                       &rope_cos, &rope_sin, pos_t, nq, d);
                    rope_table_inplace(&mut k_c[t * nkv * d..(t + 1) * nkv * d],
                                       &rope_cos, &rope_sin, pos_t, nkv, d); // v NOT roped""")

# ---- prefill logits: debug-gate top5/checksum, else argmax ----
src = sub(src, """                rmsnorm_into(arena, &x, output_norm, &mut hn, h, cfg.eps);
                matvec(arena, wout, &hn, &mut logits, &mut acts, &mut qstats);
                let mut top_id = [0usize; 5];
                let mut top_val = [-1000000.0f32; 5];
                i = 0;
                while i < vocab {
                    if logits[i] > top_val[4] {
                        let mut slot = 4;
                        while slot > 0 && logits[i] > top_val[slot - 1] {
                            top_id[slot] = top_id[slot - 1];
                            top_val[slot] = top_val[slot - 1];
                            slot -= 1;
                        }
                        top_id[slot] = i;
                        top_val[slot] = logits[i];
                    }
                    i += 1;
                }
                best = top_id[0];
                println!("top5 pos={} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4}",
                         prompt.len() - 1, top_id[0], top_val[0],
                         top_id[1], top_val[1], top_id[2], top_val[2],
                         top_id[3], top_val[3], top_id[4], top_val[4]);
                let mut weighted: f64 = 0.0;
                i = 0;
                while i < vocab {
                    weighted += ((i + 1) as f64) * (logits[i] as f64);
                    i += 1;
                }
                checksum += (prompt.len() as f64) * weighted;""",
"""                rmsnorm_into(arena, &x, output_norm, &mut hn, h, cfg.eps);
                matvec(arena, wout, &hn, &mut logits, &mut acts, &mut qstats);
                if debug {
                    let mut top_id = [0usize; 5];
                    let mut top_val = [-1000000.0f32; 5];
                    i = 0;
                    while i < vocab {
                        if logits[i] > top_val[4] {
                            let mut slot = 4;
                            while slot > 0 && logits[i] > top_val[slot - 1] {
                                top_id[slot] = top_id[slot - 1];
                                top_val[slot] = top_val[slot - 1];
                                slot -= 1;
                            }
                            top_id[slot] = i;
                            top_val[slot] = logits[i];
                        }
                        i += 1;
                    }
                    best = top_id[0];
                    println!("top5 pos={} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4}",
                             prompt.len() - 1, top_id[0], top_val[0],
                             top_id[1], top_val[1], top_id[2], top_val[2],
                             top_id[3], top_val[3], top_id[4], top_val[4]);
                    let mut weighted: f64 = 0.0;
                    i = 0;
                    while i < vocab {
                        weighted += ((i + 1) as f64) * (logits[i] as f64);
                        i += 1;
                    }
                    checksum += (prompt.len() as f64) * weighted;
                } else {
                    best = argmax_simd(&logits, vocab);
                }""")

# ---- decode: fused attn norm+quantize, head norms, rope table ----
src = sub(src, """            rmsnorm_into(arena, &x, lw.attn_norm, &mut hn, h, cfg.eps);
            quantize_input(&hn, h, &mut acts, &mut qstats);""",
"""            rmsnorm_quant_fused(&x, &norms[li * nstride..li * nstride + h],
                                &mut hn, h, cfg.eps, &mut acts, &mut qstats);""")

src = sub(src, """            head_norm_inplace(arena, &mut q, lw.q_norm, nq, d, cfg.eps,
                              &mut scratch);
            head_norm_inplace(arena, &mut k, lw.k_norm, nkv, d, cfg.eps,
                              &mut scratch);
            rope_inplace(&mut q, pos, nq, d, cfg.theta);
            rope_inplace(&mut k, pos, nkv, d, cfg.theta); // v NOT roped""",
"""            head_norm_fast(&mut q,
                           &norms[li * nstride + 2 * h..li * nstride + 2 * h + d],
                           nq, d, cfg.eps);
            head_norm_fast(&mut k,
                           &norms[li * nstride + 2 * h + d..li * nstride + 2 * h + 2 * d],
                           nkv, d, cfg.eps);
            rope_table_inplace(&mut q, &rope_cos, &rope_sin, pos, nq, d);
            rope_table_inplace(&mut k, &rope_cos, &rope_sin, pos, nkv, d); // v NOT roped""")

# ---- decode attention: SIMD unless exact / d!=128 ----
src = sub(src, """            j = 0;
            while j < nq {
                let kv = j / group; // GQA contiguous grouping
                let kbase = (li * nkv + kv) * cap * d;""",
"""            if !exact_attn && !compare_attn && d == 128 {
                attn_decode_simd(&q, &kcache, &vcache, &mut attn, li,
                                 nq, nkv, group, cap, pos, attn_scale,
                                 &mut scores, &mut probs, wsimd_attn);
            } else {
            j = 0;
            while j < nq {
                let kv = j / group; // GQA contiguous grouping
                let kbase = (li * nkv + kv) * cap * d;""")

src = sub(src, """                j += 1;
            }

            matvec_rep(arena, &store, lw.wo, &attn, &mut proj, &mut acts, &mut qstats);""",
"""                j += 1;
            }
            if compare_attn && d == 128 && pos == prompt.len() {
                attn_decode_simd(&q, &kcache, &vcache, &mut attn2, li,
                                 nq, nkv, group, cap, pos, attn_scale,
                                 &mut scores, &mut probs, wsimd_attn);
                let mut md = 0.0f32;
                let mut ma = 0.0f32;
                let mut ci = 0;
                while ci < nq * d {
                    let df = attn[ci] - attn2[ci];
                    let ad = if df < 0.0 { -df } else { df };
                    if ad > md { md = ad; }
                    let av = if attn[ci] < 0.0 { -attn[ci] } else { attn[ci] };
                    if av > ma { ma = av; }
                    ci += 1;
                }
                println!("attncmp pos={} layer={} maxdiff={:.8} maxattn={:.4}",
                         pos, li, md, ma);
            }
            }

            matvec_rep(arena, &store, lw.wo, &attn, &mut proj, &mut acts, &mut qstats);""")

# ---- decode: fused ffn norm+quantize ----
src = sub(src, """            rmsnorm_into(arena, &x, lw.ffn_norm, &mut hn, h, cfg.eps);
            quantize_input(&hn, h, &mut acts, &mut qstats);""",
"""            rmsnorm_quant_fused(&x,
                                &norms[li * nstride + h..li * nstride + 2 * h],
                                &mut hn, h, cfg.eps, &mut acts, &mut qstats);""")

# ---- decode logits: fused output norm+quantize, debug gate ----
src = sub(src, """            rmsnorm_into(arena, &x, output_norm, &mut hn, h, cfg.eps);
            matvec_rep(arena, &store, wout, &hn, &mut logits, &mut acts, &mut qstats);
            // Argmax (first-max tie-break) + top-5 for gap/debug.
            let mut top_id = [0usize; 5];
            let mut top_val = [-1000000.0f32; 5];
            let mut i = 0;
            while i < vocab {
                if logits[i] > top_val[4] {
                    let mut slot = 4;
                    while slot > 0 && logits[i] > top_val[slot - 1] {
                        top_id[slot] = top_id[slot - 1];
                        top_val[slot] = top_val[slot - 1];
                        slot -= 1;
                    }
                    top_id[slot] = i;
                    top_val[slot] = logits[i];
                }
                i += 1;
            }
            best = top_id[0];
            println!("top5 pos={} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4}",
                     pos, top_id[0], top_val[0], top_id[1], top_val[1],
                     top_id[2], top_val[2], top_id[3], top_val[3],
                     top_id[4], top_val[4]);
            let mut weighted: f64 = 0.0;
            i = 0;
            while i < vocab {
                weighted += ((i + 1) as f64) * (logits[i] as f64);
                i += 1;
            }
            checksum += ((pos + 1) as f64) * weighted;""",
"""            rmsnorm_quant_fused(&x,
                                &norms[cfg.layers * nstride..cfg.layers * nstride + h],
                                &mut hn, h, cfg.eps, &mut acts, &mut qstats);
            matvec_q_rep(arena, &store, wout, &hn, &acts, &mut logits);
            if debug {
                // Argmax (first-max tie-break) + top-5 for gap/debug.
                let mut top_id = [0usize; 5];
                let mut top_val = [-1000000.0f32; 5];
                let mut i = 0;
                while i < vocab {
                    if logits[i] > top_val[4] {
                        let mut slot = 4;
                        while slot > 0 && logits[i] > top_val[slot - 1] {
                            top_id[slot] = top_id[slot - 1];
                            top_val[slot] = top_val[slot - 1];
                            slot -= 1;
                        }
                        top_id[slot] = i;
                        top_val[slot] = logits[i];
                    }
                    i += 1;
                }
                best = top_id[0];
                println!("top5 pos={} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4}",
                         pos, top_id[0], top_val[0], top_id[1], top_val[1],
                         top_id[2], top_val[2], top_id[3], top_val[3],
                         top_id[4], top_val[4]);
                let mut weighted: f64 = 0.0;
                i = 0;
                while i < vocab {
                    weighted += ((i + 1) as f64) * (logits[i] as f64);
                    i += 1;
                }
                checksum += ((pos + 1) as f64) * weighted;
            } else {
                best = argmax_simd(&logits, vocab);
            }""")

open(os.path.join(HERE, "engine.rt"), "w").write(src)
print(f"engine.rt written: {len(src.splitlines())} lines")
