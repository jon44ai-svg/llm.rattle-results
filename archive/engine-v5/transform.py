#!/usr/bin/env python3
"""Derive engine-v5/engine.rt from ../engine-v4/engine.rt.

Merge: engine-v4 (n4 prefill both layouts, tokenizer/sampler,
repacked decode) + engine-v3 decode non-matvec cuts, ported:
- SIMD f32 decode attention by default (d==128, else scalar
  fallback): 4-accumulator Simd<f32,16> dot + 8-accumulator
  weighted-V, scalar softmax; plain mul+add (no mul_add).
  `--attn w` = scalar exact-order dot + SIMD weighted-V
  (bit-identical to v4: per-element weighted sum order kept);
  `--attn exact` = original scalar attention loop.
  Default SIMD reorders the f32 dot sum (~1e-6 rel attn diff);
  Q8_K quantize flips can amplify it into different gen ids
  (v3 evidence; use w/exact when exact ids matter).
- RoPE cos/sin table [cap][d/2] built once with the original
  powf/cos/sin formula (bit-identical values), SIMD apply when
  (d/2)%16==0; prefill + decode.
- Fused RMSNorm+Q8_K quantize in decode (attn/ffn/output
  norms): same ss order, same y=x*w*inv, quantize_block on the
  same y per 256-block => bit-identical acts. (v4/v2 already
  extract norm weights to f32 Vecs at load, so v3's extraction
  step is already present.) Head-norm in place, no scratch
  copy (prefill + decode, bit-identical).
- No top5/checksum by default (`--debug` re-enables, in the
  timed loop as v4): greedy = masked SIMD argmax (f32 mask
  bias 0 / -1e30 added to logits, lane max + index select
  under strict >, exact first-max tie-break over generatable
  ids); temp>0 sampler skips its top5 scan unless --debug.
Prefill matmat/attention otherwise unchanged from v4.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "..", "engine-v4", "engine.rt")).read()


def sub(s, old, new, n=1):
    assert s.count(old) == n, f"anchor count {s.count(old)} != {n}: {old[:90]!r}"
    return s.replace(old, new)


# ---- header / usage ----
src = sub(src,
"// Engine-v4: engine-v2 with perf-prefill2 n4 Q4 prefill",
"""// Engine-v5: engine-v4 (n4 prefill) + engine-v3 decode cuts:
// SIMD f32 attention by default ('--attn w' = scalar exact-order
// dot + SIMD weighted-V, bit-identical; '--attn exact' = scalar
// attention), RoPE cos/sin table, fused RMSNorm+quantize in
// decode, head-norm in place, no top5/checksum unless --debug
// (greedy = masked SIMD argmax). Base:
// Engine-v4: engine-v2 with perf-prefill2 n4 Q4 prefill""")

src = sub(src,
"""// Usage: engine_v4 <file.gguf> [--prompt TEXT] [--system TEXT |
//   --no-system] [--date TEXT] [--raw] [--think] [--ids CSV]
//   [--gen N] [--temp F] [--top-k N] [--seed N]
//   [--prefill repack|orig-drop] [prompt_csv] [gen_count]""",
"""// Usage: engine_v5 <file.gguf> [--prompt TEXT] [--system TEXT |
//   --no-system] [--date TEXT] [--raw] [--think] [--ids CSV]
//   [--gen N] [--temp F] [--top-k N] [--seed N]
//   [--prefill repack|orig-drop] [--attn simd|w|exact] [--debug]
//   [prompt_csv] [gen_count]""")

# ---- head-norm in place (v3 head_norm_fast; v4 weights already f32) ----
src = sub(src,
"""/// In-place per-head RMSNorm over d, shared weight (QK-norm, before RoPE).
fn head_norm_inplace(v: &mut [f32], w: &[f32],
                     nheads: usize, d: usize, eps: f32, scratch: &mut [f32]) {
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
            scratch[i] = v[j * d + i] * w[i] * inv;
            i += 1;
        }
        i = 0;
        while i < d {
            v[j * d + i] = scratch[i];
            i += 1;
        }
        j += 1;
    }
}""",
"""/// In-place per-head RMSNorm over d, shared weight (QK-norm, before
/// RoPE; v3 head_norm_fast): same scalar ss order / arithmetic as
/// the old scratch-copy version, no scratch copy.
fn head_norm_fast(v: &mut [f32], w: &[f32],
                  nheads: usize, d: usize, eps: f32) {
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
}""")

# ---- RoPE table apply replaces rope_inplace (v3 verbatim) ----
src = sub(src,
"""/// In-place NeoX rotate-half RoPE: pairs (i, i+d/2).
fn rope_inplace(v: &mut [f32], pos: usize, nheads: usize, d: usize,
                theta: f32) {
    let mut j = 0;
    while j < nheads {
        let base = j * d;
        let mut i = 0;
        while i < d / 2 {
            let freq = theta.powf(-(2.0 * (i as f32)) / (d as f32));
            let ang = (pos as f32) * freq;
            let c = ang.cos();
            let s = ang.sin();
            let a = v[base + i];
            let b = v[base + i + d / 2];
            v[base + i] = a * c - b * s;
            v[base + i + d / 2] = b * c + a * s;
            i += 1;
        }
        j += 1;
    }
}""",
"""/// In-place NeoX rotate-half RoPE from precomputed cos/sin tables
/// [pos][d/2] (values built with the original powf/cos/sin formula
/// => bit-identical; v3 rope_table_inplace). SIMD apply when
/// (d/2)%16==0, else scalar table apply; same per-element
/// a*c-b*s / b*c+a*s arithmetic.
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
}""")

# ---- new kernels before parse_usize (v3 verbatim + masked argmax) ----
kernels = r'''
// ---------- engine-v5 decode non-matvec kernels (from engine-v3) ----------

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

/// SIMD f32 decode attention, d==128 (caller falls back to the
/// exact-order scalar loop otherwise / under --attn exact). Dot: 4
/// accumulators over 16-lane chunks + one reduce_sum; weighted V:
/// 8 accumulators. Softmax exp/denom scalar, same formula.
/// scalar_dot (--attn w): exact-order scalar dot, SIMD weighted-V
/// (per-element s-order kept) => bit-identical to scalar attention.
/// NOTE: full-SIMD f32 summation order differs from scalar (dot
/// chunking, reduce_sum tree, probs pre-divided) => logits differ
/// in low bits; gen ids are the acceptance check.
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

/// Masked SIMD argmax, first-max tie-break (exact): bias[i] is 0.0
/// for generatable ids, -1e30 for masked ids, so logits+bias keeps
/// generatable values exact and sinks masked ids below any real
/// logit (stops are generatable, so the max is always real).
/// Lane-wise max + index select under strict >, then smallest
/// index among max lanes (= masked top5[0] of sample_token).
fn argmax_masked_simd(logits: &[f32], bias: &[f32], vocab: usize) -> usize {
    if vocab % 16 != 0 {
        let mut best = 0usize;
        let mut best_val = -1000000.0f32;
        let mut i = 0;
        while i < vocab {
            if bias[i] == 0.0 && logits[i] > best_val {
                best_val = logits[i];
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
        let v = Simd::<f32, 16>::from_slice(&logits[i..i + 16])
            + Simd::<f32, 16>::from_slice(&bias[i..i + 16]);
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

# ---- sampler: top5 scan only when wanted (--debug) ----
src = sub(src,
"""/// Masked top-5 (for the log) + sampled/greedy next id.
/// temp <= 0 is greedy (first-max tie-break over generatable).
/// temp > 0: softmax over generatable, truncated to top_k when
/// top_k > 0, drawn with the seeded xorshift64* rng.
fn sample_token(logits: &[f32], mask: &[u8], temp: f32, top_k: usize,
                rng: &mut u64, cand_id: &mut Vec<usize>,
                cand_val: &mut Vec<f32>,
                top_id: &mut [usize; 5], top_val: &mut [f32; 5])
    -> usize {""",
"""/// Masked top-5 (for the log, only when want_top5) + sampled/
/// greedy next id. temp <= 0 is greedy (first-max tie-break over
/// generatable; requires want_top5 -- the no-debug greedy path
/// uses argmax_masked_simd instead). temp > 0: softmax over
/// generatable, truncated to top_k when top_k > 0, drawn with
/// the seeded xorshift64* rng.
fn sample_token(logits: &[f32], mask: &[u8], temp: f32, top_k: usize,
                rng: &mut u64, cand_id: &mut Vec<usize>,
                cand_val: &mut Vec<f32>,
                top_id: &mut [usize; 5], top_val: &mut [f32; 5],
                want_top5: bool)
    -> usize {
    assert!(want_top5 || temp > 0.0);""")

src = sub(src,
"""    let mut i = 0;
    while i < logits.len() {
        if mask[i] != 0 && logits[i] > top_val[4]
        {""",
"""    let mut i = 0;
    while want_top5 && i < logits.len() {
        if mask[i] != 0 && logits[i] > top_val[4]
        {""")

# ---- main: usage, flags ----
src = sub(src,
"""        eprintln!("usage: engine_v2 <file.gguf> [--prompt TEXT] \\
                   [--system TEXT|--no-system] [--date TEXT] [--raw] \\
                   [--think] [--ids CSV] [--gen N] [--temp F] \\
                   [--top-k N] [--seed N] \\
                   [--prefill repack|orig-drop] [prompt_csv] [gen]");""",
"""        eprintln!("usage: engine_v5 <file.gguf> [--prompt TEXT] \\
                   [--system TEXT|--no-system] [--date TEXT] [--raw] \\
                   [--think] [--ids CSV] [--gen N] [--temp F] \\
                   [--top-k N] [--seed N] \\
                   [--prefill repack|orig-drop] \\
                   [--attn simd|w|exact] [--debug] [prompt_csv] [gen]");""")

src = sub(src,
"    let mut orig_drop = false;",
"""    let mut orig_drop = false;
    let mut attn_mode: usize = 0; // 0 simd, 1 w (exact dot), 2 exact
    let mut debug = false; // top5 + checksum in the timed loop""")

src = sub(src,
"""            || arg == "--top-k" || arg == "--seed"
            || arg == "--prefill"
""",
"""            || arg == "--top-k" || arg == "--seed"
            || arg == "--prefill" || arg == "--attn"
""")

src = sub(src,
"""            } else if val == "repack" {
                orig_drop = false;""",
"""            } else if arg == "--attn" {
                if val == "simd" {
                    attn_mode = 0;
                } else if val == "w" {
                    attn_mode = 1;
                } else if val == "exact" {
                    attn_mode = 2;
                } else {
                    fail(format!("bad --attn \\"{}\\" (simd|w|exact)",
                                 val));
                }
            } else if val == "repack" {
                orig_drop = false;""")

src = sub(src,
"""        } else if arg == "--think" {
            think = true;""",
"""        } else if arg == "--think" {
            think = true;
        } else if arg == "--debug" {
            debug = true;""")

src = sub(src,
"""    println!("prompt source={} prompt_len={} gen_count={} temp={:.3} \\
              top_k={} seed={} prefill_mode={}",
             prompt_source, prompt.len(), gen_count, temp, top_k, seed,
             if orig_drop { "orig-drop" } else { "repack" });""",
"""    println!("prompt source={} prompt_len={} gen_count={} temp={:.3} \\
              top_k={} seed={} prefill_mode={} attn={} debug={}",
             prompt_source, prompt.len(), gen_count, temp, top_k, seed,
             if orig_drop { "orig-drop" } else { "repack" },
             if attn_mode == 0 { "simd" }
             else if attn_mode == 1 { "w" } else { "exact" },
             debug);""")

# ---- RoPE table after attn_scale ----
src = sub(src,
"""    let group = nq / nkv;
    let attn_scale = 1.0 / (d as f32).sqrt();""",
"""    let group = nq / nkv;
    let attn_scale = 1.0 / (d as f32).sqrt();

    // v5: RoPE cos/sin tables [cap][d/2] built with the original
    // powf/cos/sin formula (bit-identical values).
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
    println!("v5 attn={} debug={} rope_table_bytes={}",
             if attn_mode == 0 { "simd" }
             else if attn_mode == 1 { "w" } else { "exact" },
             debug, cap * half * 8);""")

# ---- mask bias + drop scratch ----
src = sub(src,
"    let mut scratch = vec![0.0f32; d];\n", "")

src = sub(src,
"    let mask = build_mask(&tok.enc.kind, vocab, stop_a, stop_b);",
"""    let mask = build_mask(&tok.enc.kind, vocab, stop_a, stop_b);
    // f32 bias for masked SIMD argmax: 0 generatable, -1e30 masked.
    let mut mask_bias = vec![0.0f32; vocab];
    let mut mbi = 0;
    while mbi < vocab {
        if mask[mbi] == 0 {
            mask_bias[mbi] = -1.0e30;
        }
        mbi += 1;
    }""")

# ---- prefill head-norm / RoPE table ----
src = sub(src,
"""                    head_norm_inplace(&mut q_c[t * nq * d..(t + 1) * nq * d],
                                      &lw.q_norm, nq, d, cfg.eps, &mut scratch);
                    head_norm_inplace(&mut k_c[t * nkv * d..(t + 1) * nkv * d],
                                      &lw.k_norm, nkv, d, cfg.eps, &mut scratch);
                    rope_inplace(&mut q_c[t * nq * d..(t + 1) * nq * d],
                                 pos_t, nq, d, cfg.theta);
                    rope_inplace(&mut k_c[t * nkv * d..(t + 1) * nkv * d],
                                 pos_t, nkv, d, cfg.theta); // v NOT roped""",
"""                    head_norm_fast(&mut q_c[t * nq * d..(t + 1) * nq * d],
                                   &lw.q_norm, nq, d, cfg.eps);
                    head_norm_fast(&mut k_c[t * nkv * d..(t + 1) * nkv * d],
                                   &lw.k_norm, nkv, d, cfg.eps);
                    rope_table_inplace(&mut q_c[t * nq * d..(t + 1) * nq * d],
                                       &rope_cos, &rope_sin, pos_t, nq, d);
                    rope_table_inplace(&mut k_c[t * nkv * d..(t + 1) * nkv * d],
                                       &rope_cos, &rope_sin, pos_t, nkv, d); // v NOT roped""")

# ---- prefill logits: no top5/checksum unless --debug ----
src = sub(src,
"""                let mut top_id = [0usize; 5];
                let mut top_val = [-1000000.0f32; 5];
                best = sample_token(&logits, &mask,
                                    temp, top_k, &mut rng,
                                    &mut cand_id, &mut cand_val,
                                    &mut top_id, &mut top_val);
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
"""                if temp <= 0.0 && !debug {
                    best = argmax_masked_simd(&logits, &mask_bias, vocab);
                } else {
                    let mut top_id = [0usize; 5];
                    let mut top_val = [-1000000.0f32; 5];
                    best = sample_token(&logits, &mask,
                                        temp, top_k, &mut rng,
                                        &mut cand_id, &mut cand_val,
                                        &mut top_id, &mut top_val, debug);
                    if debug {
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
                    }
                }""")

# ---- decode: fused attn norm+quantize ----
src = sub(src,
"""            rmsnorm_into(&x, &lw.attn_norm, &mut hn, h, cfg.eps);
            quantize_input(&hn, h, &mut acts, &mut qstats);""",
"""            rmsnorm_quant_fused(&x, &lw.attn_norm, &mut hn, h, cfg.eps,
                                &mut acts, &mut qstats);""")

# ---- decode head-norm / RoPE table ----
src = sub(src,
"""            head_norm_inplace(&mut q, &lw.q_norm, nq, d, cfg.eps,
                              &mut scratch);
            head_norm_inplace(&mut k, &lw.k_norm, nkv, d, cfg.eps,
                              &mut scratch);
            rope_inplace(&mut q, pos, nq, d, cfg.theta);
            rope_inplace(&mut k, pos, nkv, d, cfg.theta); // v NOT roped""",
"""            head_norm_fast(&mut q, &lw.q_norm, nq, d, cfg.eps);
            head_norm_fast(&mut k, &lw.k_norm, nkv, d, cfg.eps);
            rope_table_inplace(&mut q, &rope_cos, &rope_sin, pos, nq, d);
            rope_table_inplace(&mut k, &rope_cos, &rope_sin, pos, nkv, d); // v NOT roped""")

# ---- decode attention: SIMD unless --attn exact / d!=128 ----
src = sub(src,
"""            j = 0;
            while j < nq {
                let kv = j / group; // GQA contiguous grouping
                let kbase = (li * nkv + kv) * cap * d;""",
"""            if attn_mode != 2 && d == 128 {
                attn_decode_simd(&q, &kcache, &vcache, &mut attn, li,
                                 nq, nkv, group, cap, pos, attn_scale,
                                 &mut scores, &mut probs, attn_mode == 1);
            } else {
            j = 0;
            while j < nq {
                let kv = j / group; // GQA contiguous grouping
                let kbase = (li * nkv + kv) * cap * d;""")

src = sub(src,
"""                j += 1;
            }

            matvec_rep(&store, &fb, lw.wo, &attn, &mut proj, &mut acts, &mut qstats);""",
"""                j += 1;
            }
            }

            matvec_rep(&store, &fb, lw.wo, &attn, &mut proj, &mut acts, &mut qstats);""")

# ---- decode: fused ffn norm+quantize ----
src = sub(src,
"""            rmsnorm_into(&x, &lw.ffn_norm, &mut hn, h, cfg.eps);
            quantize_input(&hn, h, &mut acts, &mut qstats);""",
"""            rmsnorm_quant_fused(&x, &lw.ffn_norm, &mut hn, h, cfg.eps,
                                &mut acts, &mut qstats);""")

# ---- decode logits: fused output norm+quantize, no top5 default ----
src = sub(src,
"""            rmsnorm_into(&x, &output_norm, &mut hn, h, cfg.eps);
            matvec_rep(&store, &fb, wout, &hn, &mut logits, &mut acts, &mut qstats);
            let mut top_id = [0usize; 5];
            let mut top_val = [-1000000.0f32; 5];
            best = sample_token(&logits, &mask,
                                temp, top_k, &mut rng,
                                &mut cand_id, &mut cand_val,
                                &mut top_id, &mut top_val);
            println!("top5 pos={} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4}",
                     pos, top_id[0], top_val[0],
                     top_id[1], top_val[1], top_id[2], top_val[2],
                     top_id[3], top_val[3], top_id[4], top_val[4]);
            let mut weighted: f64 = 0.0;
            let mut i = 0;
            while i < vocab {
                weighted += ((i + 1) as f64) * (logits[i] as f64);
                i += 1;
            }
            checksum += ((pos + 1) as f64) * weighted;""",
"""            rmsnorm_quant_fused(&x, &output_norm, &mut hn, h, cfg.eps,
                                &mut acts, &mut qstats);
            matvec_q_rep(&store, &fb, wout, &hn, &acts, &mut logits);
            if temp <= 0.0 && !debug {
                best = argmax_masked_simd(&logits, &mask_bias, vocab);
            } else {
                let mut top_id = [0usize; 5];
                let mut top_val = [-1000000.0f32; 5];
                best = sample_token(&logits, &mask,
                                    temp, top_k, &mut rng,
                                    &mut cand_id, &mut cand_val,
                                    &mut top_id, &mut top_val, debug);
                if debug {
                    println!("top5 pos={} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4}",
                             pos, top_id[0], top_val[0],
                             top_id[1], top_val[1], top_id[2], top_val[2],
                             top_id[3], top_val[3], top_id[4], top_val[4]);
                    let mut weighted: f64 = 0.0;
                    let mut i = 0;
                    while i < vocab {
                        weighted += ((i + 1) as f64) * (logits[i] as f64);
                        i += 1;
                    }
                    checksum += ((pos + 1) as f64) * weighted;
                }
            }""")

assert "rope_inplace(" not in src.replace("rope_table_inplace(", "")
assert "head_norm_inplace" not in src
assert "&mut scratch" not in src and "scratch: &mut" not in src
assert src.count("fn attn_decode_simd") == 1
assert src.count("attn_decode_simd(&q") == 1
assert src.count("rmsnorm_quant_fused(&x") == 3
assert src.count("argmax_masked_simd(&logits") == 2
open(os.path.join(HERE, "engine.rt"), "w").write(src)
print(f"engine.rt written: {len(src.splitlines())} lines")
