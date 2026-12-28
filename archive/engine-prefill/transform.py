#!/usr/bin/env python3
"""Derive engine-prefill/engine.rt from ../engine-intdot/engine.rt.

- tlane matmat kernels extracted verbatim from
  ../perf-prefill/prefill_body.rt (q4k_block_sm_tlane ..
  matmat_tlane4_q4), only q4k_scale_min -> scale_min (engine name).
- New: ActsT reused buffers, quantize+repack, transpose, dispatch
  (Q4_K rows%4==0 -> tlane4, Q4_K else tlane, Q6_K -> tlane).
- Main: chunked batched prefill (chunk 32, tail padded with zero
  activations) inserted before the unchanged per-token loop, which
  then runs decode only (pos/tok/generated preset from prefill).
  Shapes with cols%256!=0 (synthetic) skip batching entirely and
  run the original prefill-as-decode loop.
Anchor-asserted; run via build.sh.
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "..", "engine-intdot", "engine.rt")).read()
body = open(os.path.join(HERE, "..", "perf-prefill", "prefill_body.rt")).read()

def sub(s, old, new, n=1):
    assert s.count(old) == n, f"anchor count {s.count(old)} != {n}: {old[:80]!r}"
    return s.replace(old, new)

# ---- header comment ----
src = sub(src,
"""// Engine-intdot: engine-real with integer SIMD matvec, unproved build.""",
"""// Engine-prefill: engine-intdot + chunked batched prefill, unproved.
// Prefill: chunk T=32 (tail zero-padded), per layer batched
// QKV/gate/up/down + attn_output matmat (perf-prefill tlane4 Q4_K /
// tlane Q6_K, bit-identical f32 vs matvec), norms/RoPE/attention
// per token over KV (causal), logits last prompt token only.
// Decode: unchanged engine-intdot per-token loop.
// Engine-intdot: engine-real with integer SIMD matvec, unproved build.""")

# ---- kernels ----
start = body.index("/// Exact (S[t], M[t]) for one Q4_K block")
end = body.index("fn matmat_tlane4_q6")
kernels = body[start:end].replace("q4k_scale_min", "scale_min")
assert "q4k_scale_min" not in kernels
for name in ["q4k_block_sm_tlane", "q6k_block_t_tlane", "matmat_tlane_q4",
             "matmat_tlane_q6", "matmat_tlane4_q4"]:
    assert f"fn {name}" in kernels, name

glue = r'''
// ---------- batched prefill matmat (perf-prefill tlane) ----------
// Kernels below extracted verbatim from ../perf-prefill/prefill_body.rt
// by transform.py (only q4k_scale_min -> scale_min): SIMD lanes are
// tokens (T=32), activations repacked column-major qs[col*T+t],
// out[row*T+t], f32 epilogue per column-block in matvec order, so
// bit-identical to the per-token intdot path. Q4_K tlane4 (R=4 row
// tile, rows%4==0), Q6_K tlane R=1 (tlane4-Q6 codegen cliff there).

/// Transposed activations for tlane: qs[col*T+t],
/// bsums[(block*16+j)*T+t], d[block*T+t]. Allocated once at the
/// widest input, reused every matmat.
struct ActsT {
    qs: Vec<i8>,
    bsums: Vec<i16>,
    d: Vec<f32>,
}

/// Quantize token-major x[t*cols..] for t<n (chunk T lanes, tail
/// lanes t>=n zeroed) and repack into ActsT. Timed into stats as
/// n per-token quantize calls (quant+repack combined).
fn quantize_repack(x: &[f32], n: usize, t_count: usize, cols: usize,
                   at: &mut ActsT, stats: &mut QuantStats) {
    assert!(cols % 256 == 0);
    let blocks = cols / 256;
    let t0 = Instant::now();
    let mut tmp = q8k_zero();
    let mut t = 0;
    while t < t_count {
        let mut b = 0;
        while b < blocks {
            if t < n {
                quantize_block(&x[t * cols + b * 256..t * cols + (b + 1) * 256],
                               &mut tmp);
            } else {
                tmp = q8k_zero();
            }
            at.d[b * t_count + t] = tmp.d;
            let mut j = 0;
            while j < 16 {
                at.bsums[(b * 16 + j) * t_count + t] = tmp.bsums[j];
                j += 1;
            }
            let mut i = 0;
            while i < 256 {
                at.qs[(b * 256 + i) * t_count + t] = tmp.qs[i];
                i += 1;
            }
            b += 1;
        }
        t += 1;
    }
    stats.ns += t0.elapsed().as_nanos();
    stats.calls += n;
    stats.blocks += n * blocks;
}

/// out[row*T+t] (matmat) -> dst[t*rows+row] for t<n (per-token layout
/// norms/RoPE/attention/SiLU consume).
fn transpose_rt(out: &[f32], dst: &mut [f32], rows: usize,
                t_count: usize, n: usize) {
    let mut t = 0;
    while t < n {
        let mut r = 0;
        while r < rows {
            dst[t * rows + r] = out[r * t_count + t];
            r += 1;
        }
        t += 1;
    }
}

/// Batched y[row*T+t] = W . x_t, x already in ActsT. Dispatch:
/// Q4_K rows%4==0 tlane4, Q4_K else tlane, Q6_K tlane.
fn matmat_q(arena: &[u8], w: Weight, at: &ActsT, t_count: usize,
            out: &mut [f32]) {
    assert!(w.cols % 256 == 0 && t_count % 32 == 0);
    assert!(out.len() >= w.rows * t_count);
    assert!(w.type_id == GGML_Q4_K || w.type_id == GGML_Q6_K);
    let data = &arena[w.off..];
    let out = &mut out[..w.rows * t_count];
    if w.type_id == GGML_Q4_K && w.rows % 4 == 0 {
        matmat_tlane4_q4(data, w.rows, w.cols, at, t_count, out);
    } else if w.type_id == GGML_Q4_K {
        matmat_tlane_q4(data, w.rows, w.cols, at, t_count, out);
    } else {
        matmat_tlane_q6(data, w.rows, w.cols, at, t_count, out);
    }
}

'''
anchor = "// ---------- forward pieces (runtime dims, from transformer-s1) ----------"
src = sub(src, anchor, glue + kernels + anchor)

# ---- main: batched prefill before the per-token loop ----
prefill = r'''
    // ---- Chunked batched prefill (chunk 32) ----
    // Hidden state token-major xc[t*h+i]; matmats batched over the
    // chunk, norms/RoPE/attention per token (same arithmetic order
    // as the per-token loop, so ids/checksum match engine-intdot).
    // Tail chunk padded to 32 with zero activations; pad lanes never
    // write KV and are never attended. Logits: last prompt token
    // only. Afterwards pos/tok/generated are preset so the loop
    // below runs decode only. cols%256!=0 shapes (synthetic) skip
    // batching and keep prefill-as-decode.
    let chunk_t: usize = 32;
    let can_batch = h % 256 == 0 && (nq * d) % 256 == 0 && ffn % 256 == 0;
    let mut skip_loop = false;
    if can_batch {
        let mut max_rows = h;
        if nq * d > max_rows { max_rows = nq * d; }
        if ffn > max_rows { max_rows = ffn; }
        let mut at = ActsT {
            qs: vec![0i8; max_cols * chunk_t],
            bsums: vec![0i16; (max_cols / 256 + 1) * 16 * chunk_t],
            d: vec![0.0f32; (max_cols / 256 + 1) * chunk_t],
        };
        let mut xc = vec![0.0f32; chunk_t * h];
        let mut hn_c = vec![0.0f32; chunk_t * h];
        let mut q_c = vec![0.0f32; chunk_t * nq * d];
        let mut k_c = vec![0.0f32; chunk_t * nkv * d];
        let mut v_c = vec![0.0f32; chunk_t * nkv * d];
        let mut attn_c = vec![0.0f32; chunk_t * nq * d];
        let mut gate_c = vec![0.0f32; chunk_t * ffn];
        let mut act_c = vec![0.0f32; chunk_t * ffn];
        let mut out_c = vec![0.0f32; max_rows * chunk_t];
        let mut chunk_start = 0usize;
        while chunk_start < prompt.len() {
            let t_chunk = Instant::now();
            let mut n = prompt.len() - chunk_start;
            if n > chunk_t { n = chunk_t; }
            let mut t = 0;
            while t < chunk_t * h { xc[t] = 0.0; t += 1; }
            t = 0;
            while t < n {
                let tok_c = prompt[chunk_start + t];
                if tok_c >= vocab {
                    fail(format!("token {} >= vocab {}", tok_c, vocab));
                }
                embed_row(arena, emb, tok_c, &mut xc[t * h..(t + 1) * h]);
                t += 1;
            }
            li = 0;
            while li < cfg.layers {
                let lw = &layers[li];
                t = 0;
                while t < chunk_t {
                    rmsnorm_into(arena, &xc[t * h..(t + 1) * h], lw.attn_norm,
                                 &mut hn_c[t * h..(t + 1) * h], h, cfg.eps);
                    t += 1;
                }
                quantize_repack(&hn_c, n, chunk_t, h, &mut at, &mut qstats);
                matmat_q(arena, lw.wq, &at, chunk_t, &mut out_c);
                transpose_rt(&out_c, &mut q_c, nq * d, chunk_t, n);
                matmat_q(arena, lw.wk, &at, chunk_t, &mut out_c);
                transpose_rt(&out_c, &mut k_c, nkv * d, chunk_t, n);
                matmat_q(arena, lw.wv, &at, chunk_t, &mut out_c);
                transpose_rt(&out_c, &mut v_c, nkv * d, chunk_t, n);
                t = 0;
                while t < n {
                    let pos_t = chunk_start + t;
                    head_norm_inplace(arena, &mut q_c[t * nq * d..(t + 1) * nq * d],
                                      lw.q_norm, nq, d, cfg.eps, &mut scratch);
                    head_norm_inplace(arena, &mut k_c[t * nkv * d..(t + 1) * nkv * d],
                                      lw.k_norm, nkv, d, cfg.eps, &mut scratch);
                    rope_inplace(&mut q_c[t * nq * d..(t + 1) * nq * d],
                                 pos_t, nq, d, cfg.theta);
                    rope_inplace(&mut k_c[t * nkv * d..(t + 1) * nkv * d],
                                 pos_t, nkv, d, cfg.theta); // v NOT roped
                    let mut j = 0;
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
                    j = 0;
                    while j < nq {
                        let kv = j / group; // GQA contiguous grouping
                        let kbase = (li * nkv + kv) * cap * d;
                        let mut mx = -1000000.0f32;
                        let mut s = 0;
                        while s <= pos_t { // causal, incl. earlier chunk tokens
                            let mut dot = 0.0f32;
                            let mut i = 0;
                            while i < d {
                                dot += q_c[t * nq * d + j * d + i]
                                    * kcache[kbase + s * d + i];
                                i += 1;
                            }
                            scores[s] = dot * attn_scale;
                            if scores[s] > mx { mx = scores[s]; }
                            s += 1;
                        }
                        let mut denom = 0.0f32;
                        s = 0;
                        while s <= pos_t {
                            probs[s] = (scores[s] - mx).exp();
                            denom += probs[s];
                            s += 1;
                        }
                        let mut i = 0;
                        while i < d {
                            attn_c[t * nq * d + j * d + i] = 0.0;
                            i += 1;
                        }
                        s = 0;
                        while s <= pos_t {
                            let ps = probs[s] / denom;
                            i = 0;
                            while i < d {
                                attn_c[t * nq * d + j * d + i] +=
                                    ps * vcache[kbase + s * d + i];
                                i += 1;
                            }
                            s += 1;
                        }
                        j += 1;
                    }
                    t += 1;
                }
                quantize_repack(&attn_c, n, chunk_t, nq * d, &mut at, &mut qstats);
                matmat_q(arena, lw.wo, &at, chunk_t, &mut out_c);
                let mut i = 0;
                while i < h {
                    t = 0;
                    while t < n {
                        xc[t * h + i] += out_c[i * chunk_t + t];
                        t += 1;
                    }
                    i += 1;
                }
                t = 0;
                while t < chunk_t {
                    rmsnorm_into(arena, &xc[t * h..(t + 1) * h], lw.ffn_norm,
                                 &mut hn_c[t * h..(t + 1) * h], h, cfg.eps);
                    t += 1;
                }
                quantize_repack(&hn_c, n, chunk_t, h, &mut at, &mut qstats);
                matmat_q(arena, lw.wgate, &at, chunk_t, &mut out_c);
                transpose_rt(&out_c, &mut gate_c, ffn, chunk_t, n);
                matmat_q(arena, lw.wup, &at, chunk_t, &mut out_c);
                transpose_rt(&out_c, &mut act_c, ffn, chunk_t, n);
                t = 0;
                while t < n {
                    i = 0;
                    while i < ffn {
                        let g = gate_c[t * ffn + i];
                        act_c[t * ffn + i] =
                            (g / (1.0 + (-g).exp())) * act_c[t * ffn + i];
                        i += 1;
                    }
                    t += 1;
                }
                quantize_repack(&act_c, n, chunk_t, ffn, &mut at, &mut qstats);
                matmat_q(arena, lw.wdown, &at, chunk_t, &mut out_c);
                i = 0;
                while i < h {
                    t = 0;
                    while t < n {
                        xc[t * h + i] += out_c[i * chunk_t + t];
                        t += 1;
                    }
                    i += 1;
                }
                li += 1;
            }
            let last_chunk = chunk_start + n >= prompt.len();
            let mut best = 0usize;
            if last_chunk {
                // Logits for the last prompt token only (same code as
                // the per-token loop's need_logits block).
                let mut i = 0;
                while i < h {
                    x[i] = xc[(n - 1) * h + i];
                    i += 1;
                }
                rmsnorm_into(arena, &x, output_norm, &mut hn, h, cfg.eps);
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
                checksum += (prompt.len() as f64) * weighted;
            }
            let chunk_ns = t_chunk.elapsed().as_nanos();
            prefill_ns += chunk_ns;
            println!("chunk pos={} n={} phase=prefill ms={:.1} next={}",
                     chunk_start, n, chunk_ns as f64 / 1.0e6,
                     if last_chunk { best as i64 } else { -1 });
            chunk_start += n;
            if last_chunk {
                generated.push(best);
                pos = prompt.len();
                tok = best;
                if cfg.eos == Some(best as u32) || generated.len() >= gen_count {
                    skip_loop = true;
                }
            }
        }
    }

'''
loop_anchor = """    // Prefill-as-decode + greedy: feed prompt, then feed each argmax
    // back until gen_count tokens or EOS (DESIGN S3/S7).
    while generated.len() < gen_count {"""
src = sub(src, loop_anchor, prefill + """    // Decode (or prefill-as-decode fallback): feed tok, then feed
    // each argmax back until gen_count tokens or EOS (DESIGN S3/S7).
    while !skip_loop && generated.len() < gen_count {""")

out = os.path.join(HERE, "engine.rt")
open(out, "w").write(src)
print(f"wrote {out} lines={src.count(chr(10))}")
