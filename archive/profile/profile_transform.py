#!/usr/bin/env python3
"""engine.rt (copied engine-repack) -> engine_profile.rt with per-phase timers.

Anchor-asserted exact replacements; arithmetic/order untouched except:
- matvec_rep/matvec call sites split into quantize_input + matvec_q_rep/
  matvec_q (exactly what those wrappers do) so quantize is timed apart
  from the matvec.
- quantize_repack returns (quant_ns, repack_acts_ns), timed per 256-block
  around quantize_block vs the ActsT transpose writes.
All other timers wrap existing call sites/segments in main.
Buckets (u128 ns in struct Prof, printed as `prof <phase> <name> ns=`):
  decode: embed, norm_rms, norm_head, quant, mv_qkv, mv_wo, mv_gateup
          (all Q4_K r64-nib), mv_down, mv_logits (Q6_K r32-i8), rope,
          attn (incl KV-cache write), silu, resid, sampler (top5 scan),
          checksum (weighted logits sum), io (top5 println)
  prefill: embed, norm_rms (chunk-wide, incl pad lanes), norm_head, rope,
          quant, repack_acts (ActsT transpose), matmat_q4 (tlane4),
          matmat_q6 (tlane, ffn_down), transpose_out (transpose_rt +
          residual scatter-add of out_c), attn (incl KV write), silu,
          logits_mv (ORIGINAL int-simd Q6 matvec, not repacked),
          sampler, checksum, io
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "engine.rt")).read()

def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, f"anchor count {n} != {count} for: {old[:120]!r}"
    src = src.replace(old, new)

def wrap(old, bucket, count=1, indent="            "):
    rep(old, f"{indent}let pt = Instant::now();\n{old}\n"
             f"{indent}prof.{bucket} += pt.elapsed().as_nanos();", count)

# ---- Prof struct + init + print ----
FIELDS = ["d_embed","d_norm_rms","d_norm_head","d_quant","d_mv_qkv","d_mv_wo",
          "d_mv_gateup","d_mv_down","d_mv_logits","d_rope","d_attn","d_silu",
          "d_resid","d_sampler","d_checksum","d_io",
          "p_embed","p_norm_rms","p_norm_head","p_rope","p_quant",
          "p_repack_acts","p_matmat_q4","p_matmat_q6","p_transpose_out",
          "p_attn","p_silu","p_logits_mv","p_sampler","p_checksum","p_io"]
struct = "struct Prof {\n" + "".join(f"    {f}: u128,\n" for f in FIELDS) + "}\n\nfn main() {"
rep("fn main() {", struct)
init = "    let mut prof = Prof {\n" + "".join(
    f"        {f}: 0,\n" for f in FIELDS) + "    };\n"
rep("    let mut qstats = QuantStats { ns: 0, calls: 0, blocks: 0 };",
    "    let mut qstats = QuantStats { ns: 0, calls: 0, blocks: 0 };\n" + init)
prints = "".join(
    f'    println!("prof {f[0]} {f[2:]} ns={{}}", prof.{f});\n' for f in FIELDS)
rep('    println!("done gen={}", generated.len());',
    prints + '    println!("done gen={}", generated.len());')

# ---- quantize_repack: split quant vs ActsT transpose, return both ----
rep("""fn quantize_repack(x: &[f32], n: usize, t_count: usize, cols: usize,
                   at: &mut ActsT, stats: &mut QuantStats) {""",
    """fn quantize_repack(x: &[f32], n: usize, t_count: usize, cols: usize,
                   at: &mut ActsT, stats: &mut QuantStats) -> (u128, u128) {""")
rep("""    let t0 = Instant::now();
    let mut tmp = q8k_zero();""",
    """    let t0 = Instant::now();
    let mut prof_q: u128 = 0;
    let mut prof_r: u128 = 0;
    let mut tmp = q8k_zero();""")
rep("""            if t < n {
                quantize_block(&x[t * cols + b * 256..t * cols + (b + 1) * 256],
                               &mut tmp);
            } else {
                tmp = q8k_zero();
            }
            at.d[b * t_count + t] = tmp.d;""",
    """            let tq = Instant::now();
            if t < n {
                quantize_block(&x[t * cols + b * 256..t * cols + (b + 1) * 256],
                               &mut tmp);
            } else {
                tmp = q8k_zero();
            }
            prof_q += tq.elapsed().as_nanos();
            let tr = Instant::now();
            at.d[b * t_count + t] = tmp.d;""")
rep("""            let mut i = 0;
            while i < 256 {
                at.qs[(b * 256 + i) * t_count + t] = tmp.qs[i];
                i += 1;
            }
            b += 1;""",
    """            let mut i = 0;
            while i < 256 {
                at.qs[(b * 256 + i) * t_count + t] = tmp.qs[i];
                i += 1;
            }
            prof_r += tr.elapsed().as_nanos();
            b += 1;""")
rep("""    stats.ns += t0.elapsed().as_nanos();
    stats.calls += n;
    stats.blocks += n * blocks;
}""",
    """    stats.ns += t0.elapsed().as_nanos();
    stats.calls += n;
    stats.blocks += n * blocks;
    (prof_q, prof_r)
}""")
for call, cnt in [
    ("                quantize_repack(&hn_c, n, chunk_t, h, &mut at, &mut qstats);", 2),
    ("                quantize_repack(&attn_c, n, chunk_t, nq * d, &mut at, &mut qstats);", 1),
    ("                quantize_repack(&act_c, n, chunk_t, ffn, &mut at, &mut qstats);", 1),
]:
    rep(call, "                let (pq, pr) = " + call.strip() +
        "\n                prof.p_quant += pq;\n                prof.p_repack_acts += pr;", cnt)

# ---- prefill segments (16-space layer indent) ----
I16 = "                "
wrap("""            t = 0;
            while t < n {
                let tok_c = prompt[chunk_start + t];
                if tok_c >= vocab {
                    fail(format!("token {} >= vocab {}", tok_c, vocab));
                }
                embed_row(arena, emb, tok_c, &mut xc[t * h..(t + 1) * h]);
                t += 1;
            }""", "p_embed", indent="            ")
for norm in ("attn_norm", "ffn_norm"):
    wrap(f"""                t = 0;
                while t < chunk_t {{
                    rmsnorm_into(arena, &xc[t * h..(t + 1) * h], lw.{norm},
                                 &mut hn_c[t * h..(t + 1) * h], h, cfg.eps);
                    t += 1;
                }}""", "p_norm_rms", indent=I16)
for w in ("wq", "wk", "wv", "wo", "wgate", "wup"):
    wrap(f"                matmat_q(arena, lw.{w}, &at, chunk_t, &mut out_c);",
         "p_matmat_q4", indent=I16)
wrap("                matmat_q(arena, lw.wdown, &at, chunk_t, &mut out_c);",
     "p_matmat_q6", indent=I16)
for dst, rows in (("q_c", "nq * d"), ("k_c", "nkv * d"), ("v_c", "nkv * d"),
                  ("gate_c", "ffn"), ("act_c", "ffn")):
    wrap(f"                transpose_rt(&out_c, &mut {dst}, {rows}, chunk_t, n);",
         "p_transpose_out", indent=I16)
# residual scatter-adds of out_c (wo: `let mut i`, down: `i = 0`)
for decl in ("let mut i = 0;", "i = 0;"):
    wrap(f"""                {decl}
                while i < h {{
                    t = 0;
                    while t < n {{
                        xc[t * h + i] += out_c[i * chunk_t + t];
                        t += 1;
                    }}
                    i += 1;
                }}""", "p_transpose_out", indent=I16)
# per-token head-norm / rope / KV+attention inside prefill t loop
rep("                    head_norm_inplace(arena, &mut q_c[t * nq * d..(t + 1) * nq * d],",
    "                    let pt = Instant::now();\n"
    "                    head_norm_inplace(arena, &mut q_c[t * nq * d..(t + 1) * nq * d],")
rep("""                    head_norm_inplace(arena, &mut k_c[t * nkv * d..(t + 1) * nkv * d],
                                      lw.k_norm, nkv, d, cfg.eps, &mut scratch);
                    rope_inplace(&mut q_c[t * nq * d..(t + 1) * nq * d],""",
    """                    head_norm_inplace(arena, &mut k_c[t * nkv * d..(t + 1) * nkv * d],
                                      lw.k_norm, nkv, d, cfg.eps, &mut scratch);
                    prof.p_norm_head += pt.elapsed().as_nanos();
                    let pt = Instant::now();
                    rope_inplace(&mut q_c[t * nq * d..(t + 1) * nq * d],""")
rep("""                    rope_inplace(&mut k_c[t * nkv * d..(t + 1) * nkv * d],
                                 pos_t, nkv, d, cfg.theta); // v NOT roped
                    let mut j = 0;""",
    """                    rope_inplace(&mut k_c[t * nkv * d..(t + 1) * nkv * d],
                                 pos_t, nkv, d, cfg.theta); // v NOT roped
                    prof.p_rope += pt.elapsed().as_nanos();
                    let pt = Instant::now();
                    let mut j = 0;""")
rep("""                        j += 1;
                    }
                    t += 1;
                }
                let (pq, pr) = quantize_repack(&attn_c,""",
    """                        j += 1;
                    }
                    prof.p_attn += pt.elapsed().as_nanos();
                    t += 1;
                }
                let (pq, pr) = quantize_repack(&attn_c,""")
wrap("""                t = 0;
                while t < n {
                    i = 0;
                    while i < ffn {
                        let g = gate_c[t * ffn + i];
                        act_c[t * ffn + i] =
                            (g / (1.0 + (-g).exp())) * act_c[t * ffn + i];
                        i += 1;
                    }
                    t += 1;
                }""", "p_silu", indent=I16)
# prefill logits (last chunk): norm, quant+orig matvec, top5, io, checksum
wrap("                rmsnorm_into(arena, &x, output_norm, &mut hn, h, cfg.eps);",
     "p_norm_rms", indent=I16)
rep("                matvec(arena, wout, &hn, &mut logits, &mut acts, &mut qstats);",
    """                let pt = Instant::now();
                quantize_input(&hn, wout.cols, &mut acts, &mut qstats);
                prof.p_quant += pt.elapsed().as_nanos();
                let pt = Instant::now();
                matvec_q(arena, wout, &hn, &acts, &mut logits);
                prof.p_logits_mv += pt.elapsed().as_nanos();""")
wrap("""                let mut top_id = [0usize; 5];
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
                best = top_id[0];""", "p_sampler", indent=I16)
rep("""                println!("top5 pos={} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4}",
                         prompt.len() - 1,""",
    """                let pt = Instant::now();
                println!("top5 pos={} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4}",
                         prompt.len() - 1,""")
rep("""                         top_id[3], top_val[3], top_id[4], top_val[4]);
                let mut weighted: f64 = 0.0;""",
    """                         top_id[3], top_val[3], top_id[4], top_val[4]);
                prof.p_io += pt.elapsed().as_nanos();
                let pt = Instant::now();
                let mut weighted: f64 = 0.0;""")
rep("                checksum += (prompt.len() as f64) * weighted;",
    "                checksum += (prompt.len() as f64) * weighted;\n"
    "                prof.p_checksum += pt.elapsed().as_nanos();")

# ---- decode segments (12-space layer indent) ----
I12 = "            "
wrap("        embed_row(arena, emb, tok, &mut x);", "d_embed", indent="        ")
wrap("            rmsnorm_into(arena, &x, lw.attn_norm, &mut hn, h, cfg.eps);",
     "d_norm_rms", indent=I12)
wrap("            rmsnorm_into(arena, &x, lw.ffn_norm, &mut hn, h, cfg.eps);",
     "d_norm_rms", indent=I12)
rep("""        if need_logits {
            rmsnorm_into(arena, &x, output_norm, &mut hn, h, cfg.eps);""",
    """        if need_logits {
            let pt = Instant::now();
            rmsnorm_into(arena, &x, output_norm, &mut hn, h, cfg.eps);
            prof.d_norm_rms += pt.elapsed().as_nanos();""")
wrap("            quantize_input(&hn, h, &mut acts, &mut qstats);",
     "d_quant", count=2, indent=I12)
wrap("""            matvec_q_rep(arena, &store, lw.wq, &hn, &acts, &mut q);
            matvec_q_rep(arena, &store, lw.wk, &hn, &acts, &mut k);
            matvec_q_rep(arena, &store, lw.wv, &hn, &acts, &mut v);""",
     "d_mv_qkv", indent=I12)
wrap("""            head_norm_inplace(arena, &mut q, lw.q_norm, nq, d, cfg.eps,
                              &mut scratch);
            head_norm_inplace(arena, &mut k, lw.k_norm, nkv, d, cfg.eps,
                              &mut scratch);""", "d_norm_head", indent=I12)
wrap("""            rope_inplace(&mut q, pos, nq, d, cfg.theta);
            rope_inplace(&mut k, pos, nkv, d, cfg.theta); // v NOT roped""",
     "d_rope", indent=I12)
# KV write + attention: timer start before KV loop, stop before wo matvec
rep("""            let mut j = 0;
            while j < nkv {
                let base = ((li * nkv + j) * cap + pos) * d;""",
    """            let pt = Instant::now();
            let mut j = 0;
            while j < nkv {
                let base = ((li * nkv + j) * cap + pos) * d;""")
def split_matvec_rep(old, x, cols, w, y, bucket):
    rep(old, f"""            let pt = Instant::now();
            quantize_input({x}, {cols}, &mut acts, &mut qstats);
            prof.d_quant += pt.elapsed().as_nanos();
            let pt = Instant::now();
            matvec_q_rep(arena, &store, {w}, {x}, &acts, {y});
            prof.{bucket} += pt.elapsed().as_nanos();""")
rep("            matvec_rep(arena, &store, lw.wo, &attn, &mut proj, &mut acts, &mut qstats);",
    "            prof.d_attn += pt.elapsed().as_nanos();\n"
    "            matvec_rep(arena, &store, lw.wo, &attn, &mut proj, &mut acts, &mut qstats);")
split_matvec_rep(
    "            matvec_rep(arena, &store, lw.wo, &attn, &mut proj, &mut acts, &mut qstats);",
    "&attn", "lw.wo.cols", "lw.wo", "&mut proj", "d_mv_wo")
wrap("""            let mut i = 0;
            while i < h {
                x[i] += proj[i];
                i += 1;
            }""", "d_resid", count=1, indent=I12)
wrap("""            matvec_q_rep(arena, &store, lw.wgate, &hn, &acts, &mut gate);
            matvec_q_rep(arena, &store, lw.wup, &hn, &acts, &mut up);""",
     "d_mv_gateup", indent=I12)
wrap("""            i = 0;
            while i < ffn {
                act[i] = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
                i += 1;
            }""", "d_silu", indent=I12)
split_matvec_rep(
    "            matvec_rep(arena, &store, lw.wdown, &act, &mut proj, &mut acts, &mut qstats);",
    "&act", "lw.wdown.cols", "lw.wdown", "&mut proj", "d_mv_down")
wrap("""            i = 0;
            while i < h {
                x[i] += proj[i];
                i += 1;
            }""", "d_resid", count=1, indent=I12)
split_matvec_rep(
    "            matvec_rep(arena, &store, wout, &hn, &mut logits, &mut acts, &mut qstats);",
    "&hn", "wout.cols", "wout", "&mut logits", "d_mv_logits")
wrap("""            let mut top_id = [0usize; 5];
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
            best = top_id[0];""", "d_sampler", indent=I12)
rep("""            println!("top5 pos={} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4}",
                     pos,""",
    """            let pt = Instant::now();
            println!("top5 pos={} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4} {}:{:.4}",
                     pos,""")
rep("""                     top_id[4], top_val[4]);
            let mut weighted: f64 = 0.0;""",
    """                     top_id[4], top_val[4]);
            prof.d_io += pt.elapsed().as_nanos();
            let pt = Instant::now();
            let mut weighted: f64 = 0.0;""")
rep("            checksum += ((pos + 1) as f64) * weighted;",
    "            checksum += ((pos + 1) as f64) * weighted;\n"
    "            prof.d_checksum += pt.elapsed().as_nanos();")

open(os.path.join(HERE, "engine_profile.rt"), "w").write(src)
print(f"engine_profile.rt written, {len(src.splitlines())} lines, "
      f"{len(FIELDS)} buckets")
