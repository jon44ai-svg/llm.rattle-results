#!/usr/bin/env python3
"""Derive engine_profile.rt from ../engine-v11/engine.rt (read-only).

Anchor-asserted: every replacement must match exactly once, in order.
Only changes: Prof bucket struct/init/print, Instant timers around
existing main() segments, decode matvec_rep(wo/down) split into
quantize_input + matvec_q_rep (exactly matvec_rep's body) so quantize
times apart from matvec, and a qstats snapshot after prefill (decode
quantize subset = qstats.ns - snapshot; quantize_block-only time
inside rmsnorm_quant_fused + quantize_input wo/down).
No arithmetic, order, or layout changes => ids must be bit-identical.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v11", "engine.rt")
DST = os.path.join(HERE, "engine_profile.rt")

P = ["zero", "embed", "norm_attn", "quant_qkv", "mm_q", "mm_k", "mm_v",
     "transpose", "qk_norm_rope_kv", "attn", "quant_wo", "mm_wo",
     "resid", "norm_ffn", "quant_gateup", "mm_gate", "mm_up", "silu",
     "quant_down", "mm_down", "final_logits", "sample"]
D = ["embed", "norm_quant_attn", "mv_q", "mv_k", "mv_v", "head_norm",
     "rope", "kv_write", "attn", "quant_wo", "mv_wo", "resid",
     "norm_quant_ffn", "mv_gate", "mv_up", "silu", "quant_down",
     "mv_down", "final_norm_quant", "mv_logits", "sample"]


def prof_struct():
    fields = "".join(f"    p_{n}: u128,\n" for n in P)
    fields += "".join(f"    d_{n}: u128,\n" for n in D)
    init = ", ".join([f"p_{n}: 0" for n in P] + [f"d_{n}: 0" for n in D])
    return (f"struct Prof {{\n{fields}}}\n\n"
            f"fn prof_zero() -> Prof {{\n    Prof {{ {init} }}\n}}\n\n")


def prof_print():
    out = []
    for n in P:
        out.append(f'    println!("prof p {n} ns={{}}", prof.p_{n});')
    for n in D:
        out.append(f'    println!("prof d {n} ns={{}}", prof.d_{n});')
    out.append('    println!("prof meta quant_prefill_ns={} '
               'quant_decode_ns={} prefill_ns={} decode_ns={}",')
    out.append("             prof_quant_prefill_ns,")
    out.append("             qstats.ns - prof_quant_prefill_ns,")
    out.append("             prefill_ns, decode_ns);")
    return "\n".join(out) + "\n"


def T(bucket, indent):
    """Timer start line."""
    return f"{indent}let tp = Instant::now();\n"


def E(bucket, indent):
    """Timer end line accumulating into prof.<bucket>."""
    return f"{indent}prof.{bucket} += tp.elapsed().as_nanos();\n"


R = []  # (old, new)

# --- Prof struct before main, init next to qstats ---
R.append(("fn main() {", prof_struct() + "fn main() {"))
R.append(("    let mut qstats = QuantStats { ns: 0, calls: 0, blocks: 0 };",
          "    let mut qstats = QuantStats { ns: 0, calls: 0, blocks: 0 };\n"
          "    let mut prof = prof_zero();"))

# --- Prefill: zero + embed ---
old = """            let mut t = 0;
            while t < t_count * h { xc[t] = 0.0; t += 1; }
            t = 0;"""
new = (T("p_zero", "            ") + old.split("\n")[0] + "\n"
       + old.split("\n")[1] + "\n" + E("p_zero", "            ")
       + T("p_embed", "            ") + "            t = 0;")
R.append((old, new))
old = """                          &mut xc[t * h..(t + 1) * h]);
                t += 1;
            }
            li = 0;"""
new = """                          &mut xc[t * h..(t + 1) * h]);
                t += 1;
            }
""" + E("p_embed", "            ") + "            li = 0;"
R.append((old, new))

# --- Prefill per layer: norm_attn, quant_qkv, mm q/k/v + transposes ---
I = "                "
old = f"""{I}t = 0;
{I}while t < n {{
{I}    rmsnorm_into(&xc[t * h..(t + 1) * h], &lw.attn_norm,
{I}                 &mut hn_c[t * h..(t + 1) * h], h, cfg.eps);
{I}    t += 1;
{I}}}
{I}quantize_repack(&hn_c, n, t_count, h, &mut at, &mut qstats);
{I}matmat_any(arena_opt, &store, &fb, lw.wq, &at, t_count, &mut out_c);
{I}transpose_rt(&out_c, &mut q_c, nq * d, t_count, n);
{I}matmat_any(arena_opt, &store, &fb, lw.wk, &at, t_count, &mut out_c);
{I}transpose_rt(&out_c, &mut k_c, nkv * d, t_count, n);
{I}matmat_any(arena_opt, &store, &fb, lw.wv, &at, t_count, &mut out_c);
{I}transpose_rt(&out_c, &mut v_c, nkv * d, t_count, n);"""
new = (T("p_norm_attn", I) + f"""{I}t = 0;
{I}while t < n {{
{I}    rmsnorm_into(&xc[t * h..(t + 1) * h], &lw.attn_norm,
{I}                 &mut hn_c[t * h..(t + 1) * h], h, cfg.eps);
{I}    t += 1;
{I}}}
""" + E("p_norm_attn", I) + T("p_quant_qkv", I)
       + f"{I}quantize_repack(&hn_c, n, t_count, h, &mut at, &mut qstats);\n"
       + E("p_quant_qkv", I) + T("p_mm_q", I)
       + f"{I}matmat_any(arena_opt, &store, &fb, lw.wq, &at, t_count, &mut out_c);\n"
       + E("p_mm_q", I) + T("p_transpose", I)
       + f"{I}transpose_rt(&out_c, &mut q_c, nq * d, t_count, n);\n"
       + E("p_transpose", I) + T("p_mm_k", I)
       + f"{I}matmat_any(arena_opt, &store, &fb, lw.wk, &at, t_count, &mut out_c);\n"
       + E("p_mm_k", I) + T("p_transpose", I)
       + f"{I}transpose_rt(&out_c, &mut k_c, nkv * d, t_count, n);\n"
       + E("p_transpose", I) + T("p_mm_v", I)
       + f"{I}matmat_any(arena_opt, &store, &fb, lw.wv, &at, t_count, &mut out_c);\n"
       + E("p_mm_v", I) + T("p_transpose", I)
       + f"{I}transpose_rt(&out_c, &mut v_c, nkv * d, t_count, n);\n"
       + E("p_transpose", I).rstrip("\n"))
R.append((old, new))

# --- Prefill: qk head-norm + rope + KV write loop, then attention ---
old = f"""{I}t = 0;
{I}while t < n {{
{I}    let pos_t = chunk_start + t;
{I}    head_norm_fast(&mut q_c[t * nq * d..(t + 1) * nq * d],"""
new = T("p_qk_norm_rope_kv", I) + old
R.append((old, new))
old = f"{I}// v6: attention phase over the filled chunk KV.\n{I}if attn_mode != 2 && d == 128 {{"
new = (E("p_qk_norm_rope_kv", I)
       + f"{I}// v6: attention phase over the filled chunk KV.\n"
       + T("p_attn", I) + f"{I}if attn_mode != 2 && d == 128 {{")
R.append((old, new))

# --- Prefill: quant_wo, mm_wo, resid (attn timer ends here) ---
old = f"""{I}quantize_repack(&attn_c, n, t_count, nq * d, &mut at, &mut qstats);
{I}matmat_any(arena_opt, &store, &fb, lw.wo, &at, t_count, &mut out_c);
{I}let mut i = 0;
{I}while i < h {{
{I}    t = 0;
{I}    while t < n {{
{I}        xc[t * h + i] += out_c[i * t_count + t];
{I}        t += 1;
{I}    }}
{I}    i += 1;
{I}}}"""
new = (E("p_attn", I) + T("p_quant_wo", I)
       + f"{I}quantize_repack(&attn_c, n, t_count, nq * d, &mut at, &mut qstats);\n"
       + E("p_quant_wo", I) + T("p_mm_wo", I)
       + f"{I}matmat_any(arena_opt, &store, &fb, lw.wo, &at, t_count, &mut out_c);\n"
       + E("p_mm_wo", I) + T("p_resid", I)
       + f"""{I}let mut i = 0;
{I}while i < h {{
{I}    t = 0;
{I}    while t < n {{
{I}        xc[t * h + i] += out_c[i * t_count + t];
{I}        t += 1;
{I}    }}
{I}    i += 1;
{I}}}
""" + E("p_resid", I).rstrip("\n"))
R.append((old, new))

# --- Prefill: norm_ffn, quant_gateup, mm gate/up + transposes ---
old = f"""{I}t = 0;
{I}while t < n {{
{I}    rmsnorm_into(&xc[t * h..(t + 1) * h], &lw.ffn_norm,
{I}                 &mut hn_c[t * h..(t + 1) * h], h, cfg.eps);
{I}    t += 1;
{I}}}
{I}quantize_repack(&hn_c, n, t_count, h, &mut at, &mut qstats);
{I}matmat_any(arena_opt, &store, &fb, lw.wgate, &at, t_count, &mut out_c);
{I}transpose_rt(&out_c, &mut gate_c, ffn, t_count, n);
{I}matmat_any(arena_opt, &store, &fb, lw.wup, &at, t_count, &mut out_c);
{I}transpose_rt(&out_c, &mut act_c, ffn, t_count, n);"""
new = (T("p_norm_ffn", I) + f"""{I}t = 0;
{I}while t < n {{
{I}    rmsnorm_into(&xc[t * h..(t + 1) * h], &lw.ffn_norm,
{I}                 &mut hn_c[t * h..(t + 1) * h], h, cfg.eps);
{I}    t += 1;
{I}}}
""" + E("p_norm_ffn", I) + T("p_quant_gateup", I)
       + f"{I}quantize_repack(&hn_c, n, t_count, h, &mut at, &mut qstats);\n"
       + E("p_quant_gateup", I) + T("p_mm_gate", I)
       + f"{I}matmat_any(arena_opt, &store, &fb, lw.wgate, &at, t_count, &mut out_c);\n"
       + E("p_mm_gate", I) + T("p_transpose", I)
       + f"{I}transpose_rt(&out_c, &mut gate_c, ffn, t_count, n);\n"
       + E("p_transpose", I) + T("p_mm_up", I)
       + f"{I}matmat_any(arena_opt, &store, &fb, lw.wup, &at, t_count, &mut out_c);\n"
       + E("p_mm_up", I) + T("p_transpose", I)
       + f"{I}transpose_rt(&out_c, &mut act_c, ffn, t_count, n);\n"
       + E("p_transpose", I).rstrip("\n"))
R.append((old, new))

# --- Prefill: silu, quant_down, mm_down, resid ---
old = f"""{I}t = 0;
{I}while t < n {{
{I}    i = 0;
{I}    while i < ffn {{
{I}        let g = gate_c[t * ffn + i];
{I}        act_c[t * ffn + i] =
{I}            (g / (1.0 + (-g).exp())) * act_c[t * ffn + i];
{I}        i += 1;
{I}    }}
{I}    t += 1;
{I}}}
{I}quantize_repack(&act_c, n, t_count, ffn, &mut at, &mut qstats);
{I}matmat_any(arena_opt, &store, &fb, lw.wdown, &at, t_count, &mut out_c);
{I}i = 0;
{I}while i < h {{
{I}    t = 0;
{I}    while t < n {{
{I}        xc[t * h + i] += out_c[i * t_count + t];
{I}        t += 1;
{I}    }}
{I}    i += 1;
{I}}}"""
new = (T("p_silu", I) + f"""{I}t = 0;
{I}while t < n {{
{I}    i = 0;
{I}    while i < ffn {{
{I}        let g = gate_c[t * ffn + i];
{I}        act_c[t * ffn + i] =
{I}            (g / (1.0 + (-g).exp())) * act_c[t * ffn + i];
{I}        i += 1;
{I}    }}
{I}    t += 1;
{I}}}
""" + E("p_silu", I) + T("p_quant_down", I)
       + f"{I}quantize_repack(&act_c, n, t_count, ffn, &mut at, &mut qstats);\n"
       + E("p_quant_down", I) + T("p_mm_down", I)
       + f"{I}matmat_any(arena_opt, &store, &fb, lw.wdown, &at, t_count, &mut out_c);\n"
       + E("p_mm_down", I) + T("p_resid", I)
       + f"""{I}i = 0;
{I}while i < h {{
{I}    t = 0;
{I}    while t < n {{
{I}        xc[t * h + i] += out_c[i * t_count + t];
{I}        t += 1;
{I}    }}
{I}    i += 1;
{I}}}
""" + E("p_resid", I).rstrip("\n"))
R.append((old, new))

# --- Prefill last chunk: final norm+logits, sample ---
J = "                "
old = f"""{J}let mut i = 0;
{J}while i < h {{
{J}    x[i] = xc[(n - 1) * h + i];"""
new = T("p_final_logits", J) + old
R.append((old, new))
old = f"""{J}                matvec_rep(&store, &fb, wout, &hn, &mut logits,
{J}                           &mut acts, &mut qstats);
{J}            }}
{J}            if temp <= 0.0 && !debug {{"""
# NOTE: actual indent is 16 for if-arena block; fix below if assert fires.
R.pop() if False else None
old = ("                    matvec_rep(&store, &fb, wout, &hn, &mut logits,\n"
       "                               &mut acts, &mut qstats);\n"
       "                }\n"
       "                if temp <= 0.0 && !debug {")
new = ("                    matvec_rep(&store, &fb, wout, &hn, &mut logits,\n"
       "                               &mut acts, &mut qstats);\n"
       "                }\n"
       + E("p_final_logits", J) + T("p_sample", J)
       + "                if temp <= 0.0 && !debug {")
R.append((old, new))
old = "                }\n            }\n            let chunk_ns = t_chunk.elapsed().as_nanos();"
new = ("                }\n" + E("p_sample", J)
       + "            }\n            let chunk_ns = t_chunk.elapsed().as_nanos();")
R.append((old, new))

# --- qstats snapshot after prefill ---
old = '    print_rss("after_prefill");'
new = old + "\n    let prof_quant_prefill_ns = qstats.ns;"
R.append((old, new))

# --- Decode: embed ---
old = "        embed_any(&store, &fb, emb, tok_id, &mut x);\n\n        li = 0;"
new = (T("d_embed", "        ")
       + "        embed_any(&store, &fb, emb, tok_id, &mut x);\n"
       + E("d_embed", "        ") + "\n        li = 0;")
R.append((old, new))

# --- Decode per layer: norm_quant_attn, mv q/k/v, head_norm, rope ---
K = "            "
old = f"""{K}rmsnorm_quant_fused(&x, &lw.attn_norm, &mut hn, h, cfg.eps,
{K}                    &mut acts, &mut qstats);
{K}matvec_q_rep(&store, &fb, lw.wq, &hn, &acts, &mut q);
{K}matvec_q_rep(&store, &fb, lw.wk, &hn, &acts, &mut k);
{K}matvec_q_rep(&store, &fb, lw.wv, &hn, &acts, &mut v);
{K}head_norm_fast(&mut q, &lw.q_norm, nq, d, cfg.eps);
{K}head_norm_fast(&mut k, &lw.k_norm, nkv, d, cfg.eps);
{K}rope_table_inplace(&mut q, &rope_cos, &rope_sin, pos, nq, d);
{K}rope_table_inplace(&mut k, &rope_cos, &rope_sin, pos, nkv, d); // v NOT roped"""
new = (T("d_norm_quant_attn", K)
       + f"{K}rmsnorm_quant_fused(&x, &lw.attn_norm, &mut hn, h, cfg.eps,\n"
       + f"{K}                    &mut acts, &mut qstats);\n"
       + E("d_norm_quant_attn", K) + T("d_mv_q", K)
       + f"{K}matvec_q_rep(&store, &fb, lw.wq, &hn, &acts, &mut q);\n"
       + E("d_mv_q", K) + T("d_mv_k", K)
       + f"{K}matvec_q_rep(&store, &fb, lw.wk, &hn, &acts, &mut k);\n"
       + E("d_mv_k", K) + T("d_mv_v", K)
       + f"{K}matvec_q_rep(&store, &fb, lw.wv, &hn, &acts, &mut v);\n"
       + E("d_mv_v", K) + T("d_head_norm", K)
       + f"{K}head_norm_fast(&mut q, &lw.q_norm, nq, d, cfg.eps);\n"
       + f"{K}head_norm_fast(&mut k, &lw.k_norm, nkv, d, cfg.eps);\n"
       + E("d_head_norm", K) + T("d_rope", K)
       + f"{K}rope_table_inplace(&mut q, &rope_cos, &rope_sin, pos, nq, d);\n"
       + f"{K}rope_table_inplace(&mut k, &rope_cos, &rope_sin, pos, nkv, d); // v NOT roped\n"
       + E("d_rope", K).rstrip("\n"))
R.append((old, new))

# --- Decode: KV write, attention start ---
old = f"""{K}let mut j = 0;
{K}while j < nkv {{
{K}    let base = ((li * nkv + j) * cap + pos) * d;
{K}    let mut i = 0;
{K}    while i < d {{
{K}        kcache[base + i] = k[j * d + i];
{K}        vcache[base + i] = v[j * d + i];
{K}        i += 1;
{K}    }}
{K}    j += 1;
{K}}}

{K}if attn_mode != 2 && d == 128 {{"""
new = (T("d_kv_write", K) + old.split("\n\n")[0] + "\n"
       + E("d_kv_write", K) + "\n" + T("d_attn", K)
       + f"{K}if attn_mode != 2 && d == 128 {{")
R.append((old, new))

# --- Decode: attn end, quant_wo + mv_wo (matvec_rep split), resid ---
old = f"""{K}matvec_rep(&store, &fb, lw.wo, &attn, &mut proj, &mut acts, &mut qstats);
{K}let mut i = 0;
{K}while i < h {{
{K}    x[i] += proj[i];
{K}    i += 1;
{K}}}"""
new = (E("d_attn", K) + T("d_quant_wo", K)
       + f"{K}quantize_input(&attn, lw.wo.cols, &mut acts, &mut qstats);\n"
       + E("d_quant_wo", K) + T("d_mv_wo", K)
       + f"{K}matvec_q_rep(&store, &fb, lw.wo, &attn, &acts, &mut proj);\n"
       + E("d_mv_wo", K) + T("d_resid", K)
       + f"""{K}let mut i = 0;
{K}while i < h {{
{K}    x[i] += proj[i];
{K}    i += 1;
{K}}}
""" + E("d_resid", K).rstrip("\n"))
R.append((old, new))

# --- Decode: norm_quant_ffn, mv gate/up, silu, quant_down+mv_down, resid ---
old = f"""{K}rmsnorm_quant_fused(&x, &lw.ffn_norm, &mut hn, h, cfg.eps,
{K}                    &mut acts, &mut qstats);
{K}matvec_q_rep(&store, &fb, lw.wgate, &hn, &acts, &mut gate);
{K}matvec_q_rep(&store, &fb, lw.wup, &hn, &acts, &mut up);
{K}i = 0;
{K}while i < ffn {{
{K}    act[i] = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
{K}    i += 1;
{K}}}
{K}matvec_rep(&store, &fb, lw.wdown, &act, &mut proj, &mut acts, &mut qstats);
{K}i = 0;
{K}while i < h {{
{K}    x[i] += proj[i];
{K}    i += 1;
{K}}}"""
new = (T("d_norm_quant_ffn", K)
       + f"{K}rmsnorm_quant_fused(&x, &lw.ffn_norm, &mut hn, h, cfg.eps,\n"
       + f"{K}                    &mut acts, &mut qstats);\n"
       + E("d_norm_quant_ffn", K) + T("d_mv_gate", K)
       + f"{K}matvec_q_rep(&store, &fb, lw.wgate, &hn, &acts, &mut gate);\n"
       + E("d_mv_gate", K) + T("d_mv_up", K)
       + f"{K}matvec_q_rep(&store, &fb, lw.wup, &hn, &acts, &mut up);\n"
       + E("d_mv_up", K) + T("d_silu", K)
       + f"""{K}i = 0;
{K}while i < ffn {{
{K}    act[i] = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
{K}    i += 1;
{K}}}
""" + E("d_silu", K) + T("d_quant_down", K)
       + f"{K}quantize_input(&act, lw.wdown.cols, &mut acts, &mut qstats);\n"
       + E("d_quant_down", K) + T("d_mv_down", K)
       + f"{K}matvec_q_rep(&store, &fb, lw.wdown, &act, &acts, &mut proj);\n"
       + E("d_mv_down", K) + T("d_resid", K)
       + f"""{K}i = 0;
{K}while i < h {{
{K}    x[i] += proj[i];
{K}    i += 1;
{K}}}
""" + E("d_resid", K).rstrip("\n"))
R.append((old, new))

# --- Decode final: norm_quant, mv_logits, sample ---
old = f"""{K}rmsnorm_quant_fused(&x, &output_norm, &mut hn, h, cfg.eps,
{K}                    &mut acts, &mut qstats);
{K}matvec_q_rep(&store, &fb, wout, &hn, &acts, &mut logits);
{K}if temp <= 0.0 && !debug {{"""
new = (T("d_final_norm_quant", K)
       + f"{K}rmsnorm_quant_fused(&x, &output_norm, &mut hn, h, cfg.eps,\n"
       + f"{K}                    &mut acts, &mut qstats);\n"
       + E("d_final_norm_quant", K) + T("d_mv_logits", K)
       + f"{K}matvec_q_rep(&store, &fb, wout, &hn, &acts, &mut logits);\n"
       + E("d_mv_logits", K) + T("d_sample", K)
       + f"{K}if temp <= 0.0 && !debug {{")
R.append((old, new))
old = "            }\n        }\n        let step_ns = t_step.elapsed().as_nanos();"
new = ("            }\n" + E("d_sample", K)
       + "        }\n        let step_ns = t_step.elapsed().as_nanos();")
R.append((old, new))

# --- Print buckets before final rss/done ---
old = '    print_rss("end");\n    println!("done gen={}", generated.len());'
new = prof_print() + old
R.append((old, new))


def main():
    src = open(SRC).read()
    for idx, (old, new) in enumerate(R):
        n = src.count(old)
        assert n == 1, f"replacement {idx}: count={n} old={old[:120]!r}"
        src = src.replace(old, new, 1)
    with open(DST, "w") as f:
        f.write(src)
    print(f"wrote {DST}: {len(R)} replacements, "
          f"{src.count(chr(10)) + 1} lines")


if __name__ == "__main__":
    main()
