#!/usr/bin/env python3
"""Derive engine-intdot/engine.rt from engine-real/engine.rt +
perf-intdot/perf_intdot.rt (verbatim kernel extraction). Run once after
copying engine-real/engine.rt here; asserts every anchor."""
import pathlib

base = pathlib.Path.home() / "workspace/llm-rattle-tier0"
eng = (base / "engine-intdot/engine.rt").read_text()
perf = (base / "perf-intdot/perf_intdot.rt").read_text()
assert "engine-intdot" not in eng, "already transformed"


def seg(src, start, end):
    i = src.index(start)
    j = src.index(end, i)
    return src[i:j]


# Verbatim pieces from perf-intdot (CHECK PASS there)
quant = seg(perf, "struct Q8K {", "// ---- Integer block dots: scalar ----")
q4simd = seg(perf, "/// Spike q4_simd4", "/// Spike q6_simd3")
q6simd = seg(perf, "/// Spike q6_simd3", "// ---- Row dots:")
q4row = seg(perf, "fn q4k_row_int(", "fn q6k_row_int(")
q6row = seg(perf, "fn q6k_row_int(", "/// Scalar dequant row dot")
q4simd = q4simd.replace("q4k_scale_min", "scale_min")
for name, s in [("quant", quant), ("q4simd", q4simd), ("q6simd", q6simd),
                ("q4row", q4row), ("q6row", q6row)]:
    assert len(s) > 200, name
# row fns: drop simd flag, always SIMD
q4row = q4row.replace(
    "fn q4k_row_int(data: &[u8], row: usize, cols: usize, acts: &[Q8K], simd: bool)",
    "fn q4k_row_int_simd(data: &[u8], row: usize, cols: usize, acts: &[Q8K])")
q4row = q4row.replace("""        let (s, m) = if simd {
            q4k_block_sm_simd(blk, &acts[b])
        } else {
            q4k_block_sm_scalar(blk, &acts[b])
        };""", "        let (s, m) = q4k_block_sm_simd(blk, &acts[b]);")
q6row = q6row.replace(
    "fn q6k_row_int(data: &[u8], row: usize, cols: usize, acts: &[Q8K], simd: bool)",
    "fn q6k_row_int_simd(data: &[u8], row: usize, cols: usize, acts: &[Q8K])")
q6row = q6row.replace("""        let t = if simd {
            q6k_block_t_simd(blk, &acts[b])
        } else {
            q6k_block_t_scalar(blk, &acts[b])
        };""", "        let t = q6k_block_t_simd(blk, &acts[b]);")
assert "simd: bool" not in q4row + q6row and "scalar(blk" not in q4row + q6row

int_code = """
// ---------- Q8_K activation + integer SIMD matvec (perf-intdot) ----------
// Copied verbatim from ../perf-intdot/perf_intdot.rt (quantizer exact vs
// ggml quantize_row_q8_K_ref; int-SIMD bit-identical to int-scalar over
// every row there, CHECK PASS), except row fns drop the simd flag and
// q4k_scale_min -> this file's scale_min. Numerics = ggml's: activation
// is Q8_K-quantized once per matvec input, so results differ from the
// scalar-dequant engine by ~0.35% rel RMS per matvec (perf-intdot).

""" + quant + """
struct QuantStats {
    ns: u128,
    calls: usize,
    blocks: usize,
}

/// Quantize x[0..cols] into acts[0..cols/256], timed into stats.
/// No-op (fallback path) when cols is not a multiple of 256.
fn quantize_input(x: &[f32], cols: usize, acts: &mut [Q8K],
                  stats: &mut QuantStats) {
    if cols % 256 != 0 {
        return;
    }
    assert!(acts.len() >= cols / 256);
    let t = Instant::now();
    quantize_row(&x[..cols], &mut acts[..cols / 256]);
    stats.ns += t.elapsed().as_nanos();
    stats.calls += 1;
    stats.blocks += cols / 256;
}

""" + q4simd + q6simd + q4row + q6row + """
/// y = W . x with x already Q8_K-quantized in acts (shared inputs:
/// Q/K/V and gate/up quantize once). Falls back to scalar dequant
/// (using x) when cols % 256 != 0 (synthetic shapes only).
fn matvec_q(arena: &[u8], w: Weight, x: &[f32], acts: &[Q8K],
            y: &mut [f32]) {
    assert!(x.len() >= w.cols && y.len() >= w.rows);
    assert!(w.type_id == GGML_Q4_K || w.type_id == GGML_Q6_K);
    if w.cols % 256 != 0 {
        matvec_scalar(arena, w, x, y);
        return;
    }
    assert!(acts.len() >= w.cols / 256);
    let data = &arena[w.off..];
    let mut r = 0;
    while r < w.rows {
        y[r] = if w.type_id == GGML_Q4_K {
            q4k_row_int_simd(data, r, w.cols, acts)
        } else {
            q6k_row_int_simd(data, r, w.cols, acts)
        };
        r += 1;
    }
}

/// Quantize x once, then integer-SIMD matvec (single-consumer inputs:
/// attn_output, ffn_down, tied logits).
fn matvec(arena: &[u8], w: Weight, x: &[f32], y: &mut [f32],
          acts: &mut [Q8K], stats: &mut QuantStats) {
    quantize_input(x, w.cols, acts, stats);
    matvec_q(arena, w, x, acts, y);
}

"""


def rep(old, new, n=1):
    global eng
    assert eng.count(old) == n, (eng.count(old), old[:80])
    eng = eng.replace(old, new)


rep("// Engine-real: end-to-end GGUF -> greedy tokens, unproved local build.",
    "// Engine-intdot: engine-real with integer SIMD matvec, unproved build.\n"
    "// Matvec = Q8_K-quantize activation once per input (shared Q/K/V and\n"
    "// gate/up) + perf-intdot int-SIMD Q4_K/Q6_K block dot; embedding row\n"
    "// dequant stays f32, norms/attention unchanged. Scalar dequant kept\n"
    "// only as cols%256!=0 fallback (synthetic shapes).")
rep("use mapped::Mapped;", "use mapped::Mapped;\nuse std::simd::prelude::*;")

rep("fn matvec(arena: &[u8], w: Weight, x: &[f32], y: &mut [f32]) {",
    "fn matvec_scalar(arena: &[u8], w: Weight, x: &[f32], y: &mut [f32]) {")
rep("/// y[0..rows] = W . x[0..cols], W flat row-major [out][in], dispatched",
    "/// Scalar-dequant fallback: y[0..rows] = W . x[0..cols], dispatched")
anchor = "/// Dequantize one embedding row"
assert eng.count(anchor) == 1
eng = eng.replace(anchor, int_code + anchor)

rep("    let mut scratch = vec![0.0f32; d];",
    """    let mut scratch = vec![0.0f32; d];
    // Q8_K activation buffer, sized for the widest matvec input
    // (h / nq*d / ffn); reused for every matvec, quantized per input.
    let mut max_cols = h;
    if nq * d > max_cols {
        max_cols = nq * d;
    }
    if ffn > max_cols {
        max_cols = ffn;
    }
    let mut acts: Vec<Q8K> = Vec::new();
    let mut ab = 0;
    while ab < max_cols / 256 + 1 {
        acts.push(q8k_zero());
        ab += 1;
    }
    let mut qstats = QuantStats { ns: 0, calls: 0, blocks: 0 };""")

rep("""            matvec(arena, lw.wq, &hn, &mut q);
            matvec(arena, lw.wk, &hn, &mut k);
            matvec(arena, lw.wv, &hn, &mut v);""",
    """            quantize_input(&hn, h, &mut acts, &mut qstats);
            matvec_q(arena, lw.wq, &hn, &acts, &mut q);
            matvec_q(arena, lw.wk, &hn, &acts, &mut k);
            matvec_q(arena, lw.wv, &hn, &acts, &mut v);""")
rep("            matvec(arena, lw.wo, &attn, &mut proj);",
    "            matvec(arena, lw.wo, &attn, &mut proj, &mut acts, &mut qstats);")
rep("""            matvec(arena, lw.wgate, &hn, &mut gate);
            matvec(arena, lw.wup, &hn, &mut up);""",
    """            quantize_input(&hn, h, &mut acts, &mut qstats);
            matvec_q(arena, lw.wgate, &hn, &acts, &mut gate);
            matvec_q(arena, lw.wup, &hn, &acts, &mut up);""")
rep("            matvec(arena, lw.wdown, &act, &mut proj);",
    "            matvec(arena, lw.wdown, &act, &mut proj, &mut acts, &mut qstats);")
rep("            matvec(arena, wout, &hn, &mut logits);",
    "            matvec(arena, wout, &hn, &mut logits, &mut acts, &mut qstats);")

rep('    println!("done gen={}", generated.len());',
    """    let step_ns_total = prefill_ns + decode_ns;
    println!("quant calls={} blocks={} total_ms={:.3} ns_per_block={:.1} \\
              ms_per_step={:.4} share_of_step_pct={:.3}",
             qstats.calls, qstats.blocks, qstats.ns as f64 / 1.0e6,
             if qstats.blocks > 0 {
                 qstats.ns as f64 / qstats.blocks as f64
             } else {
                 0.0
             },
             qstats.ns as f64 / 1.0e6
                 / (prompt.len() + decode_steps) as f64,
             100.0 * qstats.ns as f64 / step_ns_total as f64);
    println!("done gen={}", generated.len());""")

(base / "engine-intdot/engine.rt").write_text(eng)
print("lines", eng.count("\n"))
