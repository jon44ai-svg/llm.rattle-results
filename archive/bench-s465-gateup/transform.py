#!/usr/bin/env python3
"""s465: gate+up fused prefill matmat variants from shipped kvauto.

quad: per row-quad, shipped matmat_n4_q4 on gate rows then up rows
(loop-order fusion, ActsT hot, n4 accumulators).
inner: generated 8-row pair (4 gate + 4 up) sharing act load+cast
and bsums; per-row sums/epilogue order identical to matmat_n4_q4.
Both: dispatch only arena present + equal-shape Q4_K rows%4==0,
else exact shipped calls. Extra up_c scratch (chunk_t*ffn f32).
Usage: transform.py <quad|inner> <dest.rt>  (anchor-asserted)
"""
import pathlib, sys

MODE = sys.argv[1]
assert MODE in ("quad", "inner"), MODE
ROOT = pathlib.Path(__file__).resolve().parent.parent
src = (ROOT / "engine-v19-kvauto/engine.rt").read_text()


def gen_quad():
    return """// ---- s465 quad: gate+up loop-order fused prefill pair ----
// Per row-quad: shipped n4 on gate rows, then up rows, same ActsT.
fn matmat_gateup_pair(gate: &[u8], up: &[u8], rows: usize,
                      cols: usize, at: &ActsT, t_count: usize,
                      out_g: &mut [f32], out_u: &mut [f32]) {
    let blocks = cols / 256;
    let mut r = 0;
    while r < rows {
        matmat_n4_q4(&gate[r * blocks * 144..(r + 4) * blocks * 144],
                     4, cols, at, t_count,
                     &mut out_g[r * t_count..(r + 4) * t_count]);
        matmat_n4_q4(&up[r * blocks * 144..(r + 4) * blocks * 144],
                     4, cols, at, t_count,
                     &mut out_u[r * t_count..(r + 4) * t_count]);
        r += 4;
    }
}

"""


def gen_inner():
    L, a = [], None
    a = L.append
    a("// ---- s465 inner: gate+up 8-row fused prefill pair ----")
    a("// Rows 0..4 gate, 4..8 up; shared act/bsums; n4 arithmetic.")
    a("fn matmat_gateup_pair(gate: &[u8], up: &[u8], rows: usize,")
    a("                      cols: usize, at: &ActsT, t_count: usize,")
    a("                      out_g: &mut [f32], out_u: &mut [f32]) {")
    a("    let blocks = cols / 256;")
    a("    let mut i = 0;")
    a("    while i < rows * t_count { out_g[i] = 0.0; out_u[i] = 0.0; i += 1; }")
    a("    let mut wu = [[0i16; 256]; 8];")
    a("    let mut r = 0;")
    a("    while r < rows {")
    a("        let mut b = 0;")
    a("        while b < blocks {")
    a("            let mut ds = [0.0f32; 8];")
    a("            let mut dmins = [0.0f32; 8];")
    a("            let mut scales = [[0i32; 8]; 8];")
    a("            let mut mns = [[0i32; 8]; 8];")
    a("            let mut i = 0;")
    a("            while i < 8 {")
    a("                let blk = if i < 4 {")
    a("                    &gate[((r + i) * blocks + b) * 144")
    a("                        ..((r + i) * blocks + b + 1) * 144]")
    a("                } else {")
    a("                    &up[((r + i - 4) * blocks + b) * 144")
    a("                        ..((r + i - 4) * blocks + b + 1) * 144]")
    a("                };")
    a("                ds[i] = f16_to_f32(u16_at(blk, 0));")
    a("                dmins[i] = f16_to_f32(u16_at(blk, 2));")
    a("                let mut j = 0;")
    a("                while j < 8 {")
    a("                    let (sc, mn) = scale_min(&blk[4..16], j);")
    a("                    scales[i][j] = sc; mns[i][j] = mn; j += 1;")
    a("                }")
    a("                let mut group = 0;")
    a("                while group < 4 {")
    a("                    let v = Simd::<u8, 32>::from_slice(")
    a("                        &blk[16 + 32 * group..16 + 32 * group + 32])")
    a("                        .cast::<i16>();")
    a("                    (v & Simd::splat(0x0f))")
    a("                        .copy_to_slice(&mut wu[i][64 * group..64 * group + 32]);")
    a("                    (v >> Simd::splat(4))")
    a("                        .copy_to_slice(&mut wu[i][64 * group + 32..64 * group + 64]);")
    a("                    group += 1;")
    a("                }")
    a("                i += 1;")
    a("            }")
    a("            let mut c = 0;")
    a("            while c < t_count / 32 {")
    for i in range(8):
        a(f"                let mut s_acc_{i} = Simd::<i32, 32>::splat(0);")
        a(f"                let mut m_acc_{i} = Simd::<i32, 32>::splat(0);")
    a("                let mut j = 0;")
    a("                while j < 8 {")
    for i in range(8):
        a(f"                    let mut acc_a_{i} = Simd::<i16, 32>::splat(0);")
        a(f"                    let mut acc_b_{i} = Simd::<i16, 32>::splat(0);")
    for half, lo in (("a", 0), ("b", 16)):
        a(f"                    let mut k = {lo};")
        a(f"                    while k < {lo + 16} {{")
        a("                        let col = b * 256 + j * 32 + k;")
        a("                        let act_0 = Simd::<i8, 32>::from_slice(")
        a("                            &at.qs[col * t_count + c * 32..col * t_count + c * 32 + 32]).cast::<i16>();")
        for i in range(8):
            a(f"                        acc_{half}_{i} += act_0 * Simd::splat(wu[{i}][j * 32 + k]);")
        a("                        k += 1;")
        a("                    }")
    a("                    let bs0 = Simd::<i16, 32>::from_slice(")
    a("                        &at.bsums[(b * 16 + 2 * j) * t_count + c * 32..(b * 16 + 2 * j) * t_count + c * 32 + 32]).cast::<i32>();")
    a("                    let bs1 = Simd::<i16, 32>::from_slice(")
    a("                        &at.bsums[(b * 16 + 2 * j + 1) * t_count + c * 32..(b * 16 + 2 * j + 1) * t_count + c * 32 + 32]).cast::<i32>();")
    a("                    let bs = bs0 + bs1;")
    for i in range(8):
        a(f"                    s_acc_{i} += (acc_a_{i}.cast::<i32>() + acc_b_{i}.cast::<i32>()) * Simd::splat(scales[{i}][j]);")
        a(f"                    m_acc_{i} += bs * Simd::splat(mns[{i}][j]);")
    a("                    j += 1;")
    a("                }")
    a("                let dv = Simd::<f32, 32>::from_slice(")
    a("                    &at.d[b * t_count + c * 32..b * t_count + c * 32 + 32]);")
    for i in range(8):
        out = "out_g" if i < 4 else "out_u"
        rr = i if i < 4 else i - 4
        a(f"                let ov{i} = Simd::<f32, 32>::from_slice(")
        a(f"                    &{out}[(r + {rr}) * t_count + c * 32..(r + {rr}) * t_count + c * 32 + 32]);")
        a(f"                (ov{i} + dv * (Simd::splat(ds[{i}]) * s_acc_{i}.cast::<f32>()")
        a(f"                    - Simd::splat(dmins[{i}]) * m_acc_{i}.cast::<f32>()))")
        a(f"                    .copy_to_slice(&mut {out}[(r + {rr}) * t_count + c * 32..(r + {rr}) * t_count + c * 32 + 32]);")
    a("                c += 1;")
    a("            }")
    a("            b += 1;")
    a("        }")
    a("        r += 4;")
    a("    }")
    a("}")
    a("")
    return "\n".join(L) + "\n"


anchor = "// ---- n8 Q6: R=8 row tile"
assert src.count(anchor) == 1
out = src.replace(anchor, (gen_quad() if MODE == "quad" else gen_inner()) + anchor)

old_buf = "        let mut gate_c = vec![0.0f32; chunk_t * ffn];\n"
assert out.count(old_buf) == 1
out = out.replace(old_buf, old_buf +
                  "        let mut up_c = vec![0.0f32; chunk_t * ffn]; // s465\n")

old_call = """                matmat_any(arena_opt, &store, &fb, lw.wgate, &at, t_count, &mut out_c);
                transpose_rt(&out_c, &mut gate_c, ffn, t_count, n);
                matmat_any(arena_opt, &store, &fb, lw.wup, &at, t_count, &mut out_c);
                transpose_rt(&out_c, &mut act_c, ffn, t_count, n);
"""
new_call = """                if arena_opt.is_some()
                    && lw.wgate.type_id == GGML_Q4_K
                    && lw.wup.type_id == GGML_Q4_K
                    && lw.wgate.rows == lw.wup.rows
                    && lw.wgate.cols == lw.wup.cols
                    && lw.wgate.rows % 4 == 0 {
                    matmat_gateup_pair(
                        arena_slice(arena_opt.unwrap(), lw.wgate),
                        arena_slice(arena_opt.unwrap(), lw.wup),
                        lw.wgate.rows, lw.wgate.cols, &at, t_count,
                        &mut out_c, &mut up_c);
                    transpose_rt(&out_c, &mut gate_c, ffn, t_count, n);
                    transpose_rt(&up_c, &mut act_c, ffn, t_count, n);
                } else {
                    matmat_any(arena_opt, &store, &fb, lw.wgate, &at, t_count, &mut out_c);
                    transpose_rt(&out_c, &mut gate_c, ffn, t_count, n);
                    matmat_any(arena_opt, &store, &fb, lw.wup, &at, t_count, &mut out_c);
                    transpose_rt(&out_c, &mut act_c, ffn, t_count, n);
                }
"""
assert out.count(old_call) == 1
out = out.replace(old_call, new_call)
dest = pathlib.Path(sys.argv[2])
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(out)
print(f"wrote {dest} mode={MODE} {len(out)} bytes")
