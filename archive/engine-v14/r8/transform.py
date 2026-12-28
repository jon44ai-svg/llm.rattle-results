#!/usr/bin/env python3
"""engine-v14r8 = engine-v14 + Q4 prefill matmat R8 tile.

Separate candidate, reported separately from v14 (vector
epilogue alone: paired orig pp 1.043 pooled probes [VM t1]).
Adds matmat_n8_q4: R=8 row tile mirroring matmat_n4_q4
(named s/m i32 acc per row, acc_a/acc_b i16 16+16 split,
act load+cast shared across 8 rows, vector i16 unpack into
wu [[i16;256];8], vector f32 epilogue
ov + dv*(splat(ds)*s.cast - splat(dmin)*m.cast) -- same
per-lane ops/association as n4/tlane, bit-identical by
construction). Dispatch in matmat_q: Q4 rows%8==0 -> n8,
rows%4==0 -> n4 fallback, else tlane. All Qwen3-0.6B Q4
matmat shapes rows in {1024,2048,3072} (mult of 8).
Repack matmat_rep_q4 untouched (bench control).
Gate: no simplify-refusal note for matmat_n8_q4 in
build.log, else DO NOT SHIP (check.py greps it).
Kernel text generated below (named accumulators, no arrays
of vectors); spliced before the Q6 n8 header in ../engine.rt.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V14 = os.path.join(HERE, "..", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")
R = 8


def sub1(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new, 1)


def kernel():
    L = []
    L.append("// ---- n8 Q4: R=8 row tile, named s/m accumulators, ----")
    L.append("// vector unpack + vector f32 epilogue (v14r8, generated")
    L.append("// by r8/transform.py mirroring matmat_n4_q4). Act")
    L.append("// load+cast shared across 8 rows; same integer sums and")
    L.append("// f32 epilogue association as n4 => bit-identical. Rows")
    L.append("// multiple of 8 (engine falls back to n4/tlane). Build")
    L.append("// log must show no simplify-refusal note for this fn.")
    L.append("")
    L.append("fn matmat_n8_q4(data: &[u8], rows: usize, cols: usize,")
    L.append("                at: &ActsT, t_count: usize, out: &mut [f32]) {")
    L.append("    let blocks = cols / 256;")
    L.append("    let mut i = 0;")
    L.append("    while i < out.len() { out[i] = 0.0; i += 1; }")
    L.append("    let mut wu = [[0i16; 256]; 8];")
    L.append("    let mut r = 0;")
    L.append("    while r < rows {")
    L.append("        let mut b = 0;")
    L.append("        while b < blocks {")
    L.append("            let mut ds = [0.0f32; 8];")
    L.append("            let mut dmins = [0.0f32; 8];")
    L.append("            let mut scales = [[0i32; 8]; 8];")
    L.append("            let mut mns = [[0i32; 8]; 8];")
    L.append("            let mut i = 0;")
    L.append("            while i < 8 {")
    L.append("                let blk = &data[((r + i) * blocks + b) * 144")
    L.append("                    ..((r + i) * blocks + b + 1) * 144];")
    L.append("                ds[i] = f16_to_f32(u16_at(blk, 0));")
    L.append("                dmins[i] = f16_to_f32(u16_at(blk, 2));")
    L.append("                let mut j = 0;")
    L.append("                while j < 8 {")
    L.append("                    let (sc, mn) = scale_min(&blk[4..16], j);")
    L.append("                    scales[i][j] = sc; mns[i][j] = mn; j += 1;")
    L.append("                }")
    L.append("                let mut group = 0;")
    L.append("                while group < 4 {")
    L.append("                    let v = Simd::<u8, 32>::from_slice(")
    L.append("                        &blk[16 + 32 * group..16 + 32 * group + 32])")
    L.append("                        .cast::<i16>();")
    L.append("                    (v & Simd::splat(0x0f))")
    L.append("                        .copy_to_slice(&mut wu[i][64 * group..64 * group + 32]);")
    L.append("                    (v >> Simd::splat(4))")
    L.append("                        .copy_to_slice(&mut wu[i][64 * group + 32..64 * group + 64]);")
    L.append("                    group += 1;")
    L.append("                }")
    L.append("                i += 1;")
    L.append("            }")
    L.append("            let mut c = 0;")
    L.append("            while c < t_count / 32 {")
    for i in range(R):
        L.append(f"                let mut s_acc_{i} = Simd::<i32, 32>::splat(0);")
        L.append(f"                let mut m_acc_{i} = Simd::<i32, 32>::splat(0);")
    L.append("                let mut j = 0;")
    L.append("                while j < 8 {")
    for i in range(R):
        L.append(f"                    let mut acc_a_{i} = Simd::<i16, 32>::splat(0);")
        L.append(f"                    let mut acc_b_{i} = Simd::<i16, 32>::splat(0);")
    for half, (k0, k1, acc) in enumerate([(0, 16, "a"), (16, 32, "b")]):
        L.append(f"                    let mut k = {k0};" if half == 0
                 else f"                    let mut k = {k0};")
        L.append(f"                    while k < {k1} {{")
        L.append("                        let col = b * 256 + j * 32 + k;")
        L.append("                        let act_0 = Simd::<i8, 32>::from_slice(")
        L.append("                            &at.qs[col * t_count + c * 32 + 0..col * t_count + c * 32 + 0 + 32]).cast::<i16>();")
        for i in range(R):
            L.append(f"                        acc_{acc}_{i} += act_0 * Simd::splat(wu[{i}][j * 32 + k]);")
        L.append("                        k += 1;")
        L.append("                    }")
    L.append("                    let bs0_0 = Simd::<i16, 32>::from_slice(")
    L.append("                        &at.bsums[(b * 16 + 2 * j + 0) * t_count + c * 32 + 0..(b * 16 + 2 * j + 0) * t_count + c * 32 + 0 + 32]).cast::<i32>();")
    L.append("                    let bs1_0 = Simd::<i16, 32>::from_slice(")
    L.append("                        &at.bsums[(b * 16 + 2 * j + 1) * t_count + c * 32 + 0..(b * 16 + 2 * j + 1) * t_count + c * 32 + 0 + 32]).cast::<i32>();")
    L.append("                    let bs_0 = bs0_0 + bs1_0;")
    for i in range(R):
        L.append(f"                    let dvec_{i} = acc_a_{i}.cast::<i32>() + acc_b_{i}.cast::<i32>();")
        L.append(f"                    s_acc_{i} += dvec_{i} * Simd::splat(scales[{i}][j]);")
        L.append(f"                    m_acc_{i} += bs_0 * Simd::splat(mns[{i}][j]);")
    L.append("                    j += 1;")
    L.append("                }")
    for i in range(R):
        L.append("                let dv = Simd::<f32, 32>::from_slice(")
        L.append("                    &at.d[b * t_count + c * 32..b * t_count + c * 32 + 32]);")
        L.append("                let ov = Simd::<f32, 32>::from_slice(")
        L.append(f"                    &out[(r + {i}) * t_count + c * 32..(r + {i}) * t_count + c * 32 + 32]);")
        L.append(f"                (ov + dv * (Simd::splat(ds[{i}]) * s_acc_{i}.cast::<f32>()")
        L.append(f"                    - Simd::splat(dmins[{i}]) * m_acc_{i}.cast::<f32>()))")
        L.append(f"                    .copy_to_slice(&mut out[(r + {i}) * t_count + c * 32..(r + {i}) * t_count + c * 32 + 32]);")
    L.append("                c += 1;")
    L.append("            }")
    L.append("            b += 1;")
    L.append("        }")
    L.append("        r += 8;")
    L.append("    }")
    L.append("}")
    L.append("")
    return "\n".join(L) + "\n"


OLD_DISPATCH = """    if w.type_id == GGML_Q4_K && w.rows % 4 == 0 {
        matmat_n4_q4(data, w.rows, w.cols, at, t_count, out);
"""
NEW_DISPATCH = """    if w.type_id == GGML_Q4_K && w.rows % 8 == 0 {
        matmat_n8_q4(data, w.rows, w.cols, at, t_count, out);
    } else if w.type_id == GGML_Q4_K && w.rows % 4 == 0 {
        matmat_n4_q4(data, w.rows, w.cols, at, t_count, out);
"""
ANCHOR = "// ---- n8 Q6: R=8 row tile, named accumulators, vector ----\n"


def main():
    src = open(V14).read()
    v14_lines = len(src.splitlines())
    src = sub1(src, OLD_DISPATCH, NEW_DISPATCH, "matmat_q Q4 dispatch")
    src = sub1(src, ANCHOR, kernel() + ANCHOR, "matmat_n8_q4 splice")
    assert src.count("fn matmat_n8_q4(") == 1
    assert src.count("matmat_n8_q4(data, w.rows, w.cols, at, t_count, out);") == 1
    n8 = src[src.index("fn matmat_n8_q4("):src.index(ANCHOR)]
    assert "to_array" not in n8
    assert n8.count("cast::<f32>()") == 16
    assert "let mut wu = [[0i16; 256]; 8];" in n8
    subs = [
        ("// Engine-v14: engine-v13 + Q4_K prefill matmat_n4_q4 vector\n",
         "// Engine-v14r8: engine-v14 + Q4_K prefill matmat R8 tile\n"
         "// (matmat_n8_q4, rows%8 dispatch, n4 fallback; separate\n"
         "// candidate). Base:\n"
         "// Engine-v14: engine-v13 + Q4_K prefill matmat_n4_q4 vector\n"),
        ("// Usage: engine_v14 <file.gguf>", "// Usage: engine_v14r8 <file.gguf>"),
        ('eprintln!("usage: engine_v14 <file.gguf>',
         'eprintln!("usage: engine_v14r8 <file.gguf>'),
        ('println!("v14 attn={} debug={} chunk={} rope_table_bytes={}"',
         'println!("v14r8 attn={} debug={} chunk={} rope_table_bytes={}"'),
    ]
    for a, b in subs:
        src = sub1(src, a, b, a)
    open(OUT, "w").write(src)
    print(f"engine.rt written: {len(src.splitlines())} lines "
          f"(v14 {v14_lines})")


if __name__ == "__main__":
    sys.exit(main())
