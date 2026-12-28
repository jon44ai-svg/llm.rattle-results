#!/usr/bin/env python3
"""s459: generate matmat_n{R}_q4 (R=8|16) from shipped kvauto engine.rt.

Generalizes perf-prefill5/transform_n8.py (s404) to R in {8,16}.
Same integer sums and f32 epilogue order per row as matmat_n4_q4;
act load+cast shared across R rows. Dispatch: Q4 rows%R==0 -> nR,
rows%4==0 -> n4, else tlane. Anchor-asserted.
Usage: transform_tile.py <R> <dest.rt>
"""
import pathlib, sys

R = int(sys.argv[1])
assert R in (8, 16), R
ROOT = pathlib.Path(__file__).resolve().parent.parent
src = (ROOT / "engine-v19-kvauto/engine.rt").read_text()


def gen():
    L = []
    a = L.append
    a(f"// ---- n{R} Q4 (s459): R={R} row tile, generated mirror of n4 ----")
    a(f"fn matmat_n{R}_q4(data: &[u8], rows: usize, cols: usize,")
    a("                at: &ActsT, t_count: usize, out: &mut [f32]) {")
    a("    let blocks = cols / 256;")
    a("    let mut i = 0;")
    a("    while i < out.len() { out[i] = 0.0; i += 1; }")
    a(f"    let mut wu = [[0i16; 256]; {R}];")
    a("    let mut r = 0;")
    a("    while r < rows {")
    a("        let mut b = 0;")
    a("        while b < blocks {")
    a(f"            let mut ds = [0.0f32; {R}];")
    a(f"            let mut dmins = [0.0f32; {R}];")
    a(f"            let mut scales = [[0i32; 8]; {R}];")
    a(f"            let mut mns = [[0i32; 8]; {R}];")
    a("            let mut i = 0;")
    a(f"            while i < {R} {{")
    a("                let blk = &data[((r + i) * blocks + b) * 144")
    a("                    ..((r + i) * blocks + b + 1) * 144];")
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
    for i in range(R):
        a(f"                let mut s_acc_{i} = Simd::<i32, 32>::splat(0);")
        a(f"                let mut m_acc_{i} = Simd::<i32, 32>::splat(0);")
    a("                let mut j = 0;")
    a("                while j < 8 {")
    for i in range(R):
        a(f"                    let mut acc_a_{i} = Simd::<i16, 32>::splat(0);")
        a(f"                    let mut acc_b_{i} = Simd::<i16, 32>::splat(0);")
    for half, lo in (("a", 0), ("b", 16)):
        a(f"                    let mut k = {lo};")
        a(f"                    while k < {lo+16} {{")
        a("                        let col = b * 256 + j * 32 + k;")
        a("                        let act_0 = Simd::<i8, 32>::from_slice(")
        a("                            &at.qs[col * t_count + c * 32..col * t_count + c * 32 + 32]).cast::<i16>();")
        for i in range(R):
            a(f"                        acc_{half}_{i} += act_0 * Simd::splat(wu[{i}][j * 32 + k]);")
        a("                        k += 1;")
        a("                    }")
    a("                    let bs0 = Simd::<i16, 32>::from_slice(")
    a("                        &at.bsums[(b * 16 + 2 * j) * t_count + c * 32..(b * 16 + 2 * j) * t_count + c * 32 + 32]).cast::<i32>();")
    a("                    let bs1 = Simd::<i16, 32>::from_slice(")
    a("                        &at.bsums[(b * 16 + 2 * j + 1) * t_count + c * 32..(b * 16 + 2 * j + 1) * t_count + c * 32 + 32]).cast::<i32>();")
    a("                    let bs = bs0 + bs1;")
    for i in range(R):
        a(f"                    s_acc_{i} += (acc_a_{i}.cast::<i32>() + acc_b_{i}.cast::<i32>()) * Simd::splat(scales[{i}][j]);")
        a(f"                    m_acc_{i} += bs * Simd::splat(mns[{i}][j]);")
    a("                    j += 1;")
    a("                }")
    a("                let dv = Simd::<f32, 32>::from_slice(")
    a("                    &at.d[b * t_count + c * 32..b * t_count + c * 32 + 32]);")
    for i in range(R):
        a(f"                let ov{i} = Simd::<f32, 32>::from_slice(")
        a(f"                    &out[(r + {i}) * t_count + c * 32..(r + {i}) * t_count + c * 32 + 32]);")
        a(f"                (ov{i} + dv * (Simd::splat(ds[{i}]) * s_acc_{i}.cast::<f32>()")
        a(f"                    - Simd::splat(dmins[{i}]) * m_acc_{i}.cast::<f32>()))")
        a(f"                    .copy_to_slice(&mut out[(r + {i}) * t_count + c * 32..(r + {i}) * t_count + c * 32 + 32]);")
    a("                c += 1;")
    a("            }")
    a("            b += 1;")
    a("        }")
    a(f"        r += {R};")
    a("    }")
    a("}")
    return "\n".join(L) + "\n"


anchor = "// ---- n8 Q6: R=8 row tile"
assert src.count(anchor) == 1
out = src.replace(anchor, gen() + "\n" + anchor)
old_dispatch = """    if w.type_id == GGML_Q4_K && w.rows % 4 == 0 {
        matmat_n4_q4(data, w.rows, w.cols, at, t_count, out);"""
new_dispatch = f"""    if w.type_id == GGML_Q4_K && w.rows % {R} == 0 {{
        matmat_n{R}_q4(data, w.rows, w.cols, at, t_count, out);
    }} else if w.type_id == GGML_Q4_K && w.rows % 4 == 0 {{
        matmat_n4_q4(data, w.rows, w.cols, at, t_count, out);"""
assert out.count(old_dispatch) == 1
out = out.replace(old_dispatch, new_dispatch)
dest = pathlib.Path(sys.argv[2])
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(out)
print(f"wrote {dest} R={R} {len(out)} bytes")
