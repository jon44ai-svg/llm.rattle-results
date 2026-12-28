#!/usr/bin/env python3
"""s460: generate Q6_K prefill tile variants from shipped
engine-v19-kvauto/engine.rt (read-only). R in {1,2,4,8,16};
R=8 unmodified control, R=1 dispatch->tlane, R=2/4/16 clone
of matmat_n8_q6 with R named accumulators, identical per-row
arithmetic/order. Anchor-asserted; writes /tmp/s460/engine_n{R}.rt
"""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto", "engine.rt")
OUT = "/tmp/s460"
os.makedirs(OUT, exist_ok=True)
src = open(SRC).read()
print("base", hashlib.sha256(src.encode()).hexdigest()[:12], len(src.splitlines()), "lines")

DISPATCH = """    } else if w.rows % 8 == 0 {
        matmat_n8_q6(data, w.rows, w.cols, at, t_count, out);"""
assert src.count(DISPATCH) == 1
ANCHOR = "// ---------- forward pieces"
assert src.count(ANCHOR) == 1

def kernel(R):
    L = []
    L.append(f"// s460 generated: Q6_K prefill R={R} row tile, clone of")
    L.append("// matmat_n8_q6 arithmetic/order per row (exact).")
    L.append(f"fn matmat_n{R}_q6(data: &[u8], rows: usize, cols: usize, at: &ActsT,")
    L.append("            t_count: usize, out: &mut [f32]) {")
    L.append("    let blocks = cols / 256;")
    L.append("    let mut i = 0;")
    L.append("    while i < out.len() { out[i] = 0.0; i += 1; }")
    L.append(f"    let mut wc = [[0i16; 256]; {R}];")
    L.append("    let mut r = 0;")
    L.append("    while r < rows {")
    L.append("        let mut b = 0;")
    L.append("        while b < blocks {")
    L.append(f"            let mut ds = [0.0f32; {R}];")
    L.append(f"            let mut scales = [[0i32; 16]; {R}];")
    L.append("            let mut i = 0;")
    L.append(f"            while i < {R} {{")
    L.append("                let blk = &data[((r + i) * blocks + b) * 210")
    L.append("                    ..((r + i) * blocks + b + 1) * 210];")
    L.append("                ds[i] = f16_to_f32(u16_at(blk, 208));")
    L.append("                let mut j = 0;")
    L.append("                while j < 16 {")
    L.append("                    scales[i][j] = blk[192 + j] as i8 as i32;")
    L.append("                    j += 1;")
    L.append("                }")
    L.append("                let mut half = 0;")
    L.append("                while half < 2 {")
    L.append("                    let ql0 = Simd::<u8, 32>::from_slice(")
    L.append("                        &blk[64 * half..64 * half + 32]).cast::<i16>();")
    L.append("                    let ql1 = Simd::<u8, 32>::from_slice(")
    L.append("                        &blk[64 * half + 32..64 * half + 64]).cast::<i16>();")
    L.append("                    let qh = Simd::<u8, 32>::from_slice(")
    L.append("                        &blk[128 + 32 * half..128 + 32 * half + 32]).cast::<i16>();")
    L.append("                    let m32 = Simd::splat(32i16);")
    L.append("                    (((ql0 & Simd::splat(0x0f)) | ((qh & Simd::splat(3)) << Simd::splat(4))) - m32)")
    L.append("                        .copy_to_slice(&mut wc[i][128 * half..128 * half + 32]);")
    L.append("                    (((ql1 & Simd::splat(0x0f)) | (((qh >> Simd::splat(2)) & Simd::splat(3)) << Simd::splat(4))) - m32)")
    L.append("                        .copy_to_slice(&mut wc[i][128 * half + 32..128 * half + 64]);")
    L.append("                    (((ql0 >> Simd::splat(4)) | (((qh >> Simd::splat(4)) & Simd::splat(3)) << Simd::splat(4))) - m32)")
    L.append("                        .copy_to_slice(&mut wc[i][128 * half + 64..128 * half + 96]);")
    L.append("                    (((ql1 >> Simd::splat(4)) | (((qh >> Simd::splat(6)) & Simd::splat(3)) << Simd::splat(4))) - m32)")
    L.append("                        .copy_to_slice(&mut wc[i][128 * half + 96..128 * half + 128]);")
    L.append("                    half += 1;")
    L.append("                }")
    L.append("                i += 1;")
    L.append("            }")
    L.append("            let mut c = 0;")
    L.append("            while c < t_count / 32 {")
    for i in range(R):
        L.append(f"                let mut t_acc_{i} = Simd::<i32, 32>::splat(0);")
    L.append("                let mut j = 0;")
    L.append("                while j < 16 {")
    for i in range(R):
        L.append(f"                    let mut acc_a_{i} = Simd::<i16, 32>::splat(0);")
        L.append(f"                    let mut acc_b_{i} = Simd::<i16, 32>::splat(0);")
    for half, (lo, hi, acc) in enumerate([(0, 8, "a"), (8, 16, "b")]):
        L.append(f"                    let mut k = {lo};")
        L.append(f"                    while k < {hi} {{")
        L.append("                        let col = b * 256 + j * 16 + k;")
        L.append("                        let act = Simd::<i8, 32>::from_slice(")
        L.append("                            &at.qs[col * t_count + c * 32")
        L.append("                                ..col * t_count + c * 32 + 32]).cast::<i16>();")
        for i in range(R):
            L.append(f"                        acc_{acc}_{i} += act * Simd::splat(wc[{i}][j * 16 + k]);")
        L.append("                        k += 1;")
        L.append("                    }")
    for i in range(R):
        L.append(f"                    let dvec_{i} = acc_a_{i}.cast::<i32>() + acc_b_{i}.cast::<i32>();")
        L.append(f"                    t_acc_{i} += dvec_{i} * Simd::splat(scales[{i}][j]);")
    L.append("                    j += 1;")
    L.append("                }")
    for i in range(R):
        L.append("                let dv = Simd::<f32, 32>::from_slice(")
        L.append("                    &at.d[b * t_count + c * 32..b * t_count + c * 32 + 32]);")
        L.append("                let ov = Simd::<f32, 32>::from_slice(")
        L.append(f"                    &out[(r + {i}) * t_count + c * 32..(r + {i}) * t_count + c * 32 + 32]);")
        L.append(f"                (ov + dv * Simd::splat(ds[{i}]) * t_acc_{i}.cast::<f32>())")
        L.append(f"                    .copy_to_slice(&mut out[(r + {i}) * t_count + c * 32..(r + {i}) * t_count + c * 32 + 32]);")
    L.append("                c += 1;")
    L.append("            }")
    L.append("            b += 1;")
    L.append("        }")
    L.append(f"        r += {R};")
    L.append("    }")
    L.append("}")
    L.append("")
    return "\n".join(L) + "\n"

for R in (1, 2, 4, 8, 16):
    if R == 8:
        out = src
    elif R == 1:
        out = src.replace(DISPATCH, """    } else if w.rows % 8 == 0 {
        matmat_tlane_q6(data, w.rows, w.cols, at, t_count, out);""")
    else:
        out = src.replace(DISPATCH, f"""    }} else if w.rows % {R} == 0 {{
        matmat_n{R}_q6(data, w.rows, w.cols, at, t_count, out);""")
        out = out.replace(ANCHOR, kernel(R) + ANCHOR)
    p = os.path.join(OUT, f"engine_n{R}.rt")
    open(p, "w").write(out)
    print(R, p, hashlib.sha256(out.encode()).hexdigest()[:12], len(out.splitlines()))
