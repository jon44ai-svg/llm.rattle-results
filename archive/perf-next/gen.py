#!/usr/bin/env python3
"""Generate variants.rt: Q6_K prefill matmat row-tile kernels with
NAMED accumulators (the perf-prefill follow-up never done: array
tlane4/tlane2 Q6 cliffed at 2.5-4.2 Gelem/s from accumulator-array
spilling; Q4's named n4 in perf-prefill2 fixed the same cliff,
24.9 -> 28.3, then perf-prefill3 vx16i16 -> ~33-35).

Engine-v12 today: Q4 = matmat_n4_q4 (named, vector unpack),
Q6 = matmat_tlane_q6 (R=1, scalar unpack, act load+cast per row).
Q6 is 58.7M of 440.4M MAC/tok at ~23.4 vs Q4 ~32.7 GMAC/s
(profile2 solve) = ~17.6% of matmat time, ~14% of prefill.

Variants (control = matmat_tlane_q6 from perf-prefill body):
  q6_n4s   R=4 named, scalar unpack -> i16 wc (isolates tiling)
  q6_n4v   R=4 named, vector i16-domain unpack (ql nibble + qh
           2-bit fields combined in i16, -32) -> i16 wc
  q6_n2v   R=2 named, vector unpack (register-pressure probe)
  q6_n8v   R=8 named, vector unpack (sharing ceiling / cliff probe)
  q6_n4vi  R=4 named, vector unpack, acc chains interleaved:
           one k loop, even k -> acc_a, odd k -> acc_b (decode
           perf-decode-q6 2acci lesson; integer-exact either way)

All variants: per row, same i16 acc split (8+8), same widen per
16-group, same scale multiply order, same f32 epilogue order as
matmat_tlane_q6 => bit-identical by construction (harness checks
vs per-row matmat_rep oracle anyway). Rows % R == 0 required
(all Qwen3-0.6B Q6 shapes: 1024 rows; engine keeps tlane fallback).
"""

def unpack_scalar(i, indent="                "):
    s = []
    a = s.append
    a(f"{indent}let mut half = 0;")
    a(f"{indent}while half < 2 {{")
    a(f"{indent}    let mut quad = 0;")
    a(f"{indent}    while quad < 4 {{")
    a(f"{indent}        let (ql_off, low_shift, qh_shift) = match quad {{")
    a(f"{indent}            0 => (64 * half, 0u32, 0u32),")
    a(f"{indent}            1 => (64 * half + 32, 0u32, 2u32),")
    a(f"{indent}            2 => (64 * half, 4u32, 4u32),")
    a(f"{indent}            _ => (64 * half + 32, 4u32, 6u32),")
    a(f"{indent}        }};")
    a(f"{indent}        let mut lane = 0;")
    a(f"{indent}        while lane < 32 {{")
    a(f"{indent}            let low = (blk[ql_off + lane] >> low_shift) & 0x0f;")
    a(f"{indent}            let high = (blk[128 + 32 * half + lane] >> qh_shift) & 3;")
    a(f"{indent}            wc[{i}][128 * half + 32 * quad + lane] =")
    a(f"{indent}                ((low | (high << 4)) as i32 - 32) as i16;")
    a(f"{indent}            lane += 1;")
    a(f"{indent}        }}")
    a(f"{indent}        quad += 1;")
    a(f"{indent}    }}")
    a(f"{indent}    half += 1;")
    a(f"{indent}}}")
    return s


def unpack_vector(i, indent="                "):
    # wc[128h+0..32]   = (ql0 & 0xf) | ((qh & 3) << 4) - 32
    # wc[128h+32..64]  = (ql1 & 0xf) | (((qh >> 2) & 3) << 4) - 32
    # wc[128h+64..96]  = (ql0 >> 4)  | (((qh >> 4) & 3) << 4) - 32
    # wc[128h+96..128] = (ql1 >> 4)  | (((qh >> 6) & 3) << 4) - 32
    s = []
    a = s.append
    a(f"{indent}let mut half = 0;")
    a(f"{indent}while half < 2 {{")
    a(f"{indent}    let ql0 = Simd::<u8, 32>::from_slice(")
    a(f"{indent}        &blk[64 * half..64 * half + 32]).cast::<i16>();")
    a(f"{indent}    let ql1 = Simd::<u8, 32>::from_slice(")
    a(f"{indent}        &blk[64 * half + 32..64 * half + 64]).cast::<i16>();")
    a(f"{indent}    let qh = Simd::<u8, 32>::from_slice(")
    a(f"{indent}        &blk[128 + 32 * half..128 + 32 * half + 32]).cast::<i16>();")
    a(f"{indent}    let m32 = Simd::splat(32i16);")
    a(f"{indent}    (((ql0 & Simd::splat(0x0f)) | ((qh & Simd::splat(3)) << Simd::splat(4))) - m32)")
    a(f"{indent}        .copy_to_slice(&mut wc[{i}][128 * half..128 * half + 32]);")
    a(f"{indent}    (((ql1 & Simd::splat(0x0f)) | (((qh >> Simd::splat(2)) & Simd::splat(3)) << Simd::splat(4))) - m32)")
    a(f"{indent}        .copy_to_slice(&mut wc[{i}][128 * half + 32..128 * half + 64]);")
    a(f"{indent}    (((ql0 >> Simd::splat(4)) | (((qh >> Simd::splat(4)) & Simd::splat(3)) << Simd::splat(4))) - m32)")
    a(f"{indent}        .copy_to_slice(&mut wc[{i}][128 * half + 64..128 * half + 96]);")
    a(f"{indent}    (((ql1 >> Simd::splat(4)) | (((qh >> Simd::splat(6)) & Simd::splat(3)) << Simd::splat(4))) - m32)")
    a(f"{indent}        .copy_to_slice(&mut wc[{i}][128 * half + 96..128 * half + 128]);")
    a(f"{indent}    half += 1;")
    a(f"{indent}}}")
    return s


def variant(name, rows_tile, unpack, interleave=False, mimic=False, vecepilogue=False):
    R = rows_tile
    s = []
    a = s.append
    a(f"fn {name}(data: &[u8], rows: usize, cols: usize, at: &ActsT,")
    a("            t_count: usize, out: &mut [f32]) {")
    a("    let blocks = cols / 256;")
    a("    let mut i = 0;")
    a("    while i < out.len() { out[i] = 0.0; i += 1; }")
    a(f"    let mut wc = [[0i16; 256]; {R}];")
    a("    let mut r = 0;")
    a("    while r < rows {")
    a("        let mut b = 0;")
    a("        while b < blocks {")
    a(f"            let mut ds = [0.0f32; {R}];")
    a(f"            let mut scales = [[0i32; 16]; {R}];")
    if mimic:
        a("            let mut i = 0;")
        a(f"            while i < {R} {{")
        a("                let blk = &data[((r + i) * blocks + b) * 210")
        a("                    ..((r + i) * blocks + b + 1) * 210];")
        a("                ds[i] = f16_to_f32(u16_at(blk, 208));")
        a("                let mut j = 0;")
        a("                while j < 16 {")
        a("                    scales[i][j] = blk[192 + j] as i8 as i32;")
        a("                    j += 1;")
        a("                }")
        s += unpack("i")
        a("                i += 1;")
        a("            }")
    else:
        for i in range(R):
            a("            {")
            a(f"                let blk = &data[((r + {i}) * blocks + b) * 210")
            a(f"                    ..((r + {i}) * blocks + b + 1) * 210];")
            a(f"                ds[{i}] = f16_to_f32(u16_at(blk, 208));")
            a("                let mut j = 0;")
            a("                while j < 16 {")
            a(f"                    scales[{i}][j] = blk[192 + j] as i8 as i32;")
            a("                    j += 1;")
            a("                }")
            s += unpack(i)
            a("            }")
    a("            let mut c = 0;")
    a("            while c < t_count / 32 {")
    for i in range(R):
        a(f"                let mut t_acc_{i} = Simd::<i32, 32>::splat(0);")
    a("                let mut j = 0;")
    a("                while j < 16 {")
    for i in range(R):
        a(f"                    let mut acc_a_{i} = Simd::<i16, 32>::splat(0);")
        a(f"                    let mut acc_b_{i} = Simd::<i16, 32>::splat(0);")
    if not interleave:
        for acc, k0, k1 in (("a", 0, 8), ("b", 8, 16)):
            a(f"                    let mut k = {k0};")
            a(f"                    while k < {k1} {{")
            a("                        let col = b * 256 + j * 16 + k;")
            a("                        let act = Simd::<i8, 32>::from_slice(")
            a("                            &at.qs[col * t_count + c * 32")
            a("                                ..col * t_count + c * 32 + 32]).cast::<i16>();")
            for i in range(R):
                a(f"                        acc_{acc}_{i} += act * Simd::splat(wc[{i}][j * 16 + k]);")
            a("                        k += 1;")
            a("                    }")
    else:
        # even k -> acc_a, odd k -> acc_b, one loop, step 2
        a("                    let mut k = 0;")
        a("                    while k < 16 {")
        for acc, dk in (("a", 0), ("b", 1)):
            a(f"                        let col{dk} = b * 256 + j * 16 + k + {dk};")
            a(f"                        let act{dk} = Simd::<i8, 32>::from_slice(")
            a(f"                            &at.qs[col{dk} * t_count + c * 32")
            a(f"                                ..col{dk} * t_count + c * 32 + 32]).cast::<i16>();")
            for i in range(R):
                a(f"                        acc_{acc}_{i} += act{dk} * Simd::splat(wc[{i}][j * 16 + k + {dk}]);")
        a("                        k += 2;")
        a("                    }")
    for i in range(R):
        a(f"                    let dvec_{i} = acc_a_{i}.cast::<i32>() + acc_b_{i}.cast::<i32>();")
        a(f"                    t_acc_{i} += dvec_{i} * Simd::splat(scales[{i}][j]);")
    a("                    j += 1;")
    a("                }")
    for i in range(R):
        if vecepilogue:
            # per-element same ops/order as scalar: ((at.d*ds)*t)+out
            a(f"                let dv = Simd::<f32, 32>::from_slice(")
            a("                    &at.d[b * t_count + c * 32..b * t_count + c * 32 + 32]);")
            a(f"                let ov = Simd::<f32, 32>::from_slice(")
            a(f"                    &out[(r + {i}) * t_count + c * 32..(r + {i}) * t_count + c * 32 + 32]);")
            a(f"                (ov + dv * Simd::splat(ds[{i}]) * t_acc_{i}.cast::<f32>())")
            a(f"                    .copy_to_slice(&mut out[(r + {i}) * t_count + c * 32..(r + {i}) * t_count + c * 32 + 32]);")
        else:
            a(f"                let t_lane = t_acc_{i}.to_array();")
            a("                let mut lane = 0;")
            a("                while lane < 32 {")
            a("                    let t = c * 32 + lane;")
            a(f"                    out[(r + {i}) * t_count + t] +=")
            a(f"                        at.d[b * t_count + t] * ds[{i}] * t_lane[lane] as f32;")
            a("                    lane += 1;")
            a("                }")
    a("                c += 1;")
    a("            }")
    a("            b += 1;")
    a("        }")
    a(f"        r += {R};")
    a("    }")
    a("}")
    a("")
    return s


out = ["// generated by gen.py -- do not edit", ""]
out += variant("q6_n4s", 4, unpack_scalar)
out += variant("q6_n4v", 4, unpack_vector)
out += variant("q6_n2v", 2, unpack_vector)
out += variant("q6_n8v", 8, unpack_vector)
out += variant("q6_n4vi", 4, unpack_vector, interleave=True)
out += variant("q6_n4v2", 4, unpack_vector, mimic=True)
out += variant("q6_n4v3", 4, unpack_vector, vecepilogue=True)
out += variant("q6_tlanev", 1, unpack_vector)
out += variant("q6_n4v4", 4, unpack_vector, mimic=True, vecepilogue=True)
out += variant("q6_n2v3", 2, unpack_vector, vecepilogue=True)
out += variant("q6_n8v3", 8, unpack_vector, vecepilogue=True)
out += variant("q6_n4s3", 4, unpack_scalar, vecepilogue=True)
out += variant("q6_tlanev3", 1, unpack_vector, vecepilogue=True)
out += variant("q6_n4vi3", 4, unpack_vector, interleave=True, vecepilogue=True)
out += variant("q6_n8vi3", 8, unpack_vector, interleave=True, vecepilogue=True)
out += variant("q6_n8v4", 8, unpack_vector, mimic=True, vecepilogue=True)
out += variant("q6_n16v3", 16, unpack_vector, vecepilogue=True)

import pathlib
pathlib.Path(__file__).with_name("variants.rt").write_text("\n".join(out) + "\n")
print(f"variants.rt: {len(out)} lines")

