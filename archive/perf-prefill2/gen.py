#!/usr/bin/env python3
"""Generate variants.rt: named-accumulator tlane kernels.

Params: R row tile, C token chunks per pass (C*L tokens/pass),
L SIMD lanes (=tokens), mode i32|f32sm|f32out (Q4) / i32|f32 (Q6),
a16 = pre-widened i16 activations, touch = software-prefetch loads.
All new kernels precompute scales/mins once per (row-tile, block)
(v1 tlane4 re-extracts per token chunk); n4 is the control for
named+precompute vs v1 array tlane4.
"""

def q4(name, R, C, L, mode="i32", a16=False, touch=False):
    s = []
    s.append(f"fn {name}(data: &[u8], rows: usize, cols: usize, at: &ActsT,")
    s.append(f"            at16: &Acts16, t_count: usize, out: &mut [f32]) {{")
    if not a16:
        s.append("    let _ = at16;")
    s.append("    let blocks = cols / 256;")
    s.append("    let mut i = 0;")
    s.append("    while i < out.len() { out[i] = 0.0; i += 1; }")
    s.append(f"    let mut wu = [[0u8; 256]; {R}];")
    s.append("    let mut r = 0;")
    s.append("    while r < rows {")
    s.append("        let mut b = 0;")
    s.append("        while b < blocks {")
    s.append(f"            let mut ds = [0.0f32; {R}];")
    s.append(f"            let mut dmins = [0.0f32; {R}];")
    s.append(f"            let mut scales = [[0i32; 8]; {R}];")
    s.append(f"            let mut mns = [[0i32; 8]; {R}];")
    s.append("            let mut i = 0;")
    s.append(f"            while i < {R} {{")
    s.append("                let blk = &data[((r + i) * blocks + b) * 144")
    s.append("                    ..((r + i) * blocks + b + 1) * 144];")
    s.append("                ds[i] = f16_to_f32(u16_at(blk, 0));")
    s.append("                dmins[i] = f16_to_f32(u16_at(blk, 2));")
    s.append("                let mut j = 0;")
    s.append("                while j < 8 {")
    s.append("                    let (sc, mn) = q4k_scale_min(&blk[4..16], j);")
    s.append("                    scales[i][j] = sc; mns[i][j] = mn; j += 1;")
    s.append("                }")
    s.append("                let mut group = 0;")
    s.append("                while group < 4 {")
    s.append("                    let mut lane = 0;")
    s.append("                    while lane < 32 {")
    s.append("                        let byte = blk[16 + 32 * group + lane];")
    s.append("                        wu[i][64 * group + lane] = byte & 0x0f;")
    s.append("                        wu[i][64 * group + 32 + lane] = byte >> 4;")
    s.append("                        lane += 1;")
    s.append("                    }")
    s.append("                    group += 1;")
    s.append("                }")
    s.append("                i += 1;")
    s.append("            }")
    if touch:
        # No prefetch intrinsic in core::hint (only black_box/spin_loop);
        # early-load touch of next row tiles' weight blocks + next
        # activation block, kept alive with black_box.
        s.append(f"            if r + {R} < rows {{")
        s.append(f"                let nb = ((r + {R}) * blocks + b) * 144;")
        s.append("                std::hint::black_box(data[nb]);")
        s.append("                std::hint::black_box(data[nb + 72]);")
        s.append(f"                let nb2 = ((r + {2*R}) * blocks + b) * 144;")
        s.append(f"                if r + {2*R} < rows {{")
        s.append("                    std::hint::black_box(data[nb2]);")
        s.append("                    std::hint::black_box(data[nb2 + 72]);")
        s.append("                }")
        s.append("            }")
        s.append("            if b + 1 < blocks {")
        s.append("                std::hint::black_box(at.qs[(b + 1) * 256 * t_count]);")
        s.append("            }")
    s.append("            let mut c = 0;")
    s.append(f"            while c < t_count / {L*C} {{")
    for rr in range(R):
        for cc in range(C):
            if mode == "i32":
                s.append(f"                let mut s_acc_{rr}_{cc} = Simd::<i32, {L}>::splat(0);")
                s.append(f"                let mut m_acc_{rr}_{cc} = Simd::<i32, {L}>::splat(0);")
            elif mode == "f32sm":
                s.append(f"                let mut s_acc_{rr}_{cc} = Simd::<f32, {L}>::splat(0.0);")
                s.append(f"                let mut m_acc_{rr}_{cc} = Simd::<f32, {L}>::splat(0.0);")
            else:
                s.append(f"                let mut o_acc_{rr}_{cc} = Simd::<f32, {L}>::splat(0.0);")
    if mode == "f32out":
        for cc in range(C):
            s.append(f"                let atd_{cc} = Simd::<f32, {L}>::from_slice(")
            s.append(f"                    &at.d[b * t_count + c * {L*C} + {cc*L}")
            s.append(f"                        ..b * t_count + c * {L*C} + {cc*L} + {L}]);")
    s.append("                let mut j = 0;")
    s.append("                while j < 8 {")
    for rr in range(R):
        for cc in range(C):
            s.append(f"                    let mut acc_a_{rr}_{cc} = Simd::<i16, {L}>::splat(0);")
            s.append(f"                    let mut acc_b_{rr}_{cc} = Simd::<i16, {L}>::splat(0);")
    for half, (k0, k1, acc) in enumerate([(0, 16, "a"), (16, 32, "b")]):
        s.append(f"                    let mut k = {k0};")
        s.append(f"                    while k < {k1} {{")
        s.append("                        let col = b * 256 + j * 32 + k;")
        for cc in range(C):
            off = f"col * t_count + c * {L*C} + {cc*L}"
            if a16:
                s.append(f"                        let act_{cc} = Simd::<i16, {L}>::from_slice(")
                s.append(f"                            &at16.qs16[{off}..{off} + {L}]);")
            else:
                s.append(f"                        let act_{cc} = Simd::<i8, {L}>::from_slice(")
                s.append(f"                            &at.qs[{off}..{off} + {L}]).cast::<i16>();")
        for rr in range(R):
            for cc in range(C):
                s.append(f"                        acc_{acc}_{rr}_{cc} += act_{cc} * Simd::splat(wu[{rr}][j * 32 + k] as i16);")
        s.append("                        k += 1;")
        s.append("                    }")
    for cc in range(C):
        for part in (0, 1):
            off = f"(b * 16 + 2 * j + {part}) * t_count + c * {L*C} + {cc*L}"
            s.append(f"                    let bs{part}_{cc} = Simd::<i16, {L}>::from_slice(")
            s.append(f"                        &at.bsums[{off}..{off} + {L}]).cast::<i32>();")
        if mode == "i32":
            s.append(f"                    let bs_{cc} = bs0_{cc} + bs1_{cc};")
        else:
            s.append(f"                    let bs_{cc} = (bs0_{cc} + bs1_{cc}).cast::<f32>();")
    for rr in range(R):
        for cc in range(C):
            s.append(f"                    let dvec_{rr}_{cc} = acc_a_{rr}_{cc}.cast::<i32>() + acc_b_{rr}_{cc}.cast::<i32>();")
            if mode == "i32":
                s.append(f"                    s_acc_{rr}_{cc} += dvec_{rr}_{cc} * Simd::splat(scales[{rr}][j]);")
                s.append(f"                    m_acc_{rr}_{cc} += bs_{cc} * Simd::splat(mns[{rr}][j]);")
            elif mode == "f32sm":
                s.append(f"                    s_acc_{rr}_{cc} += dvec_{rr}_{cc}.cast::<f32>() * Simd::splat(scales[{rr}][j] as f32);")
                s.append(f"                    m_acc_{rr}_{cc} += bs_{cc} * Simd::splat(mns[{rr}][j] as f32);")
            else:
                s.append(f"                    o_acc_{rr}_{cc} += atd_{cc} * (Simd::splat(ds[{rr}] * scales[{rr}][j] as f32) * dvec_{rr}_{cc}.cast::<f32>() - Simd::splat(dmins[{rr}] * mns[{rr}][j] as f32) * bs_{cc});")
    s.append("                    j += 1;")
    s.append("                }")
    for rr in range(R):
        for cc in range(C):
            if mode == "f32out":
                s.append(f"                let o_lane = o_acc_{rr}_{cc}.to_array();")
                s.append("                let mut lane = 0;")
                s.append(f"                while lane < {L} {{")
                s.append(f"                    out[(r + {rr}) * t_count + c * {L*C} + {cc*L} + lane] += o_lane[lane];")
                s.append("                    lane += 1;")
                s.append("                }")
            else:
                s.append(f"                let s_lane = s_acc_{rr}_{cc}.to_array();")
                s.append(f"                let m_lane = m_acc_{rr}_{cc}.to_array();")
                s.append("                let mut lane = 0;")
                s.append(f"                while lane < {L} {{")
                s.append(f"                    let t = c * {L*C} + {cc*L} + lane;")
                if mode == "i32":
                    s.append(f"                    out[(r + {rr}) * t_count + t] += at.d[b * t_count + t] * (ds[{rr}] * s_lane[lane] as f32 - dmins[{rr}] * m_lane[lane] as f32);")
                else:
                    s.append(f"                    out[(r + {rr}) * t_count + t] += at.d[b * t_count + t] * (ds[{rr}] * s_lane[lane] - dmins[{rr}] * m_lane[lane]);")
                s.append("                    lane += 1;")
                s.append("                }")
    s.append("                c += 1;")
    s.append("            }")
    s.append("            b += 1;")
    s.append("        }")
    s.append(f"        r += {R};")
    s.append("    }")
    s.append("}")
    s.append("")
    return "\n".join(s)


def q6(name, R, C, L, mode="i32", a16=False, bb=False):
    s = []
    s.append(f"fn {name}(data: &[u8], rows: usize, cols: usize, at: &ActsT,")
    s.append(f"            at16: &Acts16, t_count: usize, out: &mut [f32]) {{")
    if not a16:
        s.append("    let _ = at16;")
    s.append("    let blocks = cols / 256;")
    s.append("    let mut i = 0;")
    s.append("    while i < out.len() { out[i] = 0.0; i += 1; }")
    s.append(f"    let mut wc = [[0i8; 256]; {R}];")
    s.append("    let mut r = 0;")
    s.append("    while r < rows {")
    s.append("        let mut b = 0;")
    s.append("        while b < blocks {")
    s.append(f"            let mut ds = [0.0f32; {R}];")
    s.append(f"            let mut scales = [[0i32; 16]; {R}];")
    s.append("            let mut i = 0;")
    s.append(f"            while i < {R} {{")
    s.append("                let blk = &data[((r + i) * blocks + b) * 210")
    s.append("                    ..((r + i) * blocks + b + 1) * 210];")
    s.append("                ds[i] = f16_to_f32(u16_at(blk, 208));")
    s.append("                let mut j = 0;")
    s.append("                while j < 16 { scales[i][j] = blk[192 + j] as i8 as i32; j += 1; }")
    s.append("                let mut half = 0;")
    s.append("                while half < 2 {")
    s.append("                    let mut quad = 0;")
    s.append("                    while quad < 4 {")
    s.append("                        let (ql_off, low_shift, qh_shift) = match quad {")
    s.append("                            0 => (64 * half, 0u32, 0u32),")
    s.append("                            1 => (64 * half + 32, 0u32, 2u32),")
    s.append("                            2 => (64 * half, 4u32, 4u32),")
    s.append("                            _ => (64 * half + 32, 4u32, 6u32),")
    s.append("                        };")
    s.append("                        let mut lane = 0;")
    s.append("                        while lane < 32 {")
    s.append("                            let low = (blk[ql_off + lane] >> low_shift) & 0x0f;")
    s.append("                            let high = (blk[128 + 32 * half + lane] >> qh_shift) & 3;")
    s.append("                            wc[i][128 * half + 32 * quad + lane] =")
    s.append("                                ((low | (high << 4)) as i32 - 32) as i8;")
    s.append("                            lane += 1;")
    s.append("                        }")
    s.append("                        quad += 1;")
    s.append("                    }")
    s.append("                    half += 1;")
    s.append("                }")
    s.append("                i += 1;")
    s.append("            }")
    s.append("            let mut c = 0;")
    s.append(f"            while c < t_count / {L*C} {{")
    for rr in range(R):
        for cc in range(C):
            if mode == "i32":
                s.append(f"                let mut t_acc_{rr}_{cc} = Simd::<i32, {L}>::splat(0);")
            else:
                s.append(f"                let mut t_acc_{rr}_{cc} = Simd::<f32, {L}>::splat(0.0);")
    s.append("                let mut j = 0;")
    if bb:
        s.append("                let groups = std::hint::black_box(16usize);")
        s.append("                while j < groups {")
    else:
        s.append("                while j < 16 {")
    for rr in range(R):
        for cc in range(C):
            s.append(f"                    let mut acc_a_{rr}_{cc} = Simd::<i16, {L}>::splat(0);")
            s.append(f"                    let mut acc_b_{rr}_{cc} = Simd::<i16, {L}>::splat(0);")
    for k0, k1, acc in [(0, 8, "a"), (8, 16, "b")]:
        s.append(f"                    let mut k = {k0};")
        s.append(f"                    while k < {k1} {{")
        s.append("                        let col = b * 256 + j * 16 + k;")
        for cc in range(C):
            off = f"col * t_count + c * {L*C} + {cc*L}"
            if a16:
                s.append(f"                        let act_{cc} = Simd::<i16, {L}>::from_slice(")
                s.append(f"                            &at16.qs16[{off}..{off} + {L}]);")
            else:
                s.append(f"                        let act_{cc} = Simd::<i8, {L}>::from_slice(")
                s.append(f"                            &at.qs[{off}..{off} + {L}]).cast::<i16>();")
        for rr in range(R):
            for cc in range(C):
                s.append(f"                        acc_{acc}_{rr}_{cc} += act_{cc} * Simd::splat(wc[{rr}][j * 16 + k] as i16);")
        s.append("                        k += 1;")
        s.append("                    }")
    for rr in range(R):
        for cc in range(C):
            s.append(f"                    let dvec_{rr}_{cc} = acc_a_{rr}_{cc}.cast::<i32>() + acc_b_{rr}_{cc}.cast::<i32>();")
            if mode == "i32":
                s.append(f"                    t_acc_{rr}_{cc} += dvec_{rr}_{cc} * Simd::splat(scales[{rr}][j]);")
            else:
                s.append(f"                    t_acc_{rr}_{cc} += dvec_{rr}_{cc}.cast::<f32>() * Simd::splat(scales[{rr}][j] as f32);")
    s.append("                    j += 1;")
    s.append("                }")
    for rr in range(R):
        for cc in range(C):
            s.append(f"                let t_lane = t_acc_{rr}_{cc}.to_array();")
            s.append("                let mut lane = 0;")
            s.append(f"                while lane < {L} {{")
            s.append(f"                    let t = c * {L*C} + {cc*L} + lane;")
            if mode == "i32":
                s.append(f"                    out[(r + {rr}) * t_count + t] += at.d[b * t_count + t] * ds[{rr}] * t_lane[lane] as f32;")
            else:
                s.append(f"                    out[(r + {rr}) * t_count + t] += at.d[b * t_count + t] * ds[{rr}] * t_lane[lane];")
            s.append("                    lane += 1;")
            s.append("                }")
    s.append("                c += 1;")
    s.append("            }")
    s.append("            b += 1;")
    s.append("        }")
    s.append(f"        r += {R};")
    s.append("    }")
    s.append("}")
    s.append("")
    return "\n".join(s)


HEADER = """// ---- perf-prefill2 generated variants (gen.py) ----
// Named accumulators (no array indexing in inner loop), scales/mins
// precomputed per (row-tile, block). n4 = control vs v1 tlane4.
// a16: activations pre-widened to i16 (widen cost outside timing,
// measured separately). touch: software-prefetch early loads --
// core::hint has NO prefetch intrinsic (black_box/spin_loop only).

struct Acts16 { qs16: Vec<i16> }

fn widen_acts(at: &ActsT) -> Acts16 {
    let mut qs16 = vec![0i16; at.qs.len()];
    let mut i = 0;
    while i < at.qs.len() { qs16[i] = at.qs[i] as i16; i += 1; }
    Acts16 { qs16 }
}

"""

parts = [HEADER]
# Q4: (a) R8, (b) 64tok/pass, (c) dual chunk, (d) f32, (e) touch, extras l16/a16
parts.append(q4("q4_n4", 4, 1, 32))
parts.append(q4("q4_n8", 8, 1, 32))
parts.append(q4("q4_n4d", 4, 2, 32))
parts.append(q4("q4_n2d", 2, 2, 32))
parts.append(q4("q4_n4f", 4, 1, 32, mode="f32sm"))
parts.append(q4("q4_n4fo", 4, 1, 32, mode="f32out"))
parts.append(q4("q4_n4l16", 4, 1, 16))
parts.append(q4("q4_n8l16", 8, 1, 16))
parts.append(q4("q4_n4a16", 4, 1, 32, a16=True))
parts.append(q4("q4_n4touch", 4, 1, 32, touch=True))
parts.append(q4("q4_n4da16", 4, 2, 32, a16=True))
# Q6
parts.append(q6("q6_n2", 2, 1, 32))
parts.append(q6("q6_n4", 4, 1, 32))
parts.append(q6("q6_n1d", 1, 2, 32))
parts.append(q6("q6_n2d", 2, 2, 32))
parts.append(q6("q6_n1f", 1, 1, 32, mode="f32"))
parts.append(q6("q6_n2f", 2, 1, 32, mode="f32"))
parts.append(q6("q6_n1l16", 1, 1, 16))
parts.append(q6("q6_n2l16", 2, 1, 16))
parts.append(q6("q6_n4l16", 4, 1, 16))
parts.append(q6("q6_n2a16", 2, 1, 32, a16=True))
parts.append(q6("q6_n2bb", 2, 1, 32, bb=True))

import pathlib
out = "\n".join(parts)
pathlib.Path(__file__).with_name("variants.rt").write_text(out)
print(f"variants.rt: {len(out.splitlines())} lines")
