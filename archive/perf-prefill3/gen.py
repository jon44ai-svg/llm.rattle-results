#!/usr/bin/env python3
"""Generate variants.rt: n4 Q4 prefill matmat (R=4, C=1, L=32,
perf-prefill2 q4_n4 shape verbatim) with ONLY the weight-unpack /
wu-domain changed per variant. Engine-v7 prefill unpack is scalar
`byte & 0x0f` / `byte >> 4` into wu [[u8;256];4], inner loop
`Simd::splat(wu[r][j*32+k] as i16)` -- unlike decode, there is no
Simd<u8> >> 4 here, so the decode x16 win does not transcribe
literally. Variants decompose the two places x16 could help:
(a) the unpack itself, (b) the inner splat load width.

  n4          control: scalar u8 unpack -> u8 wu (perf-prefill2)
  n4sx16      scalar i16-domain extract -> u8 wu (literal x16)
  n4vx16u8    vector i16-domain extract -> cast u8 -> u8 wu
  n4si16      scalar u8 extract -> i16 wu16 (isolates splat width)
  n4vx16i16   vector i16-domain extract -> i16 wu16, splat direct
  n4vx16i16g4 vx16i16 with the 4-group unpack loop unrolled

All variants: same integer accumulation order and f32 epilogue as
n4, so bit-identical by construction (checked in harness anyway).
"""

def unpack_lines(mode):
    """Lines inside the per-row (i) block, after scales/mins."""
    s = []
    if mode in ("n4", "n4sx16", "n4si16"):
        s.append("                let mut group = 0;")
        s.append("                while group < 4 {")
        s.append("                    let mut lane = 0;")
        s.append("                    while lane < 32 {")
        s.append("                        let byte = blk[16 + 32 * group + lane];")
        if mode == "n4":
            s.append("                        wu[i][64 * group + lane] = byte & 0x0f;")
            s.append("                        wu[i][64 * group + 32 + lane] = byte >> 4;")
        elif mode == "n4sx16":
            s.append("                        let v = byte as i16;")
            s.append("                        wu[i][64 * group + lane] = (v & 0x0f) as u8;")
            s.append("                        wu[i][64 * group + 32 + lane] = (v >> 4) as u8;")
        else:  # n4si16
            s.append("                        wu[i][64 * group + lane] = (byte & 0x0f) as i16;")
            s.append("                        wu[i][64 * group + 32 + lane] = (byte >> 4) as i16;")
        s.append("                        lane += 1;")
        s.append("                    }")
        s.append("                    group += 1;")
        s.append("                }")
    elif mode in ("n4vx16u8", "n4vx16i16"):
        cast = ".cast::<u8>()" if mode == "n4vx16u8" else ""
        s.append("                let mut group = 0;")
        s.append("                while group < 4 {")
        s.append("                    let v = Simd::<u8, 32>::from_slice(")
        s.append("                        &blk[16 + 32 * group..16 + 32 * group + 32])")
        s.append("                        .cast::<i16>();")
        s.append(f"                    (v & Simd::splat(0x0f)){cast}")
        s.append("                        .copy_to_slice(&mut wu[i][64 * group..64 * group + 32]);")
        s.append(f"                    (v >> Simd::splat(4)){cast}")
        s.append("                        .copy_to_slice(&mut wu[i][64 * group + 32..64 * group + 64]);")
        s.append("                    group += 1;")
        s.append("                }")
    elif mode == "n4vx16i16g4":
        for g in range(4):
            s.append(f"                let v{g} = Simd::<u8, 32>::from_slice(")
            s.append(f"                    &blk[{16 + 32*g}..{16 + 32*g + 32}]).cast::<i16>();")
            s.append(f"                (v{g} & Simd::splat(0x0f))")
            s.append(f"                    .copy_to_slice(&mut wu[i][{64*g}..{64*g + 32}]);")
            s.append(f"                (v{g} >> Simd::splat(4))")
            s.append(f"                    .copy_to_slice(&mut wu[i][{64*g + 32}..{64*g + 64}]);")
    else:
        raise ValueError(mode)
    return s


def q4_n4_variant(name, mode):
    i16_wu = mode in ("n4si16", "n4vx16i16", "n4vx16i16g4")
    wu_ty = "i16" if i16_wu else "u8"
    splat = (lambda r: f"Simd::splat(wu[{r}][j * 32 + k])") if i16_wu else \
            (lambda r: f"Simd::splat(wu[{r}][j * 32 + k] as i16)")
    s = []
    s.append(f"fn {name}(data: &[u8], rows: usize, cols: usize, at: &ActsT,")
    s.append("            at16: &Acts16, t_count: usize, out: &mut [f32]) {")
    s.append("    let _ = at16;")
    s.append("    let blocks = cols / 256;")
    s.append("    let mut i = 0;")
    s.append("    while i < out.len() { out[i] = 0.0; i += 1; }")
    s.append(f"    let mut wu = [[0{wu_ty}; 256]; 4];")
    s.append("    let mut r = 0;")
    s.append("    while r < rows {")
    s.append("        let mut b = 0;")
    s.append("        while b < blocks {")
    s.append("            let mut ds = [0.0f32; 4];")
    s.append("            let mut dmins = [0.0f32; 4];")
    s.append("            let mut scales = [[0i32; 8]; 4];")
    s.append("            let mut mns = [[0i32; 8]; 4];")
    s.append("            let mut i = 0;")
    s.append("            while i < 4 {")
    s.append("                let blk = &data[((r + i) * blocks + b) * 144")
    s.append("                    ..((r + i) * blocks + b + 1) * 144];")
    s.append("                ds[i] = f16_to_f32(u16_at(blk, 0));")
    s.append("                dmins[i] = f16_to_f32(u16_at(blk, 2));")
    s.append("                let mut j = 0;")
    s.append("                while j < 8 {")
    s.append("                    let (sc, mn) = q4k_scale_min(&blk[4..16], j);")
    s.append("                    scales[i][j] = sc; mns[i][j] = mn; j += 1;")
    s.append("                }")
    s.extend(unpack_lines(mode))
    s.append("                i += 1;")
    s.append("            }")
    s.append("            let mut c = 0;")
    s.append("            while c < t_count / 32 {")
    for rr in range(4):
        s.append(f"                let mut s_acc_{rr}_0 = Simd::<i32, 32>::splat(0);")
        s.append(f"                let mut m_acc_{rr}_0 = Simd::<i32, 32>::splat(0);")
    s.append("                let mut j = 0;")
    s.append("                while j < 8 {")
    for rr in range(4):
        s.append(f"                    let mut acc_a_{rr}_0 = Simd::<i16, 32>::splat(0);")
        s.append(f"                    let mut acc_b_{rr}_0 = Simd::<i16, 32>::splat(0);")
    for k0, k1, acc in [(0, 16, "a"), (16, 32, "b")]:
        s.append(f"                    let mut k = {k0};")
        s.append(f"                    while k < {k1} {{")
        s.append("                        let col = b * 256 + j * 32 + k;")
        s.append("                        let act_0 = Simd::<i8, 32>::from_slice(")
        s.append("                            &at.qs[col * t_count + c * 32 + 0..col * t_count + c * 32 + 0 + 32]).cast::<i16>();")
        for rr in range(4):
            s.append(f"                        acc_{acc}_{rr}_0 += act_0 * {splat(rr)};")
        s.append("                        k += 1;")
        s.append("                    }")
    for part in (0, 1):
        off = f"(b * 16 + 2 * j + {part}) * t_count + c * 32 + 0"
        s.append(f"                    let bs{part}_0 = Simd::<i16, 32>::from_slice(")
        s.append(f"                        &at.bsums[{off}..{off} + 32]).cast::<i32>();")
    s.append("                    let bs_0 = bs0_0 + bs1_0;")
    for rr in range(4):
        s.append(f"                    let dvec_{rr}_0 = acc_a_{rr}_0.cast::<i32>() + acc_b_{rr}_0.cast::<i32>();")
        s.append(f"                    s_acc_{rr}_0 += dvec_{rr}_0 * Simd::splat(scales[{rr}][j]);")
        s.append(f"                    m_acc_{rr}_0 += bs_0 * Simd::splat(mns[{rr}][j]);")
    s.append("                    j += 1;")
    s.append("                }")
    for rr in range(4):
        s.append(f"                let s_lane = s_acc_{rr}_0.to_array();")
        s.append(f"                let m_lane = m_acc_{rr}_0.to_array();")
        s.append("                let mut lane = 0;")
        s.append("                while lane < 32 {")
        s.append("                    let t = c * 32 + 0 + lane;")
        s.append(f"                    out[(r + {rr}) * t_count + t] += at.d[b * t_count + t] * (ds[{rr}] * s_lane[lane] as f32 - dmins[{rr}] * m_lane[lane] as f32);")
        s.append("                    lane += 1;")
        s.append("                }")
    s.append("                c += 1;")
    s.append("            }")
    s.append("            b += 1;")
    s.append("        }")
    s.append("        r += 4;")
    s.append("    }")
    s.append("}")
    s.append("")
    return "\n".join(s)


HEADER = """// ---- perf-prefill3 generated variants (gen.py) ----
// n4 Q4 prefill matmat, unpack/wu-domain variants only (see gen.py).

struct Acts16 { qs16: Vec<i16> }

fn widen_acts(at: &ActsT) -> Acts16 {
    let mut qs16 = vec![0i16; at.qs.len()];
    let mut i = 0;
    while i < at.qs.len() { qs16[i] = at.qs[i] as i16; i += 1; }
    Acts16 { qs16 }
}

"""

MODES = ["n4", "n4sx16", "n4vx16u8", "n4si16", "n4vx16i16", "n4vx16i16g4"]
parts = [HEADER] + [q4_n4_variant(f"q4_{m}", m) for m in MODES]

import pathlib
out = "\n".join(parts)
pathlib.Path(__file__).with_name("variants.rt").write_text(out)
print(f"variants.rt: {len(out.splitlines())} lines")
