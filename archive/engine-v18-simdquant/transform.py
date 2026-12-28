#!/usr/bin/env python3
"""engine-v18-simdquant = engine-v17 + SIMD quantize_block (s183).

Anchor transform: the v17 scalar quantize_block is kept verbatim
as quantize_block_scalar (reference), and quantize_block becomes
the Simd<f32,8> form from perf-q8quant's integration design:
abs+simd_max amax (4 accumulators), mask-scan first |x|==amax
(signed max, first-wins ties), mul+magic, lane cast to i32,
-12582912, simd_min 127, narrow i16->i8, bsums via i8x16
widen+reduce_sum. Bit-identical qs/bsums/d for finite x (magic-
added val is integer-valued in [2^23,2^24), so the cast is exact
and equals nearest_int's bit trick); micro.rt memcmp gate +
gen_sha 6f9867799d6f. No FMA. All call sites unchanged
(quantize_input / rmsnorm_quant_fused / quantize_repack).
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V17 = os.path.join(HERE, "..", "engine-v17", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")

SIMD = r'''
/// SIMD quantize_block (s183, perf-q8quant design): bit-identical
/// to quantize_block_scalar for finite x. amax via abs+simd_max,
/// signed max = first |x|==amax via mask scan (first-wins ties),
/// qs via mul+magic then lane cast (val integer-valued in
/// [2^23,2^24) so cast exact = nearest_int), clamp 127, narrow
/// i16->i8; bsums via i8x16 widen+reduce_sum. Rattle Simd has no
/// vector f32->i32 cast (core simd/casts.rt by_lane) and no public
/// f32-bits reinterpret, so the cast is per-lane scalar; see
/// README/micro.txt for the measured gap.
fn quantize_block(x: &[f32], out: &mut Q8K) {
    assert!(x.len() == 256);
    let mut a0 = Simd::<f32, 8>::splat(0.0);
    let mut a1 = Simd::<f32, 8>::splat(0.0);
    let mut a2 = Simd::<f32, 8>::splat(0.0);
    let mut a3 = Simd::<f32, 8>::splat(0.0);
    let mut j = 0;
    while j < 256 {
        a0 = a0.simd_max(Simd::<f32, 8>::from_slice(&x[j..j + 8]).abs());
        a1 = a1.simd_max(Simd::<f32, 8>::from_slice(&x[j + 8..j + 16]).abs());
        a2 = a2.simd_max(Simd::<f32, 8>::from_slice(&x[j + 16..j + 24]).abs());
        a3 = a3.simd_max(Simd::<f32, 8>::from_slice(&x[j + 24..j + 32]).abs());
        j += 32;
    }
    let av = a0.simd_max(a1).simd_max(a2.simd_max(a3)).to_array();
    let mut amax: f32 = 0.0;
    let mut k = 0;
    while k < 8 {
        if av[k] > amax {
            amax = av[k];
        }
        k += 1;
    }
    if amax == 0.0 {
        out.d = 0.0;
        out.qs = [0i8; 256];
        out.bsums = [0i16; 16];
        return;
    }
    let avx = Simd::<f32, 8>::splat(amax);
    let mut max: f32 = 0.0;
    let mut j = 0;
    while j < 256 {
        let bits = Simd::<f32, 8>::from_slice(&x[j..j + 8])
            .abs()
            .simd_eq(avx)
            .to_bitmask();
        if bits != 0 {
            max = x[j + bits.trailing_zeros() as usize];
            break;
        }
        j += 8;
    }
    let iscale = -127.0f32 / max;
    let iv = Simd::<f32, 8>::splat(iscale);
    let magic = Simd::<f32, 8>::splat(12582912.0f32);
    let sub = Simd::<i32, 8>::splat(12582912);
    let cap = Simd::<i32, 8>::splat(127);
    let mut j = 0;
    while j < 256 {
        let mut c = 0;
        while c < 4 {
            let at = j + c * 8;
            let a = (Simd::<f32, 8>::from_slice(&x[at..at + 8]) * iv + magic)
                .to_array();
            let v = Simd::<i32, 8>::from_array([
                a[0] as i32, a[1] as i32, a[2] as i32, a[3] as i32,
                a[4] as i32, a[5] as i32, a[6] as i32, a[7] as i32,
            ]) - sub;
            v.simd_min(cap)
                .cast::<i16>()
                .cast::<i8>()
                .copy_to_slice(&mut out.qs[at..at + 8]);
            c += 1;
        }
        j += 32;
    }
    let mut b = 0;
    while b < 16 {
        out.bsums[b] =
            Simd::<i8, 16>::from_slice(&out.qs[b * 16..b * 16 + 16])
                .cast::<i16>()
                .reduce_sum();
        b += 1;
    }
    out.d = 1.0f32 / iscale;
}
'''


def sub1(src, old, new, what):
    assert src.count(old) == 1, f"anchor {what}: count {src.count(old)}"
    return src.replace(old, new)


def main():
    with open(V17) as f:
        src = f.read()
    v17_lines = len(src.splitlines())
    v17_sha = hashlib.sha256(src.encode()).hexdigest()

    # Rename scalar quantize_block -> reference, insert SIMD form
    # right after it (before quantize_row).
    src = sub1(src, "fn quantize_block(x: &[f32], out: &mut Q8K) {",
               "fn quantize_block_scalar(x: &[f32], out: &mut Q8K) {",
               "scalar rename")
    src = sub1(src, "\nfn quantize_row(x: &[f32], out: &mut [Q8K]) {",
               SIMD + "\nfn quantize_row(x: &[f32], out: &mut [Q8K]) {",
               "simd insert")
    src = sub1(src, 'println!("v17 attn={} debug={} chunk={} rope_table_bytes={}",',
               'println!("v18simdquant attn={} debug={} chunk={} rope_table_bytes={}",',
               "banner")
    assert "mul_add" not in src
    assert src.count("fn quantize_block(x:") == 1
    assert src.count("fn quantize_block_scalar(x:") == 1
    # call sites unchanged: quantize_row + 2 direct callers
    assert src.count("quantize_block(&") == 3, src.count("quantize_block(&")

    with open(OUT, "w") as f:
        f.write(src)
    print(f"engine.rt written: {len(src.splitlines())} lines "
          f"(v17 {v17_lines})")
    print(f"v17 sha256={v17_sha}")
    print(f"v18 sha256={hashlib.sha256(src.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
