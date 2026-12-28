#!/usr/bin/env python3
"""engine-v18-i16fix = engine-v17 + s181 i16 reduce wrap fix.

q4k_block_sm_simd summed 32 products (nibble [0,15] x Q8_K q
[-127,127]) in Simd<i16,32>.reduce_sum(): reachable |sum| =
32*15*127 = 60960 > i16 max, wraps (60960 -> -4576). No invariant
prevents it: quantize_block emits q=127 for a whole 32-subblock
(x = -max there, max element elsewhere in the 256 block) and
nibbles are raw weight bits. See test_bound.py.

Fix: split the subblock into two 16-lane i16 reduces, widened to
i32 before adding (same 16+16 shape as the repack/prefill Q4
kernels). Each half |sum| <= 16*15*127 = 30480 < 32767, exact.
Integer arithmetic only: bit-identical wherever v17 did not wrap.
Anchor-asserted; labelling banner v17 -> v18-i16fix.
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V17 = os.path.join(HERE, "..", "engine-v17", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")


def sub1(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new, 1)


def main():
    src = open(V17).read()
    v17_sha = hashlib.sha256(src.encode()).hexdigest()

    src = sub1(src, """/// Spike q4_simd4: reduce_sum per 32-subblock, M from bsums.
fn q4k_block_sm_simd(blk: &[u8], act: &Q8K) -> (i32, i32) {
    let mut s: i32 = 0;
    let mut m: i32 = 0;
    let mut group = 0;
    while group < 4 {
        let bytes = Simd::<u8, 32>::from_slice(&blk[16 + 32 * group..16 + 32 * group + 32]);
        let low = (bytes & Simd::splat(0x0f)).cast::<i16>();
        let high = (bytes >> Simd::splat(4)).cast::<i16>();
        let mut half = 0;
        while half < 2 {
            let j = 2 * group + half;
            let (scale, mn) = scale_min(&blk[4..16], j);
            let q4 = if half == 0 { low } else { high };
            let q8 = Simd::<i8, 32>::from_slice(&act.qs[32 * j..32 * j + 32]).cast::<i16>();
            s += scale * ((q4 * q8).reduce_sum() as i32);
            m += mn * (act.bsums[2 * j] as i32 + act.bsums[2 * j + 1] as i32);
            half += 1;
        }
        group += 1;
    }
    (s, m)
}""", """/// Spike q4_simd4, s181 i16fix: two 16-lane i16 reduces per
/// 32-subblock, widened to i32 before adding. A single 32-lane
/// i16 reduce wraps: nibble [0,15] x Q8_K q [-127,127] reaches
/// |sum| = 60960 > 32767 (q=127 x32 is quantizer-reachable).
/// Each 16-lane half |sum| <= 30480, exact. M from bsums.
fn q4k_block_sm_simd(blk: &[u8], act: &Q8K) -> (i32, i32) {
    let mut s: i32 = 0;
    let mut m: i32 = 0;
    let mut group = 0;
    while group < 4 {
        let bytes_a = Simd::<u8, 16>::from_slice(&blk[16 + 32 * group..16 + 32 * group + 16]);
        let bytes_b = Simd::<u8, 16>::from_slice(&blk[32 + 32 * group..32 + 32 * group + 16]);
        let low_a = (bytes_a & Simd::splat(0x0f)).cast::<i16>();
        let low_b = (bytes_b & Simd::splat(0x0f)).cast::<i16>();
        let high_a = (bytes_a >> Simd::splat(4)).cast::<i16>();
        let high_b = (bytes_b >> Simd::splat(4)).cast::<i16>();
        let mut half = 0;
        while half < 2 {
            let j = 2 * group + half;
            let (scale, mn) = scale_min(&blk[4..16], j);
            let q4_a = if half == 0 { low_a } else { high_a };
            let q4_b = if half == 0 { low_b } else { high_b };
            let q8_a = Simd::<i8, 16>::from_slice(&act.qs[32 * j..32 * j + 16]).cast::<i16>();
            let q8_b = Simd::<i8, 16>::from_slice(&act.qs[32 * j + 16..32 * j + 32]).cast::<i16>();
            s += scale * ((q4_a * q8_a).reduce_sum() as i32
                + (q4_b * q8_b).reduce_sum() as i32);
            m += mn * (act.bsums[2 * j] as i32 + act.bsums[2 * j + 1] as i32);
            half += 1;
        }
        group += 1;
    }
    (s, m)
}""", "q4k_block_sm_simd split-16 i16 reduce")

    src = sub1(src, 'println!("v17 attn={} debug={} chunk={} rope_table_bytes={}",',
               'println!("v18-i16fix attn={} debug={} chunk={} rope_table_bytes={}",',
               "banner v18-i16fix")
    assert "(q4 * q8).reduce_sum()" not in src
    assert "mul_add" not in src

    with open(OUT, "w") as f:
        f.write(src)
    print(f"engine.rt written: {len(src.splitlines())} lines")
    print(f"v17 sha256={v17_sha}")
    print(f"v18-i16fix sha256={hashlib.sha256(src.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
