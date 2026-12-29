#!/usr/bin/env python3
"""s709: derive candidate engine.rt from shipped engine-v20-residue.

Exact diet bundle (see README hypotheses): quantize_block guard-merge
+ f32x16 widen + direct-write token-major, silu 4-unroll + exact
g>=17 shortcut, qk cos/sin+norm preload. Anchor-asserted: fails loud
on drift. Usage: transform.py SRC_ENGINE_RT DST_ENGINE_RT
"""
import os
import sys

QUANT_NEW = '''/// s709 quantize_block diet: bit-identical outputs to the shipped
/// s183 SIMD form. Finite guard merged into the amax pass
/// ((x*0).simd_eq(0) bitmask, same fail semantics: inf/NaN give
/// NaN != 0), passes widened f32x8 -> f32x16 (per-lane identical,
/// amax exact/order-free for finite x, signed max still first
/// |x|==amax), direct-write qs/bsums slices so token-major
/// quantize drops the tmp Q8K copy. Returns d.
fn quantize_block_to(x: &[f32], qs: &mut [i8],
                     bsums: &mut [i16]) -> f32 {
    assert!(x.len() == 256);
    assert!(qs.len() == 256);
    assert!(bsums.len() == 16);
    let zero = Simd::<f32, 16>::splat(0.0);
    let mut a0 = zero;
    let mut a1 = zero;
    let mut j = 0;
    while j < 256 {
        let v0 = Simd::<f32, 16>::from_slice(&x[j..j + 16]);
        let v1 = Simd::<f32, 16>::from_slice(&x[j + 16..j + 32]);
        // P0 #1 H, finite half (merged guard, s709).
        if (v0 * zero).simd_eq(zero).to_bitmask() != 0xffff
            || (v1 * zero).simd_eq(zero).to_bitmask() != 0xffff {
            fail(format!("guard: quantize_block activation not finite"));
        }
        a0 = a0.simd_max(v0.abs());
        a1 = a1.simd_max(v1.abs());
        j += 32;
    }
    let av = a0.simd_max(a1).to_array();
    let mut amax: f32 = 0.0;
    let mut k = 0;
    while k < 16 {
        if av[k] > amax {
            amax = av[k];
        }
        k += 1;
    }
    if amax == 0.0 {
        let mut i = 0;
        while i < 256 {
            Simd::<i8, 32>::splat(0)
                .copy_to_slice(&mut qs[i..i + 32]);
            i += 32;
        }
        Simd::<i16, 16>::splat(0).copy_to_slice(&mut bsums[0..16]);
        return 0.0;
    }
    // P0 #1 H, tiny half: amax == 0 or >= 2^-121 (s174).
    if amax < 3.7615819e-37 {
        fail(format!("guard: quantize_block amax tiny nonzero"));
    }
    let avx = Simd::<f32, 16>::splat(amax);
    let mut max: f32 = 0.0;
    let mut j = 0;
    while j < 256 {
        let bits = Simd::<f32, 16>::from_slice(&x[j..j + 16])
            .abs()
            .simd_eq(avx)
            .to_bitmask();
        if bits != 0 {
            max = x[j + bits.trailing_zeros() as usize];
            break;
        }
        j += 16;
    }
    let iscale = -127.0f32 / max;
    let iv = Simd::<f32, 16>::splat(iscale);
    let magic = Simd::<f32, 16>::splat(12582912.0f32);
    let sub = Simd::<i32, 16>::splat(12582912);
    let cap = Simd::<i32, 16>::splat(127);
    let mut j = 0;
    while j < 256 {
        let mut c = 0;
        while c < 2 {
            let at = j + c * 16;
            let a = (Simd::<f32, 16>::from_slice(&x[at..at + 16])
                * iv + magic).to_array();
            let v = Simd::<i32, 16>::from_array([
                a[0] as i32, a[1] as i32, a[2] as i32, a[3] as i32,
                a[4] as i32, a[5] as i32, a[6] as i32, a[7] as i32,
                a[8] as i32, a[9] as i32, a[10] as i32, a[11] as i32,
                a[12] as i32, a[13] as i32, a[14] as i32, a[15] as i32,
            ]) - sub;
            v.simd_min(cap)
                .cast::<i16>()
                .cast::<i8>()
                .copy_to_slice(&mut qs[at..at + 16]);
            c += 1;
        }
        j += 32;
    }
    let mut b = 0;
    while b < 16 {
        bsums[b] =
            Simd::<i8, 16>::from_slice(&qs[b * 16..b * 16 + 16])
                .cast::<i16>()
                .reduce_sum();
        b += 1;
    }
    1.0f32 / iscale
}

/// SIMD quantize_block (s183 form, s709 diet body): bit-identical
/// to quantize_block_scalar for finite x; see quantize_block_to.
fn quantize_block(x: &[f32], out: &mut Q8K) {
    out.d = quantize_block_to(x, &mut out.qs, &mut out.bsums);
}

'''

TM_NEW = '''/// s709: same quantize_block outputs as quantize_repack,
/// written token-major directly into tm (no tmp Q8K copy);
/// tail lanes t>=n zeroed exactly as quantize_repack zeroes
/// them. Bit-identical acts.
fn quantize_token_major(x: &[f32], n: usize, t_count: usize,
                        cols: usize, tm: &mut ActsTM,
                        stats: &mut QuantStats) {
    assert!(cols % 256 == 0);
    let blocks = cols / 256;
    let t0 = Instant::now();
    let mut t = 0;
    while t < t_count {
        let mut b = 0;
        while b < blocks {
            let dst = t * cols + b * 256;
            let bdst = (t * blocks + b) * 16;
            if t < n {
                let d = quantize_block_to(
                    &x[t * cols + b * 256..t * cols + (b + 1) * 256],
                    &mut tm.qs[dst..dst + 256],
                    &mut tm.bsums[bdst..bdst + 16]);
                tm.ad[t * blocks + b] = d;
            } else {
                tm.ad[t * blocks + b] = 0.0;
                let mut i = 0;
                while i < 256 {
                    Simd::<i8, 32>::splat(0).copy_to_slice(
                        &mut tm.qs[dst + i..dst + i + 32]);
                    i += 32;
                }
                Simd::<i16, 16>::splat(0).copy_to_slice(
                    &mut tm.bsums[bdst..bdst + 16]);
            }
            b += 1;
        }
        t += 1;
    }
    tm.cols = cols;
    tm.t_count = t_count;
    stats.ns += t0.elapsed().as_nanos();
    stats.calls += n;
    stats.blocks += n * blocks;
}

'''

SILU_OLD = '''                t = 0;
                while t < n {
                    i = 0;
                    while i < ffn {
                        let g = gate_c[t * ffn + i];
                        act_c[t * ffn + i] =
                            (g / (1.0 + (-g).exp())) * act_c[t * ffn + i];
                        i += 1;
                    }
                    t += 1;
                }'''

SILU_NEW = '''                // s709 silu diet: 4-wide unroll (independent exp
                // chains, same f32 expression per element) +
                // exact g>=17 shortcut (exp(-g) < 2^-24, so
                // 1.0+exp(-g) == 1.0 exactly and g*up is
                // bit-identical). NOT fused with quantize
                // (DEAD-ENDS #3 form stays closed).
                t = 0;
                while t < n {
                    let base = t * ffn;
                    i = 0;
                    while i + 4 <= ffn {
                        let g0 = gate_c[base + i];
                        let g1 = gate_c[base + i + 1];
                        let g2 = gate_c[base + i + 2];
                        let g3 = gate_c[base + i + 3];
                        let u0 = act_c[base + i];
                        let u1 = act_c[base + i + 1];
                        let u2 = act_c[base + i + 2];
                        let u3 = act_c[base + i + 3];
                        act_c[base + i] = if g0 >= 17.0 { g0 * u0 }
                            else { (g0 / (1.0 + (-g0).exp())) * u0 };
                        act_c[base + i + 1] = if g1 >= 17.0 { g1 * u1 }
                            else { (g1 / (1.0 + (-g1).exp())) * u1 };
                        act_c[base + i + 2] = if g2 >= 17.0 { g2 * u2 }
                            else { (g2 / (1.0 + (-g2).exp())) * u2 };
                        act_c[base + i + 3] = if g3 >= 17.0 { g3 * u3 }
                            else { (g3 / (1.0 + (-g3).exp())) * u3 };
                        i += 4;
                    }
                    while i < ffn {
                        let g = gate_c[base + i];
                        act_c[base + i] = if g >= 17.0 {
                            g * act_c[base + i]
                        } else {
                            (g / (1.0 + (-g).exp())) * act_c[base + i]
                        };
                        i += 1;
                    }
                    t += 1;
                }'''


def replace_span(src, start_marker, end_marker, new):
    a = src.index(start_marker)
    b = src.index(end_marker, a)
    return src[:a] + new + src[b:]


def main():
    src = open(sys.argv[1]).read()
    out = src
    # 1. quantize_block -> quantize_block_to + wrapper
    out = replace_span(out, "/// SIMD quantize_block (s183",
                       "fn quantize_row", QUANT_NEW)
    # 2. quantize_token_major direct-write
    out = replace_span(out, "/// s675: same quantize_block outputs",
                       "/// s675: would matmat_any", TM_NEW)
    # 3. silu prefill loop
    assert out.count(SILU_OLD) == 1, "silu anchor drift"
    out = out.replace(SILU_OLD, SILU_NEW)
    # 4. qk cos/sin + norm preload (d==128 path); H6 ablation
    # S709_SKIP_QK=1 keeps shipped qk (spill suspect on AVX2).
    if os.environ.get("S709_SKIP_QK") == "1":
        assert out != src
        open(sys.argv[2], "w").write(out)
        print(f"s709 transform ok (skip qk): {len(src)} -> {len(out)} bytes")
        return
    anchor = "    let half = 64usize;\n    let mut j = 0;\n    while j < nq {"
    assert out.count(anchor) == 1, "qk anchor drift"
    preload = """    let half = 64usize;
    // s709 qk diet: cos/sin for this pos loaded once, reused
    // across all Q+K heads (same values); norm vectors once
    // per phase. ss order per head unchanged (bit-identical).
    let cosv = [
        Simd::<f32, 16>::from_slice(&cos[pos * half..pos * half + 16]),
        Simd::<f32, 16>::from_slice(
            &cos[pos * half + 16..pos * half + 32]),
        Simd::<f32, 16>::from_slice(
            &cos[pos * half + 32..pos * half + 48]),
        Simd::<f32, 16>::from_slice(
            &cos[pos * half + 48..pos * half + 64]),
    ];
    let sinv = [
        Simd::<f32, 16>::from_slice(&sin[pos * half..pos * half + 16]),
        Simd::<f32, 16>::from_slice(
            &sin[pos * half + 16..pos * half + 32]),
        Simd::<f32, 16>::from_slice(
            &sin[pos * half + 32..pos * half + 48]),
        Simd::<f32, 16>::from_slice(
            &sin[pos * half + 48..pos * half + 64]),
    ];
    let qnv = [
        Simd::<f32, 16>::from_slice(&q_norm[0..16]),
        Simd::<f32, 16>::from_slice(&q_norm[16..32]),
        Simd::<f32, 16>::from_slice(&q_norm[32..48]),
        Simd::<f32, 16>::from_slice(&q_norm[48..64]),
        Simd::<f32, 16>::from_slice(&q_norm[64..80]),
        Simd::<f32, 16>::from_slice(&q_norm[80..96]),
        Simd::<f32, 16>::from_slice(&q_norm[96..112]),
        Simd::<f32, 16>::from_slice(&q_norm[112..128]),
    ];
    let knv = [
        Simd::<f32, 16>::from_slice(&k_norm[0..16]),
        Simd::<f32, 16>::from_slice(&k_norm[16..32]),
        Simd::<f32, 16>::from_slice(&k_norm[32..48]),
        Simd::<f32, 16>::from_slice(&k_norm[48..64]),
        Simd::<f32, 16>::from_slice(&k_norm[64..80]),
        Simd::<f32, 16>::from_slice(&k_norm[80..96]),
        Simd::<f32, 16>::from_slice(&k_norm[96..112]),
        Simd::<f32, 16>::from_slice(&k_norm[112..128]),
    ];
    let mut j = 0;
    while j < nq {"""
    out = out.replace(anchor, preload)
    # Q head inner loads -> preloaded vectors
    q_old = """            let an = a * Simd::<f32, 16>::from_slice(&q_norm[c..c + 16]) * inv;
            let bn = b * Simd::<f32, 16>::from_slice(
                &q_norm[half + c..half + c + 16]) * inv;
            let cv = Simd::<f32, 16>::from_slice(
                &cos[pos * half + c..pos * half + c + 16]);
            let sv = Simd::<f32, 16>::from_slice(
                &sin[pos * half + c..pos * half + c + 16]);"""
    q_new = """            let an = a * qnv[c / 16] * inv;
            let bn = b * qnv[4 + c / 16] * inv;
            let cv = cosv[c / 16];
            let sv = sinv[c / 16];"""
    assert out.count(q_old) == 1, "qk Q anchor drift"
    out = out.replace(q_old, q_new)
    k_old = """            let an = a * Simd::<f32, 16>::from_slice(&k_norm[c..c + 16]) * inv;
            let bn = b * Simd::<f32, 16>::from_slice(
                &k_norm[half + c..half + c + 16]) * inv;
            let cv = Simd::<f32, 16>::from_slice(
                &cos[pos * half + c..pos * half + c + 16]);
            let sv = Simd::<f32, 16>::from_slice(
                &sin[pos * half + c..pos * half + c + 16]);"""
    k_new = """            let an = a * knv[c / 16] * inv;
            let bn = b * knv[4 + c / 16] * inv;
            let cv = cosv[c / 16];
            let sv = sinv[c / 16];"""
    assert out.count(k_old) == 1, "qk K anchor drift"
    out = out.replace(k_old, k_new)
    assert out != src
    open(sys.argv[2], "w").write(out)
    print(f"s709 transform ok: {len(src)} -> {len(out)} bytes")


if __name__ == "__main__":
    main()
