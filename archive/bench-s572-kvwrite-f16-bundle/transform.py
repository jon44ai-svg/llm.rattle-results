#!/usr/bin/env python3
"""s572: decode2 + s423 SIMD kv_write remainder (bundle). d==128/f32 already
SIMD (s146); this vectorizes (1) --kv f16 conversion+store
(branchless Simd<u32,16>, RNE/subnormal/inf/NaN identical to
scalar f32_to_f16), (2) d!=128 fallback copy (16-chunk+tail).
No numerics/layout change."""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto-decode2", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")
def sub(s, old, new, what):
    assert s.count(old) == 1, (what, s.count(old)); return s.replace(old, new)

KV16 = '''
/// s423: vector f32->f16 store, bit-identical to scalar
/// f32_to_f16 (RNE incl. ties, subnormals, overflow->inf,
/// inf/NaN payload 0x200). Branchless Simd<u32,16>; e
/// clamped before shifts so discarded lanes never overflow.
#[inline]
fn kv16_store(x: Simd<f32, 16>, cache: &mut [u16], at: usize) {
    let bits: Simd<u32, 16> =
        unsafe { core::mem::transmute(x) };
    let sign = (bits >> Simd::splat(16u32))
        & Simd::splat(0x8000u32);
    let exp = ((bits >> Simd::splat(23u32))
        & Simd::splat(0xffu32)).cast::<i32>();
    let frac = bits & Simd::splat(0x7f_ffffu32);
    let e = exp - Simd::splat(112i32);
    let one = Simd::splat(1u32);
    let zero = Simd::splat(0u32);
    // normal path (e in 1..=30; clamped lanes discarded)
    let e_c = e.simd_max(Simd::splat(0i32))
        .simd_min(Simd::splat(31i32)).cast::<u32>();
    let half_n = (e_c << Simd::splat(10u32))
        | (frac >> Simd::splat(13u32));
    let rem_n = frac & Simd::splat(0x1fffu32);
    let inc_n = rem_n.simd_gt(Simd::splat(0x1000u32))
            .select(one, zero)
        + rem_n.simd_eq(Simd::splat(0x1000u32))
            .select(half_n & one, zero);
    // subnormal path (e in -10..=0, shift 14..24; clamped)
    let shift = (Simd::splat(14i32) - e)
        .simd_max(Simd::splat(1i32))
        .simd_min(Simd::splat(25i32)).cast::<u32>();
    let m = frac | Simd::splat(0x80_0000u32);
    let half_s = m >> shift;
    let rem_s = m & ((one << shift) - one);
    let halfway = one << (shift - one);
    let inc_s = rem_s.simd_gt(halfway).select(one, zero)
        + rem_s.simd_eq(halfway).select(half_s & one, zero);
    let mag = e.simd_gt(Simd::splat(0i32))
        .select(half_n + inc_n,
            Simd::splat(-11i32).simd_gt(e)
                .select(zero, half_s + inc_s));
    let mag = e.simd_gt(Simd::splat(30i32))
        .select(Simd::splat(0x7c00u32), mag);
    let payload = frac.simd_gt(zero)
        .select(Simd::splat(0x0200u32), zero);
    let mag = exp.simd_eq(Simd::splat(255i32))
        .select(Simd::splat(0x7c00u32) | payload, mag);
    (sign | mag).cast::<u16>()
        .copy_to_slice(&mut cache[at..at + 16]);
}
'''

def main():
    src = open(SRC).read()
    base = hashlib.sha256(src.encode()).hexdigest()
    # insert kv16_store after f32_to_f16 (anchor: kv16_load doc)
    src = sub(src, "/// Dequantize 16 f16 KV elements",
              KV16.strip() + "\n\n/// Dequantize 16 f16 KV elements",
              "kv16_store insert")
    # d!=128 fallback: SIMD chunk copy/convert + scalar tail
    old_fb = """        let mut j = 0;
        while j < nkv {
            let base = ((li * nkv + j) * cap + pos) * d;
            let mut i = 0;
            while i < d {
                if kv_f16 {
                    kcache16[base + i] =
                        f32_to_f16(k[j * d + i]);
                    vcache16[base + i] =
                        f32_to_f16(v[j * d + i]);
                } else {
                    kcache[base + i] = k[j * d + i];
                    vcache[base + i] = v[j * d + i];
                }
                i += 1;
            }
            j += 1;
        }
        return;"""
    new_fb = """        let mut j = 0;
        while j < nkv {
            let base = ((li * nkv + j) * cap + pos) * d;
            let mut i = 0;
            if kv_f16 {
                while i + 16 <= d {
                    kv16_store(Simd::<f32, 16>::from_slice(
                        &k[j * d + i..j * d + i + 16]),
                        kcache16, base + i);
                    kv16_store(Simd::<f32, 16>::from_slice(
                        &v[j * d + i..j * d + i + 16]),
                        vcache16, base + i);
                    i += 16;
                }
                while i < d {
                    kcache16[base + i] =
                        f32_to_f16(k[j * d + i]);
                    vcache16[base + i] =
                        f32_to_f16(v[j * d + i]);
                    i += 1;
                }
            } else {
                while i + 16 <= d {
                    Simd::<f32, 16>::from_slice(
                        &k[j * d + i..j * d + i + 16])
                        .copy_to_slice(
                            &mut kcache[base + i..base + i + 16]);
                    Simd::<f32, 16>::from_slice(
                        &v[j * d + i..j * d + i + 16])
                        .copy_to_slice(
                            &mut vcache[base + i..base + i + 16]);
                    i += 16;
                }
                while i < d {
                    kcache[base + i] = k[j * d + i];
                    vcache[base + i] = v[j * d + i];
                    i += 1;
                }
            }
            j += 1;
        }
        return;"""
    src = sub(src, old_fb, new_fb, "d!=128 fallback")
    # d==128 f16: scalar lane loop -> kv16_store x4
    old16 = """            if kv_f16 {
                // s234/s192: same f32 values, RNE to f16.
                let klo = (an * cv - bn * sv).to_array();
                let khi = (bn * cv + an * sv).to_array();
                let vlo = Simd::<f32, 16>::from_slice(
                    &v[base + c..base + c + 16]).to_array();
                let vhi = Simd::<f32, 16>::from_slice(
                    &v[base + half + c..base + half + c + 16])
                    .to_array();
                let mut lane = 0;
                while lane < 16 {
                    kcache16[kvbase + c + lane] =
                        f32_to_f16(klo[lane]);
                    kcache16[kvbase + half + c + lane] =
                        f32_to_f16(khi[lane]);
                    vcache16[kvbase + c + lane] =
                        f32_to_f16(vlo[lane]);
                    vcache16[kvbase + half + c + lane] =
                        f32_to_f16(vhi[lane]);
                    lane += 1;
                }
            } else {"""
    new16 = """            if kv_f16 {
                // s234/s192 values, s423 vector RNE to f16.
                kv16_store(an * cv - bn * sv,
                           kcache16, kvbase + c);
                kv16_store(bn * cv + an * sv,
                           kcache16, kvbase + half + c);
                kv16_store(Simd::<f32, 16>::from_slice(
                    &v[base + c..base + c + 16]),
                    vcache16, kvbase + c);
                kv16_store(Simd::<f32, 16>::from_slice(
                    &v[base + half + c..base + half + c + 16]),
                    vcache16, kvbase + half + c);
            } else {"""
    src = sub(src, old16, new16, "d128 f16 store")
    open(OUT, "w").write(src)
    print(f"base decode2 sha256 {base[:12]} -> engine.rt "
          f"{hashlib.sha256(src.encode()).hexdigest()[:12]} "
          f"{len(src.splitlines())} lines")

if __name__ == "__main__":
    main()
