#!/usr/bin/env python3
"""engine-v18-kvf16 = engine-v17 + f16 KV cache storage (s149).

Anchor-asserted transform of ../engine-v17/engine.rt:
- kcache/vcache Vec<f32> -> Vec<u16> (same [L][NKV][cap][D]
  layout, half the bytes: 229376 -> 114688 B/token at
  L=28 NKV=8 D=128).
- Writers quantize f32 -> f16 round-to-nearest-even
  (f32_to_f16, incl. subnormals; from perf-logits).
- Attention readers dequantize: scalar paths via existing
  exact f16_to_f32; SIMD paths via kv16_load (u16x16 ->
  u32x16 shift/mask, bitcast, *2^112; exact for every finite
  f16 incl. subnormals barring FTZ, which nothing here sets;
  inf/NaN inputs are NOT preserved -- K is RMSNorm+RoPE
  output and V is a matvec output, both finite/bounded, and
  f32_to_f16 only emits inf for |x| >= 65520).
- Numerics CHANGE vs v17 by design (K/V rounded to f16,
  ~2^-11 relative). Not bit-identical; gate is QA + gen
  sanity + top1/logits agreement vs v17, reported honestly.
"""
import hashlib
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
V17 = os.path.join(HERE, "..", "engine-v17", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")

HELPERS = '''
/// IEEE f32 -> f16, round-to-nearest-even (incl. subnormals;
/// from perf-logits/logits_body.rt). Overflow -> inf.
fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x80_0000;
        let shift = (14 - e) as u32;
        let mut half = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && half & 1 == 1) {
            half += 1;
        }
        return sign | half as u16;
    }
    let mut half = ((e as u32) << 10) | (frac >> 13);
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && half & 1 == 1) {
        half += 1;
    }
    sign | half as u16
}

/// Dequantize 16 f16 KV elements at cache[at..at+16] to f32.
/// Branchless: sign<<16 | (mag<<13) reinterpreted as f32 is
/// the value scaled by 2^-112 (normal f16: exponent field
/// becomes e, mantissa frac<<13; subnormal f16: f32 subnormal
/// frac*2^-136), so one exact multiply by 2^112 restores it.
/// Exact for all finite f16 unless FTZ flushes the subnormal
/// intermediate (|x| < 6.1e-5; nothing here sets FTZ).
/// inf/NaN f16 are not preserved (see transform.py header).
#[inline]
fn kv16_load(cache: &[u16], at: usize) -> Simd<f32, 16> {
    let h = Simd::<u16, 16>::from_slice(&cache[at..at + 16])
        .cast::<u32>();
    let sign = (h & Simd::splat(0x8000u32)) << Simd::splat(16u32);
    let mag = (h & Simd::splat(0x7fffu32)) << Simd::splat(13u32);
    let f: Simd<f32, 16> =
        unsafe { core::mem::transmute(sign | mag) };
    f * Simd::splat(5.192296858534828e33f32) // 2^112
}
'''


def sub_n(src, old, new, what, n):
    assert src.count(old) == n, (what, src.count(old), n)
    return src.replace(old, new)


def main():
    src = open(V17).read()
    orig_sha = hashlib.sha256(src.encode()).hexdigest()

    src = sub_n(src, "// Engine-v17: engine-v15 + decode attention GQA",
                "// Engine-v18-kvf16: engine-v17 + f16 KV cache\n"
                "// storage (s149; K/V quantized RNE on write,\n"
                "// dequantized in attention; numerics change,\n"
                "// NOT bit-identical to v17). Base:\n"
                "// Engine-v17: engine-v15 + decode attention GQA",
                "header", 1)
    src = src.replace("engine_v17", "engine_v18")
    assert "engine_v17" not in src

    # Helpers after f16_to_f32, before GGUF header parse.
    src = sub_n(src, "\n// ---------- GGUF header parse ----------",
                HELPERS + "\n// ---------- GGUF header parse ----------",
                "helpers", 1)

    # Attention signatures: caches are u16 now.
    src = sub_n(src, "kcache: &[f32], vcache: &[f32]",
                "kcache: &[u16], vcache: &[u16]", "attn sigs", 5)

    # SIMD loads -> kv16_load (64: 4 fns x 8 K + 8 V).
    pat = re.compile(
        r"Simd::<f32, 16>::from_slice\(&(kcache|vcache)"
        r"\[(kb|vb)(?: \+ (\d+))?\.\.(?:kb|vb) \+ \d+\]\)")
    src, n = pat.subn(
        lambda m: "kv16_load(%s, %s%s)" % (
            m.group(1), m.group(2),
            " + " + m.group(3) if m.group(3) else ""), src)
    assert n == 64, ("simd kv loads", n)
    assert "from_slice(&kcache" not in src
    assert "from_slice(&vcache" not in src

    # Scalar attention reads -> exact f16_to_f32.
    src = sub_n(src, "let kval = kcache[kb + i];",
                "let kval = f16_to_f32(kcache[kb + i]);", "kval", 2)
    src = sub_n(src, "dot += q[qb + i] * kcache[kb + i];",
                "dot += q[qb + i] * f16_to_f32(kcache[kb + i]);",
                "decode scalar dot", 1)
    src = sub_n(src, "dot += q[i] * kcache[kb + i];",
                "dot += q[i] * f16_to_f32(kcache[kb + i]);",
                "prefill scalar dot", 1)
    src = sub_n(src, "* kcache[kbase + s * d + i];",
                "* f16_to_f32(kcache[kbase + s * d + i]);",
                "exact-mode K", 2)
    src = sub_n(src, "ps * vcache[kbase + s * d + i];",
                "ps * f16_to_f32(vcache[kbase + s * d + i]);",
                "exact-mode V", 2)

    # Allocation + banner.
    src = sub_n(src,
                'println!("v17 attn={} debug={} chunk={} '
                'rope_table_bytes={}",',
                'println!("v18 attn={} debug={} chunk={} '
                'rope_table_bytes={} kv=f16 kv_bytes_token={}",',
                "banner fmt", 1)
    src = sub_n(src, "debug, chunk_t, cap * half * 8);",
                "debug, chunk_t, cap * half * 8,\n"
                "             cfg.layers * nkv * d * 4);",
                "banner arg", 1)
    src = sub_n(src,
                "    // KV cache [L][NKV][cap][D] f32, sized to this run "
                "(<= context).\n"
                "    let mut kcache = vec![0.0f32; cfg.layers * nkv * cap * d];\n"
                "    let mut vcache = vec![0.0f32; cfg.layers * nkv * cap * d];",
                "    // KV cache [L][NKV][cap][D] f16 (s149), sized to "
                "this run\n    // (<= context); half the f32 bytes.\n"
                "    let mut kcache = vec![0u16; cfg.layers * nkv * cap * d];\n"
                "    let mut vcache = vec![0u16; cfg.layers * nkv * cap * d];",
                "alloc", 1)

    # Prefill writer: SIMD f32 copy -> scalar quantize loop
    # (both branches now identical; keep d==128 shape).
    src = sub_n(src, """                        if d == 128 {
                            let kb_c = t * nkv * d + j * d;
                            let mut c = 0;
                            while c < 128 {
                                Simd::<f32, 16>::from_slice(
                                    &k_c[kb_c + c..kb_c + c + 16])
                                    .copy_to_slice(
                                        &mut kcache[base + c..base + c + 16]);
                                Simd::<f32, 16>::from_slice(
                                    &v_c[kb_c + c..kb_c + c + 16])
                                    .copy_to_slice(
                                        &mut vcache[base + c..base + c + 16]);
                                c += 16;
                            }
                        } else {
                            let mut i = 0;
                            while i < d {
                                kcache[base + i] = k_c[t * nkv * d + j * d + i];
                                vcache[base + i] = v_c[t * nkv * d + j * d + i];
                                i += 1;
                            }
                        }""",
                """                        let mut i = 0;
                        while i < d {
                            kcache[base + i] =
                                f32_to_f16(k_c[t * nkv * d + j * d + i]);
                            vcache[base + i] =
                                f32_to_f16(v_c[t * nkv * d + j * d + i]);
                            i += 1;
                        }""",
                "prefill writer", 1)

    # Decode writer.
    src = sub_n(src, """                    kcache[base + i] = k[j * d + i];
                    vcache[base + i] = v[j * d + i];""",
                """                    kcache[base + i] = f32_to_f16(k[j * d + i]);
                    vcache[base + i] = f32_to_f16(v[j * d + i]);""",
                "decode writer", 1)

    # No raw cache element may remain unconverted.
    for bad in ("kcache[base + i] = k", "vcache[base + i] = v",
                "* kcache[", "* vcache[", "kval = kcache"):
        assert bad not in src, bad

    open(OUT, "w").write(src)
    print(f"v17 sha256 {orig_sha}")
    print(f"v18 lines {src.count(chr(10))} sha256 "
          f"{hashlib.sha256(src.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
