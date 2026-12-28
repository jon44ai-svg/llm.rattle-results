#!/usr/bin/env python3
"""engine-v18-kvflag = engine-v17 + runtime --kv f32|f16 (s228).

Prototype for adoption Decision 2 (docs/ADOPTION-2026-12-27.md):
ship KV-f16 behind a flag, default off. s149 (engine-v18-kvf16)
proved the f16 storage; this proves the switch mechanics in one
binary, on the v17 base (stacking onto v19-topk is the same
transform; anchors here are v17 text).

Design: dual storage, dispatch at call sites, no per-element
branch in any hot path.
- CLI `--kv f32|f16`, default f32. Parsed before weights load;
  fixed for the run (no mid-run conversion: a cache written f32
  cannot be read f16 or vice versa, and converting would need
  both allocations live at once -- the thing f16 exists to avoid).
- Storage: kcache32/vcache32 Vec<f32> and kcache16/vcache16
  Vec<u16>, same [L][NKV][cap][D] layout; only the selected pair
  is allocated (the other is length 0), so f16 mode really is
  114,688 vs 229,376 B/token, not f32+f16.
- Attention: the five v17 attention fns stay byte-identical for
  f32; generated `_f16` copies (s149 conversion: u16 sigs,
  kv16_load SIMD dequant, f16_to_f32 scalar) sit beside them.
  Dispatch is one `if kv_f16` per layer per phase at the two
  call sites (prefill chunk, decode step) -- predictable, and
  the unselected copy is dead code the linker may or may not
  drop (binary size reported in README).
- Writers branch once per (token, kv-head): f32 keeps the v17
  SIMD copy; f16 scalar-quantizes via f32_to_f16 (s149).
- Exact-mode (--attn exact) scalar reads branch per element;
  exact is the correctness reference path, not a hot path, and
  values/order are unchanged either way.
- `--kv auto` (f16 iff cap >= threshold) is deliberately NOT
  implemented: resolution point is trivial (cap is known before
  allocation) but the threshold is a policy call for Jon, and
  an unmeasured threshold in code invites being read as a
  recommendation. See README.

Gates (check.py): default and --kv f32 pp128/gen128 gen_sha
6f9867799d6f (bit-identical v17); --kv f16 gen_sha 4a9dee8c4031
(= s149 kvf16 alone, so the flag path is the same numerics as
the standalone dir); Paris both modes; --attn w/exact under f16
complete; bad --kv rejected loudly.
"""
import hashlib
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
V17 = os.path.join(HERE, "..", "engine-v17", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")

# f32_to_f16 + kv16_load copied verbatim from s149
# (engine-v18-kvf16/transform.py HELPERS); see there for the
# exactness argument and the inf/NaN non-preservation flag.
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

ATTN_FNS = ["attn_decode_pair", "attn_decode_simd",
            "attn_head_prefill_simd", "attn_prefill_pair",
            "attn_prefill_simd"]


def sub_n(src, old, new, what, n):
    assert src.count(old) == n, (what, src.count(old), n)
    return src.replace(old, new)


def f16_attn_block(orig):
    """The five v17 attention fns, s149-converted, renamed _f16."""
    start = orig.index("/// Decode attention, d==128, group==2")
    end = orig.index("/// Masked SIMD argmax")
    blk = orig[start:end]
    for fn in ATTN_FNS:
        assert blk.count("fn " + fn + "(") == 1, fn
        blk = blk.replace(fn + "(", fn + "_f16(")
    blk = sub_n(blk, "kcache: &[f32], vcache: &[f32]",
                "kcache: &[u16], vcache: &[u16]", "attn sigs", 5)
    pat = re.compile(
        r"Simd::<f32, 16>::from_slice\(&(kcache|vcache)"
        r"\[(kb|vb)(?: \+ (\d+))?\.\.(?:kb|vb) \+ \d+\]\)")
    blk, n = pat.subn(
        lambda m: "kv16_load(%s, %s%s)" % (
            m.group(1), m.group(2),
            " + " + m.group(3) if m.group(3) else ""), blk)
    assert n == 64, ("simd kv loads", n)
    blk = sub_n(blk, "let kval = kcache[kb + i];",
                "let kval = f16_to_f32(kcache[kb + i]);", "kval", 2)
    blk = sub_n(blk, "dot += q[qb + i] * kcache[kb + i];",
                "dot += q[qb + i] * f16_to_f32(kcache[kb + i]);",
                "decode scalar dot", 1)
    blk = sub_n(blk, "dot += q[i] * kcache[kb + i];",
                "dot += q[i] * f16_to_f32(kcache[kb + i]);",
                "prefill scalar dot", 1)
    assert "from_slice(&kcache" not in blk
    assert "from_slice(&vcache" not in blk
    header = ("// ---- s228: f16 copies of the five attention fns "
              "above ----\n"
              "// Generated by transform.py from the v17 text "
              "(s149\n// conversion); arithmetic/order identical, "
              "only the\n// cache element type and loads differ. "
              "Dispatched\n// from main when --kv f16.\n")
    return header + blk


def main():
    src = open(V17).read()
    orig = src
    orig_sha = hashlib.sha256(src.encode()).hexdigest()
    dup = f16_attn_block(orig)

    src = sub_n(src, "// Engine-v17: engine-v15 + decode attention GQA",
                "// Engine-v18-kvflag: engine-v17 + runtime "
                "--kv f32|f16\n// (s228; default f32 bit-identical, "
                "f16 = s149 numerics).\n// Base:\n"
                "// Engine-v17: engine-v15 + decode attention GQA",
                "header", 1)
    src = src.replace("engine_v17", "engine_v18")
    assert "engine_v17" not in src

    src = sub_n(src, "\n// ---------- GGUF header parse ----------",
                HELPERS + "\n// ---------- GGUF header parse ----------",
                "helpers", 1)

    # Insert _f16 attention copies after the originals.
    src = sub_n(src, "/// Masked SIMD argmax",
                dup + "/// Masked SIMD argmax", "attn dup", 1)

    # ---- CLI: --kv f32|f16, default f32 ----
    src = sub_n(src, "[--attn simd|w|exact] [--debug]",
                "[--attn simd|w|exact] [--kv f32|f16] [--debug]",
                "usage", 2)  # header comment + usage string
    src = sub_n(src, "    let mut attn_mode: usize = 0;",
                "    let mut kv_f16 = false; // s228: --kv f16\n"
                "    let mut attn_mode: usize = 0;",
                "kv var", 1)
    src = sub_n(src, '|| arg == "--prefill" || arg == "--attn" '
                     '|| arg == "--chunk"',
                '|| arg == "--prefill" || arg == "--attn" '
                '|| arg == "--chunk" || arg == "--kv"',
                "kv value flag", 1)
    src = sub_n(src, '            } else if arg == "--chunk" {',
                '            } else if arg == "--kv" {\n'
                '                if val == "f32" {\n'
                '                    kv_f16 = false;\n'
                '                } else if val == "f16" {\n'
                '                    kv_f16 = true;\n'
                '                } else {\n'
                '                    fail(format!("bad --kv \\"{}\\" '
                '(f32|f16)",\n'
                '                                 val));\n'
                '                }\n'
                '            } else if arg == "--chunk" {',
                "kv parse", 1)

    # ---- Banner + allocation: only the selected pair ----
    src = sub_n(src,
                'println!("v17 attn={} debug={} chunk={} '
                'rope_table_bytes={}",',
                'println!("v18 attn={} debug={} chunk={} '
                'rope_table_bytes={} kv={} kv_bytes_token={}",',
                "banner fmt", 1)
    src = sub_n(src, "debug, chunk_t, cap * half * 8);",
                "debug, chunk_t, cap * half * 8,\n"
                "             if kv_f16 { \"f16\" } else { \"f32\" },\n"
                "             cfg.layers * nkv * d\n"
                "                 * if kv_f16 { 4 } else { 8 });",
                "banner arg", 1)
    src = sub_n(src,
                "    // KV cache [L][NKV][cap][D] f32, sized to this run "
                "(<= context).\n"
                "    let mut kcache = vec![0.0f32; cfg.layers * nkv * cap * d];\n"
                "    let mut vcache = vec![0.0f32; cfg.layers * nkv * cap * d];",
                "    // KV cache [L][NKV][cap][D], sized to this run "
                "(<= context).\n"
                "    // s228: dual storage, only the --kv-selected pair "
                "is\n    // allocated; the other pair is length 0.\n"
                "    let kv_elems = cfg.layers * nkv * cap * d;\n"
                "    let mut kcache32 =\n"
                "        vec![0.0f32; if kv_f16 { 0 } else { kv_elems }];\n"
                "    let mut vcache32 =\n"
                "        vec![0.0f32; if kv_f16 { 0 } else { kv_elems }];\n"
                "    let mut kcache16 =\n"
                "        vec![0u16; if kv_f16 { kv_elems } else { 0 }];\n"
                "    let mut vcache16 =\n"
                "        vec![0u16; if kv_f16 { kv_elems } else { 0 }];",
                "alloc", 1)

    # ---- Prefill writer: branch once per (token, kv-head) ----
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
                """                        if kv_f16 {
                            let mut i = 0;
                            while i < d {
                                kcache16[base + i] =
                                    f32_to_f16(k_c[t * nkv * d + j * d + i]);
                                vcache16[base + i] =
                                    f32_to_f16(v_c[t * nkv * d + j * d + i]);
                                i += 1;
                            }
                        } else if d == 128 {
                            let kb_c = t * nkv * d + j * d;
                            let mut c = 0;
                            while c < 128 {
                                Simd::<f32, 16>::from_slice(
                                    &k_c[kb_c + c..kb_c + c + 16])
                                    .copy_to_slice(
                                        &mut kcache32[base + c..base + c + 16]);
                                Simd::<f32, 16>::from_slice(
                                    &v_c[kb_c + c..kb_c + c + 16])
                                    .copy_to_slice(
                                        &mut vcache32[base + c..base + c + 16]);
                                c += 16;
                            }
                        } else {
                            let mut i = 0;
                            while i < d {
                                kcache32[base + i] = k_c[t * nkv * d + j * d + i];
                                vcache32[base + i] = v_c[t * nkv * d + j * d + i];
                                i += 1;
                            }
                        }""",
                "prefill writer", 1)

    # ---- Prefill attention dispatch ----
    src = sub_n(src, """                    attn_prefill_simd(&q_c, &kcache, &vcache,
                                      &mut attn_c, li, nq, nkv,
                                      group, cap, chunk_start, n,
                                      attn_scale, &mut scores,
                                      &mut probs, &mut scores_b,
                                      &mut probs_b, attn_mode == 1);""",
                """                    if kv_f16 {
                        attn_prefill_simd_f16(&q_c, &kcache16, &vcache16,
                                      &mut attn_c, li, nq, nkv,
                                      group, cap, chunk_start, n,
                                      attn_scale, &mut scores,
                                      &mut probs, &mut scores_b,
                                      &mut probs_b, attn_mode == 1);
                    } else {
                        attn_prefill_simd(&q_c, &kcache32, &vcache32,
                                      &mut attn_c, li, nq, nkv,
                                      group, cap, chunk_start, n,
                                      attn_scale, &mut scores,
                                      &mut probs, &mut scores_b,
                                      &mut probs_b, attn_mode == 1);
                    }""",
                "prefill dispatch", 1)

    # ---- Exact-mode scalar reads (prefill + decode): per-element
    # branch, values/order unchanged. ----
    src = sub_n(src, "dot += q_c[t * nq * d + j * d + i]\n"
                     "                                    * kcache[kbase + s * d + i];",
                "dot += q_c[t * nq * d + j * d + i]\n"
                "                                    * if kv_f16 {\n"
                "                                        f16_to_f32(kcache16[kbase + s * d + i])\n"
                "                                    } else {\n"
                "                                        kcache32[kbase + s * d + i]\n"
                "                                    };",
                "exact K prefill", 1)
    src = sub_n(src, "attn_c[t * nq * d + j * d + i] +=\n"
                     "                                    ps * vcache[kbase + s * d + i];",
                "attn_c[t * nq * d + j * d + i] +=\n"
                "                                    ps * if kv_f16 {\n"
                "                                        f16_to_f32(vcache16[kbase + s * d + i])\n"
                "                                    } else {\n"
                "                                        vcache32[kbase + s * d + i]\n"
                "                                    };",
                "exact V prefill", 1)
    src = sub_n(src, "dot += q[j * d + i] * kcache[kbase + s * d + i];",
                "dot += q[j * d + i] * if kv_f16 {\n"
                "                            f16_to_f32(kcache16[kbase + s * d + i])\n"
                "                        } else {\n"
                "                            kcache32[kbase + s * d + i]\n"
                "                        };",
                "exact K decode", 1)
    src = sub_n(src, "attn[j * d + i] += ps * vcache[kbase + s * d + i];",
                "attn[j * d + i] += ps * if kv_f16 {\n"
                "                            f16_to_f32(vcache16[kbase + s * d + i])\n"
                "                        } else {\n"
                "                            vcache32[kbase + s * d + i]\n"
                "                        };",
                "exact V decode", 1)

    # ---- Decode writer ----
    src = sub_n(src, """                    kcache[base + i] = k[j * d + i];
                    vcache[base + i] = v[j * d + i];""",
                """                    if kv_f16 {
                        kcache16[base + i] = f32_to_f16(k[j * d + i]);
                        vcache16[base + i] = f32_to_f16(v[j * d + i]);
                    } else {
                        kcache32[base + i] = k[j * d + i];
                        vcache32[base + i] = v[j * d + i];
                    }""",
                "decode writer", 1)

    # ---- Decode attention dispatch ----
    src = sub_n(src, """                attn_decode_simd(&q, &kcache, &vcache, &mut attn, li,
                                 nq, nkv, group, cap, pos, attn_scale,
                                 &mut scores, &mut probs,
                                 &mut scores_b, &mut probs_b,
                                 attn_mode == 1);""",
                """                if kv_f16 {
                    attn_decode_simd_f16(&q, &kcache16, &vcache16,
                                 &mut attn, li,
                                 nq, nkv, group, cap, pos, attn_scale,
                                 &mut scores, &mut probs,
                                 &mut scores_b, &mut probs_b,
                                 attn_mode == 1);
                } else {
                    attn_decode_simd(&q, &kcache32, &vcache32,
                                 &mut attn, li,
                                 nq, nkv, group, cap, pos, attn_scale,
                                 &mut scores, &mut probs,
                                 &mut scores_b, &mut probs_b,
                                 attn_mode == 1);
                }""",
                "decode dispatch", 1)

    # No bare kcache/vcache may remain outside the attention fns
    # (whose parameter names they legitimately are).
    main_at = src.index("fn main() {")
    tail = src[main_at:]
    for bad in ("&kcache,", "&vcache,", "kcache[", "vcache["):
        assert bad not in tail, bad

    open(OUT, "w").write(src)
    print(f"v17 sha256 {orig_sha}")
    print(f"kvflag lines {src.count(chr(10))} sha256 "
          f"{hashlib.sha256(src.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
