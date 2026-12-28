#!/usr/bin/env python3
"""engine-v19-full-kvflag = engine-v19-full + --kv f32|f16 (s234).

The promotion-shaped candidate: full bit-identical stack
(s222: v19-topk + parload + P0 guards) with s228's runtime KV
flag stacked on top, so adoption Decision 2 (KV-f16 behind a
flag, default off) no longer needs a separate dir. Input is
the committed engine-v19-full/engine.rt, sha256-pinned below
(drift there breaks this loudly, by design); every edit is
anchor-asserted exactly once.

Flag mechanics are s228's, reused not reimplemented: HELPERS
(f32_to_f16/kv16_load) and f16_attn_block (the five attention
fns s149-converted to _f16 copies) are exec-imported from
engine-v18-kvflag/transform.py. Adaptations to full-stack
text, each forced by a stage s228 didn't have:
- fusedrope (s146): KV writer is qk_norm_rope_kv, not inline
  prefill/decode writers. It gains kcache16/vcache16/kv_f16
  params; d==128 SIMD results branch once per (token,head,c):
  f32 keeps the direct copy_to_slice stores, f16 goes via
  to_array() + scalar f32_to_f16 per lane (s192's adaptation,
  so f16 values are exactly fusedrope's f32 values RNE'd);
  d!=128 fallback branches per element.
- guards (s208): guard_denom sites inside the attention fns
  ride along into the _f16 copies (generated from full text);
  exact-mode scalar reads keep their guard_denom and gain the
  s228 per-element cache branch.
- parload (s202): --kv joins the value-flag list and parse
  chain beside --load-threads; no interaction (load threads
  touch repack only).

Gates (check.py): default/--kv f32 pp128/gen128 gen_sha
6f9867799d6f (bit-identical v17/full); --kv f16 gen_sha
4a9dee8c4031 (= s149/s192/v19-kvf16 numerics exactly, so the
flag path in the full stack is the same computation); Paris
ids identical both modes; --attn w/exact under f16; seeded
default == explicit f32; bad --kv rejected. Guard cases:
test_guards.py (extracted from generated engine.rt).
Promotion is Jon's call, gated on the quiet paired run
(bench-quiet) pricing guards+parload and f16 neutrality.
"""
import hashlib
import os
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
FULL = os.path.join(ROOT, "engine-v19-full", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")
FULL_SHA = ("b47d25ec0aafba93f0882a5a20a185028bf9a443a0897b0e"
            "634272dda03d68fb")


def load_kvflag():
    path = os.path.join(ROOT, "archive/engine-v18-kvflag", "transform.py")
    mod = types.ModuleType("engine_v18_kvflag_transform")
    mod.__file__ = path
    exec(compile(open(path).read(), path, "exec"), mod.__dict__)
    return mod


def sub_n(src, old, new, what, n=1):
    assert src.count(old) == n, (what, src.count(old), n)
    return src.replace(old, new)


def main():
    kv = load_kvflag()
    src = open(FULL).read()
    orig = src
    sha = hashlib.sha256(src.encode()).hexdigest()
    assert sha == FULL_SHA, ("v19-full input drift", sha)
    dup = kv.f16_attn_block(orig)
    dup = dup.replace("s228: f16 copies", "s234: f16 copies")
    dup = dup.replace("from the v17 text (s149\n// conversion)",
                      "from the v19-full text (s149\n// conversion)")
    assert "guard_denom" in dup  # guards ride into _f16 copies

    src = sub_n(src, "// Engine-v19-full: v19-topk stack (s181 i16fix\n",
                "// Engine-v19-full-kvflag: engine-v19-full +\n"
                "// runtime --kv f32|f16 (s234; default f32\n"
                "// bit-identical, f16 = s149/s192 numerics).\n"
                "// Engine-v19-full: v19-topk stack (s181 i16fix\n",
                "header")
    src = src.replace("engine_v19full", "engine_v19fullkvflag")
    assert "engine_v19full " not in src

    src = sub_n(src, "\n// ---------- GGUF header parse ----------",
                kv.HELPERS + "\n// ---------- GGUF header parse ----------",
                "helpers")
    src = sub_n(src, "/// Masked SIMD argmax",
                dup + "/// Masked SIMD argmax", "attn dup")

    # ---- Writer: qk_norm_rope_kv dual storage (fusedrope) ----
    src = sub_n(src,
                "                   kcache: &mut [f32], vcache: &mut [f32],\n"
                "                   li: usize, cap: usize) {",
                "                   kcache: &mut [f32], vcache: &mut [f32],\n"
                "                   kcache16: &mut [u16],\n"
                "                   vcache16: &mut [u16], kv_f16: bool,\n"
                "                   li: usize, cap: usize) {",
                "qk sig")
    src = sub_n(src,
                "                kcache[base + i] = k[j * d + i];\n"
                "                vcache[base + i] = v[j * d + i];",
                "                if kv_f16 {\n"
                "                    kcache16[base + i] =\n"
                "                        f32_to_f16(k[j * d + i]);\n"
                "                    vcache16[base + i] =\n"
                "                        f32_to_f16(v[j * d + i]);\n"
                "                } else {\n"
                "                    kcache[base + i] = k[j * d + i];\n"
                "                    vcache[base + i] = v[j * d + i];\n"
                "                }",
                "qk fallback")
    src = sub_n(src, """            (an * cv - bn * sv).copy_to_slice(
                &mut kcache[kvbase + c..kvbase + c + 16]);
            (bn * cv + an * sv).copy_to_slice(
                &mut kcache[kvbase + half + c..kvbase + half + c + 16]);
            Simd::<f32, 16>::from_slice(&v[base + c..base + c + 16])
                .copy_to_slice(&mut vcache[kvbase + c..kvbase + c + 16]);
            Simd::<f32, 16>::from_slice(
                &v[base + half + c..base + half + c + 16])
                .copy_to_slice(
                    &mut vcache[kvbase + half + c..kvbase + half + c + 16]);""",
                """            if kv_f16 {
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
            } else {
                (an * cv - bn * sv).copy_to_slice(
                    &mut kcache[kvbase + c..kvbase + c + 16]);
                (bn * cv + an * sv).copy_to_slice(
                    &mut kcache[kvbase + half + c
                                ..kvbase + half + c + 16]);
                Simd::<f32, 16>::from_slice(
                    &v[base + c..base + c + 16])
                    .copy_to_slice(
                        &mut vcache[kvbase + c..kvbase + c + 16]);
                Simd::<f32, 16>::from_slice(
                    &v[base + half + c..base + half + c + 16])
                    .copy_to_slice(
                        &mut vcache[kvbase + half + c
                                    ..kvbase + half + c + 16]);
            }""",
                "qk simd stores")

    # ---- CLI: --kv f32|f16, default f32 ----
    src = sub_n(src, "[--attn simd|w|exact] [--debug]",
                "[--attn simd|w|exact] [--kv f32|f16] [--debug]",
                "usage", 2)
    src = sub_n(src,
                "    let mut attn_mode: usize = 0; // 0 simd, 1 w "
                "(exact dot), 2 exact; prefill+decode",
                "    let mut kv_f16 = false; // s234: --kv f16\n"
                "    let mut attn_mode: usize = 0; // 0 simd, 1 w "
                "(exact dot), 2 exact; prefill+decode",
                "kv var")
    src = sub_n(src, '            || arg == "--load-threads"\n',
                '            || arg == "--load-threads" || arg == "--kv"\n',
                "kv value flag")
    src = sub_n(src, '            } else if arg == "--load-threads" {',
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
                '            } else if arg == "--load-threads" {',
                "kv parse")

    # ---- Banner + allocation: only the selected pair ----
    src = sub_n(src,
                'println!("v19-full attn={} debug={} chunk={} '
                'rope_table_bytes={}",',
                'println!("v19-full-kvflag attn={} debug={} chunk={} '
                'rope_table_bytes={} kv={} kv_bytes_token={}",',
                "banner fmt")
    src = sub_n(src, "debug, chunk_t, cap * half * 8);",
                "debug, chunk_t, cap * half * 8,\n"
                "             if kv_f16 { \"f16\" } else { \"f32\" },\n"
                "             cfg.layers * nkv * d\n"
                "                 * if kv_f16 { 4 } else { 8 });",
                "banner arg")
    src = sub_n(src,
                "    // KV cache [L][NKV][cap][D] f32, sized to this run "
                "(<= context).\n"
                "    let mut kcache = vec![0.0f32; cfg.layers * nkv * cap * d];\n"
                "    let mut vcache = vec![0.0f32; cfg.layers * nkv * cap * d];",
                "    // KV cache [L][NKV][cap][D], sized to this run "
                "(<= context).\n"
                "    // s234: dual storage, only the --kv-selected pair "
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
                "alloc")

    # ---- Writer call sites (prefill + decode) ----
    src = sub_n(src,
                "                        pos_t, nq, nkv, d, cfg.eps,\n"
                "                        &mut kcache, &mut vcache, li, cap);",
                "                        pos_t, nq, nkv, d, cfg.eps,\n"
                "                        &mut kcache32, &mut vcache32,\n"
                "                        &mut kcache16, &mut vcache16,\n"
                "                        kv_f16, li, cap);",
                "qk call prefill")
    src = sub_n(src,
                "                            nq, nkv, d, cfg.eps,\n"
                "                            &mut kcache, &mut vcache, li, cap);",
                "                            nq, nkv, d, cfg.eps,\n"
                "                            &mut kcache32, &mut vcache32,\n"
                "                            &mut kcache16, &mut vcache16,\n"
                "                            kv_f16, li, cap);",
                "qk call decode")

    # ---- Attention dispatch (prefill + decode) ----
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
                "prefill dispatch")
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
                "decode dispatch")

    # ---- Exact-mode scalar reads: per-element branch (s228) ----
    src = sub_n(src, "dot += q_c[t * nq * d + j * d + i]\n"
                     "                                    * kcache[kbase + s * d + i];",
                "dot += q_c[t * nq * d + j * d + i]\n"
                "                                    * if kv_f16 {\n"
                "                                        f16_to_f32(kcache16[kbase + s * d + i])\n"
                "                                    } else {\n"
                "                                        kcache32[kbase + s * d + i]\n"
                "                                    };",
                "exact K prefill")
    src = sub_n(src, "attn_c[t * nq * d + j * d + i] +=\n"
                     "                                    ps * vcache[kbase + s * d + i];",
                "attn_c[t * nq * d + j * d + i] +=\n"
                "                                    ps * if kv_f16 {\n"
                "                                        f16_to_f32(vcache16[kbase + s * d + i])\n"
                "                                    } else {\n"
                "                                        vcache32[kbase + s * d + i]\n"
                "                                    };",
                "exact V prefill")
    src = sub_n(src, "dot += q[j * d + i] * kcache[kbase + s * d + i];",
                "dot += q[j * d + i] * if kv_f16 {\n"
                "                            f16_to_f32(kcache16[kbase + s * d + i])\n"
                "                        } else {\n"
                "                            kcache32[kbase + s * d + i]\n"
                "                        };",
                "exact K decode")
    src = sub_n(src, "attn[j * d + i] += ps * vcache[kbase + s * d + i];",
                "attn[j * d + i] += ps * if kv_f16 {\n"
                "                            f16_to_f32(vcache16[kbase + s * d + i])\n"
                "                        } else {\n"
                "                            vcache32[kbase + s * d + i]\n"
                "                        };",
                "exact V decode")

    # No bare kcache/vcache may remain in main (attention and
    # writer fns legitimately keep those parameter names).
    tail = src[src.index("fn main() {"):]
    for bad in ("&kcache,", "&vcache,", "&mut kcache,", "&mut vcache,",
                "kcache[", "vcache["):
        assert bad not in tail, bad
    for marker in ("guard_finite", "guard_denom", "select_topk_masked",
                   "--load-threads", "--kv", "attn_prefill_simd_f16",
                   "attn_decode_simd_f16", "fn f32_to_f16(",
                   "fn kv16_load("):
        assert marker in src, marker

    open(OUT, "w").write(src)
    print(f"v19-full sha256 {sha}")
    print(f"engine.rt {len(src.splitlines())} lines sha256 "
          f"{hashlib.sha256(src.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    main()
