#!/usr/bin/env python3
"""engine-v19-kvf16 = v19-topk stack + f16 KV cache (s192).

Stages (each sibling transform anchor-asserted, labels normalised
between stages as in engine-v19/transform.py):
  1. engine-v18-i16fix    (s181) exact
  2. engine-v18-fusedrope  (s146) bit-identical
  3. engine-v18-argmax     (s153) bit-identical greedy
  4. engine-v18-simdquant  (s183) bit-identical
  5. engine-v18-topk       (s182) seeded-identical sampling
  6. engine-v18-kvf16      (s149) NUMERICS CHANGE: K/V stored
     f16 RNE, dequantised in attention. NOT bit-identical to
     v17/v19; quality gate s188 (FLAG: ship behind flag).

engine-v19-topk (s189) was not in main at claim time, so stages
1-5 reproduce it here. Flag-gating kvf16 at runtime is not
feasible without duplicating every attention signature/body
(cache element type is static); this is a separate candidate
dir, promotion = Jon's call after quiet bench (s185/s190).

Stage 6 conflict: fusedrope moved the KV writers into
qk_norm_rope_kv (SIMD f32 stores direct to kcache/vcache), so
kvf16's prefill/decode writer anchors no longer exist. We
adapt qk_norm_rope_kv first (sig -> &mut [u16]; SIMD results
via to_array() + scalar f32_to_f16 per lane; fallback scalar
stores quantised) -- the f32 values quantised are exactly the
ones fusedrope computed, so numerics equal kvf16-alone -- then
run kvf16's transform with only its two writer substitutions
skipped (monkeypatched sub_n; every other anchor still fires,
including its no-raw-cache-element assertions).
"""
import hashlib
import importlib.util
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
V17 = os.path.join(ROOT, "engine-v17", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")
STAGES = ["archive/engine-v18-i16fix", "archive/engine-v18-fusedrope",
          "archive/engine-v18-argmax", "archive/engine-v18-simdquant",
          "archive/engine-v18-topk", "archive/engine-v18-kvf16"]


def normalize_labels(src):
    src, n = re.subn(r'println!\("v[0-9][^"\s]* attn=\{',
                     'println!("v17 attn={', src)
    assert n == 1, ("banner normalize", n)
    src = re.sub(r"// Engine-v18[^\n]*\n(?://[^\n]*\n)*?"
                 r"// (?:Base: (?:\n// )?)?Engine-v17:",
                 "// Engine-v17:", src, count=1)
    for name in ("engine_v18_fusedrope", "engine_v18argmax",
                 "engine_v18topk"):
        src = src.replace(name, "engine_v17")
    return src


def adapt_qk_norm_rope_kv(src):
    """fusedrope KV stores -> f16 quantised stores (s192)."""
    def sub1(old, new, what):
        nonlocal src
        assert src.count(old) == 1, (what, src.count(old))
        src = src.replace(old, new)

    sub1("kcache: &mut [f32], vcache: &mut [f32],\n"
         "                   li: usize, cap: usize) {",
         "kcache: &mut [u16], vcache: &mut [u16],\n"
         "                   li: usize, cap: usize) {", "qk sig")
    # d != 128 fallback scalar stores.
    sub1("                kcache[base + i] = k[j * d + i];\n"
         "                vcache[base + i] = v[j * d + i];",
         "                kcache[base + i] = f32_to_f16(k[j * d + i]);\n"
         "                vcache[base + i] = f32_to_f16(v[j * d + i]);",
         "qk fallback")
    # d == 128 SIMD stores -> to_array + scalar quantise.
    sub1("""            (an * cv - bn * sv).copy_to_slice(
                &mut kcache[kvbase + c..kvbase + c + 16]);
            (bn * cv + an * sv).copy_to_slice(
                &mut kcache[kvbase + half + c..kvbase + half + c + 16]);
            Simd::<f32, 16>::from_slice(&v[base + c..base + c + 16])
                .copy_to_slice(&mut vcache[kvbase + c..kvbase + c + 16]);
            Simd::<f32, 16>::from_slice(
                &v[base + half + c..base + half + c + 16])
                .copy_to_slice(
                    &mut vcache[kvbase + half + c..kvbase + half + c + 16]);""",
         """            let klo = (an * cv - bn * sv).to_array();
            let khi = (bn * cv + an * sv).to_array();
            let vlo = Simd::<f32, 16>::from_slice(
                &v[base + c..base + c + 16]).to_array();
            let vhi = Simd::<f32, 16>::from_slice(
                &v[base + half + c..base + half + c + 16]).to_array();
            let mut lane = 0;
            while lane < 16 {
                kcache[kvbase + c + lane] = f32_to_f16(klo[lane]);
                kcache[kvbase + half + c + lane] =
                    f32_to_f16(khi[lane]);
                vcache[kvbase + c + lane] = f32_to_f16(vlo[lane]);
                vcache[kvbase + half + c + lane] =
                    f32_to_f16(vhi[lane]);
                lane += 1;
            }""", "qk simd stores")
    return src


def run_stage(name, src_path, out_path):
    path = os.path.join(ROOT, name, "transform.py")
    spec = importlib.util.spec_from_file_location(
        name.replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod, "V17"):
        mod.V17 = src_path
    if hasattr(mod, "SRC"):
        mod.SRC = src_path
    mod.OUT = out_path
    if name == "archive/engine-v18-kvf16":
        orig_sub_n = mod.sub_n

        def sub_n(src, old, new, what, n):
            if what in ("prefill writer", "decode writer"):
                print(f"skip {what} (adapted in qk_norm_rope_kv)")
                return src
            return orig_sub_n(src, old, new, what, n)

        mod.sub_n = sub_n
    print(f"== stage {name}")
    mod.main()


def main():
    src = open(V17).read()
    print(f"v17 sha256={hashlib.sha256(src.encode()).hexdigest()}")
    with tempfile.TemporaryDirectory(prefix="v19kv-") as td:
        cur = V17
        for i, name in enumerate(STAGES):
            if name == "archive/engine-v18-kvf16":
                adapted = adapt_qk_norm_rope_kv(open(cur).read())
                cur = os.path.join(td, "adapted.rt")
                open(cur, "w").write(adapted)
            nxt = os.path.join(td, f"stage{i}.rt")
            run_stage(name, cur, nxt)
            src = open(nxt).read()
            if i + 1 < len(STAGES):
                src = normalize_labels(src)
                cur = os.path.join(td, f"stage{i}-norm.rt")
                open(cur, "w").write(src)
    # Final relabel (banner currently v18 kv=f16 from kvf16).
    src, n = re.subn(r'println!\("v[0-9][^"\s]* attn=\{',
                     'println!("v19-kvf16 attn={', src)
    assert n == 1
    assert "kv=f16 kv_bytes_token={}" in src
    src = re.sub(r"// Engine-v18-kvf16:[^\n]*\n(?://[^\n]*\n)*?"
                 r"// Engine-v17:",
                 "// Engine-v19-kvf16: v19-topk stack (i16fix s181\n"
                 "// + fusedrope s146 + argmax s153 + simdquant\n"
                 "// s183 + topk s182) + f16 KV cache (s149;\n"
                 "// numerics CHANGE, NOT bit-identical to v17).\n"
                 "// Stacked by engine-v19-kvf16/transform.py\n"
                 "// (s192). Base: Engine-v17:", src, count=1)
    # Presence gates: every transform landed exactly once.
    assert src.count("fn qk_norm_rope_kv(") == 1
    assert src.count("argmax_r32_q6") == 3
    assert src.count("fn quantize_block_scalar(x:") == 1
    assert src.count("fn f32_to_f16(") == 1
    assert src.count("fn kv16_load(") == 1
    assert "kcache: &mut [u16], vcache: &mut [u16]" in src
    assert "copy_to_slice(&mut kcache" not in src
    assert "copy_to_slice(&mut vcache" not in src
    assert "(q4 * q8).reduce_sum()" not in src  # i16fix split
    assert "mul_add" not in src
    open(OUT, "w").write(src)
    print(f"engine.rt written: {len(src.splitlines())} lines")
    print(f"v19-kvf16 sha256={hashlib.sha256(src.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
