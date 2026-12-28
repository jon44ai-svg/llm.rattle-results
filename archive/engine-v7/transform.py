#!/usr/bin/env python3
"""engine-v7 = engine-v6 + perf-decode2 r64-nib-x16-u4 Q4 decode kernel.

Reads ../engine-v6/engine.rt, replaces q4_sm_nib64 (the r64-nib
repacked Q4_K decode block kernel, byte-domain nibble extract
`(bytes & 0x0f).cast::<i16>()` / `(bytes >> 4).cast::<i16>()`,
k-loop x1) with q4_sm_nib64_x16_u4 extracted verbatim from
../perf-decode2/body.rt (i16-domain extract
`v = bytes.cast::<i16>(); v & 0x0f; v >> 4`, manual k-unroll x4),
renaming only the fn (q4_sm_nib64_x16_u4 -> q4_sm_nib64, so
matvec_nib64_q4 dispatch is untouched) and the layout type
(RepNib64 -> RepQ4Nib64; fields identical, same 152 B/block
layout, same convert_q4_nib64 converter). Integer accumulation
order is unchanged (unroll keeps k sequence), so S/M and all
downstream f32 are bit-identical to v6 by construction; the
Q1/pp128 checks in README verify it end to end.

Also: header banner + usage + `v6 attn=` line -> v7 (output
labelling only). Nothing else changes: prefill (n4/tlane/
repack-native), Q6 r32-i8 decode, int-simd fallback
(q4k_block_sm_simd, fallback=0 on Qwen3-0.6B), attention,
norms, RoPE, sampler untouched.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.join(HERE, "..", "engine-v6", "engine.rt")
BODY = os.path.join(HERE, "..", "perf-decode2", "body.rt")
OUT = os.path.join(HERE, "engine.rt")


def extract_fn(src, sig_anchor):
    """Return fn text from sig_anchor line to its closing brace at col 0."""
    i = src.index(sig_anchor)
    j = src.index("\n}\n", i) + 3
    return src[i:j]


def main():
    v6 = open(V6).read()
    body = open(BODY).read()

    # --- new kernel, verbatim from perf-decode2 ---
    new = extract_fn(body, "fn q4_sm_nib64_x16_u4(")
    # 8 extract casts (2 loops x unroll 4) + 4 scale/min epilogue casts
    assert new.count(".cast::<i16>();") == 8, new.count(".cast::<i16>();")
    assert ">> Simd::splat(4)" in new and "& Simd::splat(0x0f)" in new
    assert "k += 4;" in new
    new = new.replace("fn q4_sm_nib64_x16_u4(", "fn q4_sm_nib64(", 1)
    new = new.replace("&RepNib64", "&RepQ4Nib64", 1)
    assert "RepNib64" not in new and "x16_u4" not in new
    banner = ("/// r64-nib-x16-u4 (perf-decode2): i16-domain nibble\n"
              "/// extract + k-unroll x4; same layout/converter and\n"
              "/// accumulation order as v6 r64-nib, bit-identical S/M.\n")
    new = banner + new

    # --- splice over v6 q4_sm_nib64 ---
    old = extract_fn(v6, "fn q4_sm_nib64(")
    assert "(bytes & Simd::splat(0x0f)).cast::<i16>()" in old
    assert v6.count(old) == 1
    src = v6.replace(old, new, 1)
    # byte-domain extract must be gone from the decode kernel;
    # the only remaining site is the int-simd fallback (line ~970).
    assert src.count("(bytes & Simd::splat(0x0f)).cast::<i16>()") == 1
    assert src.count("(bytes >> Simd::splat(4)).cast::<i16>()") == 1

    # --- labelling: banner, usage, v6 attn= line ---
    subs = [
        ("// Engine-v6: engine-v5 + SIMD prefill attention (chunk T=32,",
         "// Engine-v7: engine-v6 + perf-decode2 r64-nib-x16-u4 Q4_K\n"
         "// decode kernel (i16-domain nibble extract, k-unroll x4;\n"
         "// same 152 B/block layout/converter, bit-identical ids).\n"
         "// Base:\n"
         "// Engine-v6: engine-v5 + SIMD prefill attention (chunk T=32,"),
        ("// Usage: engine_v6 <file.gguf>", "// Usage: engine_v7 <file.gguf>"),
        ('eprintln!("usage: engine_v6 <file.gguf>',
         'eprintln!("usage: engine_v7 <file.gguf>'),
        ('println!("v6 attn={} debug={} rope_table_bytes={}"',
         'println!("v7 attn={} debug={} rope_table_bytes={}"'),
    ]
    for a, b in subs:
        assert src.count(a) == 1, a
        src = src.replace(a, b, 1)

    open(OUT, "w").write(src)
    print(f"engine.rt written: {len(src.splitlines())} lines "
          f"(v6 {len(v6.splitlines())}, kernel {len(old.splitlines())}"
          f" -> {len(new.splitlines())} lines)")


if __name__ == "__main__":
    sys.exit(main())
