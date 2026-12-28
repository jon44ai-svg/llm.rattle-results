#!/usr/bin/env python3
"""engine-v9 = engine-v7 + perf-decode-q6 r32-i8-2acci Q6 decode kernel.

Reads ../engine-v7/engine.rt, replaces q6_t_r32 (the r32-i8
repacked Q6_K decode block kernel: cols 0-7 into i16 acc_a, then
8-15 into acc_b, two sequential dependent vpaddw chains) with
q6_t_r32_2acci extracted verbatim from ../perf-decode-q6/body.rt
(even cols -> acc_a, odd cols -> acc_b, interleaved in one k
loop, k += 2), renaming only the fn (q6_t_r32_2acci -> q6_t_r32,
so matvec_r32_q6 dispatch is untouched). Same 276 B/block layout,
same convert_q6 converter, same repacked bytes. Each accumulator
still sums exactly 8 products (|c| <= 32, |qs| <= 127, so
|acc| <= 8*32*127 = 32512 < 32767: no i16 overflow in either
grouping) and integer addition is exact, so T and all downstream
f32 are bit-identical to v7 by construction; the Q1/pp128 checks
in README verify it end to end. perf-decode-q6 measured the
kernel at token_embd paired 1.019-1.034x vs r32-i8 [VM t1].

Also: header banner + usage + `v7 attn=` line -> v9 (output
labelling only). Nothing else changes: Q4 r64-nib-x16-u4 decode,
prefill (n4/tlane/repack-native; matmat_rep_q6 prefill path
untouched), int-simd fallback, attention, norms, RoPE, sampler
untouched.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V7 = os.path.join(HERE, "..", "engine-v7", "engine.rt")
BODY = os.path.join(HERE, "..", "perf-decode-q6", "body.rt")
OUT = os.path.join(HERE, "engine.rt")


def extract_fn(src, sig_anchor):
    """Return fn text from sig_anchor line to its closing brace at col 0."""
    i = src.index(sig_anchor)
    j = src.index("\n}\n", i) + 3
    return src[i:j]


def main():
    v7 = open(V7).read()
    body = open(BODY).read()

    # --- new kernel, verbatim from perf-decode-q6 ---
    new = extract_fn(body, "fn q6_t_r32_2acci(")
    assert "k += 2;" in new
    assert "act.qs[j * 16 + k] as i16" in new
    assert "act.qs[j * 16 + k + 1] as i16" in new
    assert new.count("acc_a +=") == 1 and new.count("acc_b +=") == 1
    new = new.replace("fn q6_t_r32_2acci(", "fn q6_t_r32(", 1)
    assert "2acci" not in new
    banner = ("/// r32-i8-2acci (perf-decode-q6): even cols -> acc_a,\n"
              "/// odd cols -> acc_b, interleaved k loop; same layout/\n"
              "/// converter as v7 r32-i8, bit-identical T.\n")
    new = banner + new

    # --- splice over v7 q6_t_r32 ---
    old = extract_fn(v7, "fn q6_t_r32(")
    assert "while k < 8 {" in old and "while k < 16 {" in old
    assert "k += 2;" not in old
    assert v7.count(old) == 1
    src = v7.replace(old, new, 1)
    # exactly one decode Q6 kernel, now the interleaved form
    assert src.count("fn q6_t_r32(") == 1
    assert src.count("k += 2;") == v7.count("k += 2;") + 1

    # --- labelling: banner, usage, v7 attn= line ---
    subs = [
        ("// Engine-v7: engine-v6 + perf-decode2 r64-nib-x16-u4 Q4_K",
         "// Engine-v9: engine-v7 + perf-decode-q6 r32-i8-2acci Q6_K\n"
         "// decode kernel (even/odd cols interleaved into the two i16\n"
         "// accumulator chains; same 276 B/block layout/converter,\n"
         "// bit-identical ids).\n"
         "// Base:\n"
         "// Engine-v7: engine-v6 + perf-decode2 r64-nib-x16-u4 Q4_K"),
        ("// Usage: engine_v7 <file.gguf>", "// Usage: engine_v9 <file.gguf>"),
        ('eprintln!("usage: engine_v7 <file.gguf>',
         'eprintln!("usage: engine_v9 <file.gguf>'),
        ('println!("v7 attn={} debug={} rope_table_bytes={}"',
         'println!("v9 attn={} debug={} rope_table_bytes={}"'),
    ]
    for a, b in subs:
        assert src.count(a) == 1, a
        src = src.replace(a, b, 1)

    open(OUT, "w").write(src)
    print(f"engine.rt written: {len(src.splitlines())} lines "
          f"(v7 {len(v7.splitlines())}, kernel {len(old.splitlines())}"
          f" -> {len(new.splitlines())} lines)")


if __name__ == "__main__":
    sys.exit(main())
