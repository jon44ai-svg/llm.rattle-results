#!/usr/bin/env python3
"""engine-v10 = engine-v8 + two kernel merges, nothing else.

(1) Q6 decode r32-i8-2acci from ../perf-decode-q6/body.rt:
    q6_t_r32_2acci extracted verbatim, renamed q6_t_r32, spliced
    over v8's q6_t_r32 (cols 0-7 -> acc_a then 8-15 -> acc_b, two
    sequential vpaddw chains; 2acci: even cols -> acc_a, odd ->
    acc_b, interleaved k += 2). Same 276 B/block layout/converter,
    dispatch untouched. Each acc still sums 8 products
    (|acc| <= 8*32*127 = 32512 < 32767, no i16 overflow in either
    grouping), integer add exact => T and all f32 bit-identical.
    perf-decode-q6: token_embd paired 1.019-1.034x vs r32-i8.

(2) Prefill Q4 n4 i16 wu (n4vx16i16) from ../perf-prefill3
    (gen.py/variants.rt q4_n4vx16i16): in matmat_n4_q4 only --
    wu [[u8;256];4] -> [[i16;256];4], scalar byte&0x0f / byte>>4
    unpack -> vector Simd<u8,32>.cast::<i16>() extract stored to
    i16 wu, inner splats drop `as i16` (vpbroadcastw mem direct,
    no movzbl+vmovq shuffle-port cost). Same values (0..15),
    same accumulation order/epilogue => bit-identical f32.
    perf-prefill3: +14-15% attn T=128, +18% T=64 kernel.
    Scope note: this is the orig-layout n4 path (orig-drop
    prefill). Repack-native matmat_rep_q4 wu_all, tlane fallback
    wu, and Q6 tlane wc stay u8/i8 (perf-prefill3 follow-ups,
    not this merge).

Also labelling only: header banner, usage, `v8 attn=` -> v10.
Chunk plumbing, attention, norms, RoPE, sampler, load/repack,
Q4 decode untouched.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V8 = os.path.join(HERE, "..", "engine-v8", "engine.rt")
BODY = os.path.join(HERE, "..", "perf-decode-q6", "body.rt")
VARIANTS = os.path.join(HERE, "..", "perf-prefill3", "variants.rt")
OUT = os.path.join(HERE, "engine.rt")


def extract_fn(src, sig_anchor):
    """Fn text from sig_anchor line to its closing brace at col 0."""
    i = src.index(sig_anchor)
    j = src.index("\n}\n", i) + 3
    return src[i:j]


def sub1(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new, 1)


def main():
    src = open(V8).read()
    v8_lines = len(src.splitlines())
    body = open(BODY).read()
    variants = open(VARIANTS).read()

    # ---- (1) Q6 decode 2acci, verbatim from perf-decode-q6 ----
    new_q6 = extract_fn(body, "fn q6_t_r32_2acci(")
    assert "k += 2;" in new_q6
    assert "act.qs[j * 16 + k] as i16" in new_q6
    assert "act.qs[j * 16 + k + 1] as i16" in new_q6
    assert new_q6.count("acc_a +=") == 1
    assert new_q6.count("acc_b +=") == 1
    new_q6 = new_q6.replace("fn q6_t_r32_2acci(", "fn q6_t_r32(", 1)
    assert "2acci" not in new_q6
    banner = ("/// r32-i8-2acci (perf-decode-q6): even cols -> acc_a,\n"
              "/// odd cols -> acc_b, interleaved k loop; same layout/\n"
              "/// converter as v8 r32-i8, bit-identical T.\n")
    new_q6 = banner + new_q6

    old_q6 = extract_fn(src, "fn q6_t_r32(")
    assert "while k < 8 {" in old_q6 and "while k < 16 {" in old_q6
    assert "k += 2;" not in old_q6
    src = sub1(src, old_q6, new_q6, "q6_t_r32 splice")
    assert src.count("fn q6_t_r32(") == 1

    # ---- (2) prefill n4vx16i16, lines verified vs variants.rt ----
    var_fn = extract_fn(variants, "fn q4_n4vx16i16(")
    assert "let mut wu = [[0i16; 256]; 4];" in var_fn
    assert "Simd::splat(wu[0][j * 32 + k])" in var_fn

    n4 = extract_fn(src, "fn matmat_n4_q4(")
    assert "let mut wu = [[0u8; 256]; 4];" in n4
    old_unpack = """\
                let mut group = 0;
                while group < 4 {
                    let mut lane = 0;
                    while lane < 32 {
                        let byte = blk[16 + 32 * group + lane];
                        wu[i][64 * group + lane] = byte & 0x0f;
                        wu[i][64 * group + 32 + lane] = byte >> 4;
                        lane += 1;
                    }
                    group += 1;
                }
"""
    # n4vx16i16 unpack, verbatim from perf-prefill3 gen.py output
    new_unpack = """\
                // n4vx16i16 (perf-prefill3): vector i16-domain
                // extract into i16 wu; splat is vpbroadcastw mem.
                let mut group = 0;
                while group < 4 {
                    let v = Simd::<u8, 32>::from_slice(
                        &blk[16 + 32 * group..16 + 32 * group + 32])
                        .cast::<i16>();
                    (v & Simd::splat(0x0f))
                        .copy_to_slice(&mut wu[i][64 * group..64 * group + 32]);
                    (v >> Simd::splat(4))
                        .copy_to_slice(&mut wu[i][64 * group + 32..64 * group + 64]);
                    group += 1;
                }
"""
    for ln in new_unpack.splitlines():
        if ln.strip() and not ln.strip().startswith("//"):
            assert ln in var_fn, ln
    assert n4.count(old_unpack) == 1
    new_n4 = n4.replace(old_unpack, new_unpack, 1)
    new_n4 = sub1(new_n4, "let mut wu = [[0u8; 256]; 4];",
                  "let mut wu = [[0i16; 256]; 4];", "wu type")
    for r in range(4):
        old_splat = f"Simd::splat(wu[{r}][j * 32 + k] as i16)"
        assert new_n4.count(old_splat) == 2, (r, new_n4.count(old_splat))
        assert f"Simd::splat(wu[{r}][j * 32 + k])" in var_fn
        new_n4 = new_n4.replace(
            old_splat, f"Simd::splat(wu[{r}][j * 32 + k])")
    assert "as i16)" not in new_n4.split("let mut c = 0;")[1] \
        .split("let bs0_0")[0]
    src = sub1(src, n4, new_n4, "matmat_n4_q4 splice")
    assert src.count("fn matmat_n4_q4(") == 1
    # tlane / repack-native unpack sites deliberately untouched
    assert src.count("wu[64 * group + lane] = byte & 0x0f;") == 1
    assert src.count("wu_all[pos][2 * p] = byte & 0x0f;") == 1

    # ---- labelling ----
    subs = [
        ("// Engine-v8: engine-v7 + --chunk 32|64|128 prefill option",
         "// Engine-v10: engine-v8 + perf-decode-q6 r32-i8-2acci Q6_K\n"
         "// decode (even/odd cols interleaved into the two i16 acc\n"
         "// chains; same 276 B/block layout/converter) + perf-prefill3\n"
         "// n4vx16i16 Q4 prefill (i16 wu, vector x16 extract, direct\n"
         "// i16 splat; orig-layout n4 path only). Bit-identical ids.\n"
         "// Base:\n"
         "// Engine-v8: engine-v7 + --chunk 32|64|128 prefill option"),
        ("// Usage: engine_v8 <file.gguf>", "// Usage: engine_v10 <file.gguf>"),
        ('eprintln!("usage: engine_v8 <file.gguf>',
         'eprintln!("usage: engine_v10 <file.gguf>'),
        ('println!("v8 attn={} debug={} chunk={} rope_table_bytes={}"',
         'println!("v10 attn={} debug={} chunk={} rope_table_bytes={}"'),
    ]
    for a, b in subs:
        src = sub1(src, a, b, a)

    open(OUT, "w").write(src)
    print(f"engine.rt written: {len(src.splitlines())} lines "
          f"(v8 {v8_lines}; q6 kernel {len(old_q6.splitlines())} -> "
          f"{len(new_q6.splitlines())}, n4 {len(n4.splitlines())} -> "
          f"{len(new_n4.splitlines())})")


if __name__ == "__main__":
    sys.exit(main())
