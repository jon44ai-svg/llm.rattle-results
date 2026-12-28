#!/usr/bin/env python3
"""engine-v11 = engine-v10 + i16 prefill scratch (perf-prefill3
follow-ups 1+2, plus the repack-Q6 counterpart of 1), nothing else.

perf-prefill3 verdict: the win is scratch width, not the extract.
u8/i8 scratch splat = movzbl/movsx + vmovq + vpbroadcastw
(shuffle-port bound); i16 scratch splat = vpbroadcastw mem direct.
v10 already applied this to orig-layout Q4 n4 wu. Remaining
prefill matmat splat sites in v10, all converted here:

(1) Q6 tlane wc [i8;256] -> [i16;256] (follow-up 1):
    q6k_block_t_tlane signature + centered store
    ((low|(high<<4)) as i32 - 32) as i16 (values -32..31,
    unchanged), 2 inner splats drop `as i16`;
    matmat_tlane_q6 scratch decl. Orig-drop prefill Q6 path.
(2) Repack Q4 wu_all [[u8;64];256] -> [[i16;64];256]
    (follow-up 2): matmat_rep_q4 transpose stores
    (byte & 0x0f) as i16 / (byte >> 4) as i16 (values 0..15,
    unchanged; scalar transpose kept -- byte pairs are adjacent
    rows, vector extract would be a strided store, and
    perf-prefill3 showed unpack itself is hidden), 8 inner
    splats drop `as i16`. Scratch 16 -> 32 KiB.
(3) Repack Q6 wc_all [[i8;32];256] -> [[i16;32];256]:
    matmat_rep_q6 transpose store rep.c[...] as i16 (values
    -32..31, unchanged), 2 inner splats drop `as i16`.
    Scratch 8 -> 16 KiB. Not named in perf-prefill3's follow-up
    list (its audit named the tlane wc); included as the exact
    repack-mode counterpart of (1) -- without it repack prefill
    Q6 keeps the vmovq splat while orig-drop Q6 loses it.
    Bench vs v10 interleaved is the keep/drop evidence.

Same values, same accumulation order/epilogue everywhere =>
bit-identical f32/ids by construction. Deliberately untouched:
tlane-fallback Q4 wu [u8;256] (follow-up 3; no Qwen3-0.6B shape
hits rows%4!=0), embed extract_q4_wu/extract_q6_wc (scalar f32
dequant, no splat), all decode kernels, chunk plumbing,
attention, norms, RoPE, sampler, load/repack layouts.

Also labelling only: header banner, usage, `v10 attn=` -> v11.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V10 = os.path.join(HERE, "..", "engine-v10", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")


def extract_fn(src, sig_anchor):
    """Fn text from sig_anchor line to its closing brace at col 0."""
    i = src.index(sig_anchor)
    j = src.index("\n}\n", i) + 3
    return src[i:j]


def sub1(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new, 1)


def subn(src, old, new, n, what):
    assert src.count(old) == n, (what, src.count(old), n)
    return src.replace(old, new)


def main():
    src = open(V10).read()
    v10_lines = len(src.splitlines())

    # ---- (1) Q6 tlane wc i8 -> i16 ----
    fn = extract_fn(src, "fn q6k_block_t_tlane(")
    assert "wc: &mut [i8; 256]" in fn
    new = sub1(fn, "t_out: &mut [i32], wc: &mut [i8; 256]) {",
               "t_out: &mut [i32], wc: &mut [i16; 256]) {", "wc sig")
    new = sub1(new, "((low | (high << 4)) as i32 - 32) as i8;",
               "((low | (high << 4)) as i32 - 32) as i16;", "wc store")
    new = subn(new, "Simd::splat(wc[j * 16 + k] as i16)",
               "Simd::splat(wc[j * 16 + k])", 2, "wc splats")
    assert "as i16" not in new.split("let mut c = 0;")[1]
    src = sub1(src, fn, new, "q6k_block_t_tlane splice")

    fn = extract_fn(src, "fn matmat_tlane_q6(")
    new = sub1(fn, "let mut wc = [0i8; 256];",
               "let mut wc = [0i16; 256];", "wc decl")
    src = sub1(src, fn, new, "matmat_tlane_q6 splice")

    # ---- (2) repack Q4 wu_all u8 -> i16 ----
    fn = extract_fn(src, "fn matmat_rep_q4(")
    new = sub1(fn, "let mut wu_all = [[0u8; 64]; 256];",
               "let mut wu_all = [[0i16; 64]; 256];", "wu_all decl")
    new = sub1(new, "wu_all[pos][2 * p] = byte & 0x0f;",
               "wu_all[pos][2 * p] = (byte & 0x0f) as i16;",
               "wu_all lo store")
    new = sub1(new, "wu_all[pos][2 * p + 1] = byte >> 4;",
               "wu_all[pos][2 * p + 1] = (byte >> 4) as i16;",
               "wu_all hi store")
    for r in range(4):
        new = subn(
            new,
            f"Simd::splat(wu_all[j * 32 + k][quad * 4 + {r}] as i16)",
            f"Simd::splat(wu_all[j * 32 + k][quad * 4 + {r}])",
            2, f"wu_all splats r{r}")
    assert not [ln for ln in new.splitlines()
                if "splat(wu_all" in ln and "as i16" in ln]
    # comment: scratch size in the fn doc above is outside fn text;
    # fix the 16 KiB mention in the transpose comment block below.
    src = sub1(src, fn, new, "matmat_rep_q4 splice")
    src = sub1(src, "/// (sequential read and write of 16 KiB), then the group's",
               "/// (sequential read and write of 32 KiB i16), then the group's",
               "wu_all doc KiB")

    # ---- (3) repack Q6 wc_all i8 -> i16 ----
    fn = extract_fn(src, "fn matmat_rep_q6(")
    new = sub1(fn, "let mut wc_all = [[0i8; 32]; 256];",
               "let mut wc_all = [[0i16; 32]; 256];", "wc_all decl")
    new = sub1(new, "wc_all[pos][lane] = rep.c[c_base + pos * 32 + lane];",
               "wc_all[pos][lane] =\n"
               "                        rep.c[c_base + pos * 32 + lane] as i16;",
               "wc_all store")
    new = subn(new, "wc_all[j * 16 + k][lane] as i16);",
               "wc_all[j * 16 + k][lane]);", 2, "wc_all splats")
    assert not [ln for ln in new.splitlines()
                if "wc_all[j" in ln and "as i16" in ln]
    src = sub1(src, fn, new, "matmat_rep_q6 splice")

    # untouched sites stay untouched (scope guards)
    assert src.count("let mut wu = [0u8; 256];") == 2  # tlane fb + embed
    assert src.count("wc: &mut [i8; 256]") == 1  # extract_q6_wc only
    assert src.count("let mut wc = [0i8; 256];") == 1  # embed_any only
    assert src.count("[[0i16; 256]; 4]") == 1  # v10 n4 wu unchanged

    # ---- labelling ----
    subs = [
        ("// Engine-v10: engine-v8 + perf-decode-q6 r32-i8-2acci Q6_K",
         "// Engine-v11: engine-v10 + i16 prefill scratch\n"
         "// (perf-prefill3 follow-ups: Q6 tlane wc [i16;256],\n"
         "// repack Q4 wu_all [[i16;64];256], repack Q6 wc_all\n"
         "// [[i16;32];256]; direct vpbroadcastw mem splat, no\n"
         "// movzbl/movsx+vmovq). Bit-identical ids.\n"
         "// Base:\n"
         "// Engine-v10: engine-v8 + perf-decode-q6 r32-i8-2acci Q6_K"),
        ("// Usage: engine_v10 <file.gguf>", "// Usage: engine_v11 <file.gguf>"),
        ('eprintln!("usage: engine_v10 <file.gguf>',
         'eprintln!("usage: engine_v11 <file.gguf>'),
        ('println!("v10 attn={} debug={} chunk={} rope_table_bytes={}"',
         'println!("v11 attn={} debug={} chunk={} rope_table_bytes={}"'),
    ]
    for a, b in subs:
        src = sub1(src, a, b, a)

    open(OUT, "w").write(src)
    print(f"engine.rt written: {len(src.splitlines())} lines "
          f"(v10 {v10_lines})")


if __name__ == "__main__":
    sys.exit(main())
