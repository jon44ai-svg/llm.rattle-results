#!/usr/bin/env python3
"""engine-v4 = engine-v2 with perf-prefill2 n4 Q4 prefill.

Patches (each asserted, exact-count):
1. Header/usage renamed v2 -> v4, n4 noted.
2. Orig-layout Q4 prefill: matmat_tlane4_q4 body replaced by
   perf-prefill2 variants.rt q4_n4 verbatim (named accumulators,
   scales/mins precomputed per (row-tile, block); 28.2-28.3
   Gelem/s attn_q T=128 [VM t1] vs tlane4 24.5-24.9), adapted
   only: fn renamed matmat_n4_q4, unused at16 param dropped,
   q4k_scale_min -> scale_min (engine name). Same integer S/M
   and f32 epilogue order => bit-identical.
3. Repack-native Q4 prefill (matmat_rep_q4): same n4 change
   applied to its tlane4 inner loop -- array accumulators
   s_acc[i]/acc_a[i] become named s_acc_0..3/acc_a_0..3 etc.
   (scales/mins were already precomputed there); transpose of
   the r64-nib segment into wu_all unchanged.
4. Q6 prefill unchanged in both paths: perf-prefill2 verdict is
   plain tlane is best (21.4 Gelem/s ffn_down T=128; every
   named/R>1/dual/f32/l16 variant cliffs to 2.5-7.4), and
   engine-v2 already runs tlane Q6 (orig) / named-single-row
   tlane-shape Q6 (repack).
Decode (repacked r64-nib/r32-i8), tokenizer, sampler, and
--prefill orig-drop (arena through first prefill, dropped
before decode) are untouched from engine-v2.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v2", "engine.rt")
VAR = os.path.join(HERE, "..", "perf-prefill2", "variants.rt")
OUT = os.path.join(HERE, "engine.rt")

src = open(SRC).read()
var = open(VAR).read()


def sub1(text, old, new, what):
    assert text.count(old) == 1, f"{what}: count={text.count(old)}"
    return text.replace(old, new)


# 1. header + usage
src = sub1(src, "// Engine-v2: engine-repack + repack-native prefill, in-engine",
           "// Engine-v4: engine-v2 with perf-prefill2 n4 Q4 prefill\n"
           "// (named accumulators + precomputed scales/mins, both the\n"
           "// orig-layout and repack-native paths; Q6 stays tlane --\n"
           "// perf-prefill2 best, named Q6 variants cliff). Repacked\n"
           "// decode, tokenizer/sampler, orig-drop unchanged. Base:\n"
           "// Engine-v2: engine-repack + repack-native prefill, in-engine",
           "header")
src = sub1(src, "// Usage: engine_v2 <file.gguf>",
           "// Usage: engine_v4 <file.gguf>", "usage")

# 2. orig Q4: tlane4 -> n4 (verbatim q4_n4, minimal adaptation)
m = re.search(r"\nfn q4_n4\(.*?\n\}\n", var, re.S)
assert m, "q4_n4 not found in variants.rt"
n4 = m.group(0).strip("\n")
n4 = sub1(n4, "fn q4_n4(data: &[u8], rows: usize, cols: usize, at: &ActsT,\n"
              "            at16: &Acts16, t_count: usize, out: &mut [f32]) {\n"
              "    let _ = at16;\n",
          "fn matmat_n4_q4(data: &[u8], rows: usize, cols: usize,\n"
          "                at: &ActsT, t_count: usize, out: &mut [f32]) {\n",
          "n4 signature")
assert n4.count("q4k_scale_min") == 1
n4 = n4.replace("q4k_scale_min", "scale_min")
assert "at16" not in n4 and "Acts16" not in n4

old_fn = re.search(
    r"// ---- tlane4: R=4 row tile.*?^fn matmat_tlane4_q4\(.*?^\}\n",
    src, re.S | re.M)
assert old_fn, "matmat_tlane4_q4 not found"
new_block = (
    "// ---- n4: R=4 row tile, named accumulators, scales/mins ----\n"
    "// precomputed per (row-tile, block) (perf-prefill2 q4_n4\n"
    "// verbatim via transform.py; 28.3 vs tlane4 24.9 Gelem/s\n"
    "// attn_q T=128 [VM t1]). Act load+cast shared across 4 rows;\n"
    "// epilogue per token-chunk from the S/M vectors, same integer\n"
    "// sums and f32 order as tlane4 => bit-identical. Rows must be\n"
    "// a multiple of 4 (all Qwen3-0.6B matvec shapes are; engine\n"
    "// falls back to tlane for a remainder).\n\n" + n4 + "\n")
src = src[:old_fn.start()] + new_block + src[old_fn.end():]

src = sub1(src, "        matmat_tlane4_q4(data, w.rows, w.cols, at, t_count, out);",
           "        matmat_n4_q4(data, w.rows, w.cols, at, t_count, out);",
           "dispatch")
src = sub1(src, "/// Q4_K rows%4==0 tlane4, Q4_K else tlane, Q6_K tlane.",
           "/// Q4_K rows%4==0 n4, Q4_K else tlane, Q6_K tlane (best Q6).",
           "dispatch doc")
src = sub1(src, "// bit-identical to the per-token intdot path. Q4_K tlane4 (R=4 row\n"
                "// tile, rows%4==0), Q6_K tlane R=1 (tlane4-Q6 codegen cliff there).",
           "// bit-identical to the per-token intdot path. Q4_K n4 (R=4 row\n"
           "// tile, rows%4==0, perf-prefill2), Q6_K tlane R=1 (named/R>1\n"
           "// Q6 codegen cliff in perf-prefill2; tlane is the Q6 best).",
           "section doc")

# 3. repack-native Q4: named accumulators in matmat_rep_q4 inner loop
def rep_inner():
    L = []
    a = L.append
    a("                let mut c = 0;")
    a("                while c < t_count / 32 {")
    for i in range(4):
        a(f"                    let mut s_acc_{i} = Simd::<i32, 32>::splat(0);")
        a(f"                    let mut m_acc_{i} = Simd::<i32, 32>::splat(0);")
    a("                    let mut j = 0;")
    a("                    while j < 8 {")
    for i in range(4):
        a(f"                        let mut acc_a_{i} = Simd::<i16, 32>::splat(0);")
        a(f"                        let mut acc_b_{i} = Simd::<i16, 32>::splat(0);")
    for lo, hi, acc in ((0, 16, "a"), (16, 32, "b")):
        a(f"                        let mut k = {lo};")
        a(f"                        while k < {hi} {{")
        a("                            let col = b * 256 + j * 32 + k;")
        a("                            let act = Simd::<i8, 32>::from_slice(")
        a("                                &at.qs[col * t_count + c * 32")
        a("                                    ..col * t_count + c * 32 + 32]).cast::<i16>();")
        for i in range(4):
            a(f"                            acc_{acc}_{i} += act * Simd::splat("
              f"wu_all[j * 32 + k][quad * 4 + {i}] as i16);")
        a("                            k += 1;")
        a("                        }")
    a("                        let bs0 = Simd::<i16, 32>::from_slice(")
    a("                            &at.bsums[(b * 16 + 2 * j) * t_count + c * 32")
    a("                                ..(b * 16 + 2 * j) * t_count + c * 32 + 32])")
    a("                            .cast::<i32>();")
    a("                        let bs1 = Simd::<i16, 32>::from_slice(")
    a("                            &at.bsums[(b * 16 + 2 * j + 1) * t_count + c * 32")
    a("                                ..(b * 16 + 2 * j + 1) * t_count + c * 32 + 32])")
    a("                            .cast::<i32>();")
    a("                        let bs = bs0 + bs1;")
    for i in range(4):
        a(f"                        let dvec_{i} = acc_a_{i}.cast::<i32>()"
          f" + acc_b_{i}.cast::<i32>();")
        a(f"                        s_acc_{i} += dvec_{i} * Simd::splat(scales[{i}][j]);")
        a(f"                        m_acc_{i} += bs * Simd::splat(mins[{i}][j]);")
    a("                        j += 1;")
    a("                    }")
    for i in range(4):
        a(f"                    let s_lane = s_acc_{i}.to_array();")
        a(f"                    let m_lane = m_acc_{i}.to_array();")
        a("                    let mut lane = 0;")
        a("                    while lane < 32 {")
        a("                        let t = c * 32 + lane;")
        a(f"                        out[(r + {i}) * t_count + t] +="
          " at.d[b * t_count + t]")
        a(f"                            * (ds[{i}] * s_lane[lane] as f32")
        a(f"                                - dmins[{i}] * m_lane[lane] as f32);")
        a("                        lane += 1;")
        a("                    }")
    a("                    c += 1;")
    a("                }")
    return "\n".join(L) + "\n"


rep = re.search(
    r"(fn matmat_rep_q4\(.*?)(                let mut c = 0;\n"
    r"                while c < t_count / 32 \{.*?                \}\n)"
    r"(                quad \+= 1;)",
    src, re.S)
assert rep, "matmat_rep_q4 inner loop not found"
src = src[:rep.start()] + rep.group(1) + rep_inner() + rep.group(3) \
    + src[rep.end():]

src = sub1(src, "/// Batched prefill matmat reading r64-nib: tlane4 inner loop\n"
                "/// verbatim. Per (row-group, block) the packed u segment is\n"
                "/// transposed once into wu_all[pos][row] (sequential read\n"
                "/// and write of 8 KiB / 16 KiB), then the group's 16 row-quads run tlane4 from it;",
           "/// Batched prefill matmat reading r64-nib: n4 inner loop\n"
           "/// (named accumulators, perf-prefill2; scales/mins already\n"
           "/// precomputed here). Per (row-group, block) the packed u\n"
           "/// segment is transposed once into wu_all[pos][row]\n"
           "/// (sequential read and write of 16 KiB), then the group's\n"
           "/// 16 row-quads run n4 from it;",
           "rep doc")
src = sub1(src, "/// Prefill matmat dispatch: arena (orig-drop mode, before drop)\n"
                "/// reads original tlane; otherwise repacked layouts, with the",
           "/// Prefill matmat dispatch: arena (orig-drop mode, before drop)\n"
           "/// reads original n4-Q4/tlane-Q6; otherwise repacked layouts\n"
           "/// (n4-Q4/tlane-shape-Q6), with the",
           "dispatch doc 2")

assert "matmat_tlane4_q4" not in src
assert src.count("fn matmat_n4_q4") == 1
assert src.count("s_acc_0") >= 2  # orig n4 uses s_acc_0_0; rep s_acc_0
open(OUT, "w").write(src)
print(f"wrote {OUT}: {len(src.splitlines())} lines")
