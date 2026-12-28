#!/usr/bin/env python3
"""s464: two attn-slab variants of shipped engine-v19-kvauto,
anchor-asserted, scoped to the f32 attn_prefill_pair slice only.

B kvouter: swap t/kv loops (slab-resident), inner body identical.
C bq2: 2 query tokens x 2 GQA heads share each K/V row load
(s419 slab2 in-engine), in-place softmax in the 4 cap buffers,
per-head arithmetic/order identical to shipped.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto", "engine.rt")
src = open(SRC).read()

FN = "fn attn_prefill_pair(q_c: &[f32], kcache: &[f32], vcache: &[f32],"
NEXT = "/// Chunk prefill attention dispatch, d==128"
assert src.count(FN) == 1 and src.count(NEXT) == 2  # f32 + f16
i = src.index(FN)
j = src.index(NEXT, i)  # f32 dispatch, before the f16 copy
# include the doc comment above the fn in the slice
doc = src.rindex("/// Chunk prefill attention, d==128, group==2", 0, i)
head, body, tail = src[:doc], src[doc:j], src[j:]
assert "attn_prefill_pair_f16" not in body

# ---- B kvouter: loop swap ----
old_hdr = """    let d = 128usize;
    let mut t = 0;
    while t < n {
        let pos = chunk_start + t;
        let mut kv = 0;
        while kv < nkv {
"""
new_hdr = """    let d = 128usize;
    let mut kv = 0;
    while kv < nkv {
        let mut t = 0;
        while t < n {
            let pos = chunk_start + t;
"""
assert body.count(old_hdr) == 1
b = body.replace(old_hdr, new_hdr)
old_tail = """            kv += 1;
        }
        t += 1;
    }
}
"""
new_tail = """            t += 1;
        }
        kv += 1;
    }
}
"""
assert b.count(old_tail) == 1, b.count(old_tail)
b = b.replace(old_tail, new_tail)
assert b != body
open(os.path.join(HERE, "engine_kvouter.rt"), "w").write(head + b + tail)
print(f"engine_kvouter.rt {len((head+b+tail).splitlines())} lines")

# ---- C bq2: generated slab2 fn ----
BUF = ["scores", "scores_b", "probs", "probs_b"]  # heads 0..3
L = []
A = L.append
A("/// s464 C bq2: 2 query tokens x 2 GQA heads share each K/V")
A("/// row load in chunk prefill attention (s419 slab2 in-engine).")
A("/// Per-head arithmetic/order identical to attn_prefill_pair")
A("/// (4-acc dot chunk pattern, scalar softmax ascending s,")
A("/// 8-acc weighted-V ascending s); softmax in-place in the 4")
A("/// cap buffers. Odd n: last token paired with itself.")
A("fn attn_prefill_pair(q_c: &[f32], kcache: &[f32], vcache: &[f32],")
A("                     attn_c: &mut [f32], li: usize, nq: usize,")
A("                     nkv: usize, cap: usize, chunk_start: usize,")
A("                     n: usize, scale: f32, scores: &mut [f32],")
A("                     probs: &mut [f32], scores_b: &mut [f32],")
A("                     probs_b: &mut [f32], scalar_dot: bool) {")
A("    let d = 128usize;")
A("    let mut t = 0;")
A("    while t < n {")
A("        let mut t1 = t + 1;")
A("        if t1 >= n { t1 = t; }")
A("        let pos0 = chunk_start + t;")
A("        let pos1 = chunk_start + t1;")
A("        let mut kv = 0;")
A("        while kv < nkv {")
A("            let kbase = (li * nkv + kv) * cap * d;")
for h in range(4):
    tok = "t" if h < 2 else "t1"
    A(f"            let qb{h} = {tok} * nq * d + (2 * kv + {h % 2}) * d;")
    A(f"            let mut mx{h} = -1000000.0f32;")
# phase 1 shared s <= pos0
A("            let mut s = 0;")
A("            while s <= pos0 {")
A("                let kb = kbase + s * d;")
A("                if scalar_dot {")
for h in range(4):
    A(f"                    let mut dot{h} = 0.0f32;")
A("                    let mut i = 0;")
A("                    while i < d {")
A("                        let kval = kcache[kb + i];")
for h in range(4):
    A(f"                        dot{h} += q_c[qb{h} + i] * kval;")
A("                        i += 1;")
A("                    }")
for h in range(4):
    A(f"                    {BUF[h]}[s] = dot{h} * scale;")
    A(f"                    if {BUF[h]}[s] > mx{h} {{ mx{h} = {BUF[h]}[s]; }}")
A("                    s += 1;")
A("                    continue;")
A("                }")
for h in range(4):
    for a in range(4):
        A(f"                let mut a{h}_{a} = Simd::<f32, 16>::splat(0.0);")
for c in range(8):
    off = c * 16
    A(f"                let k{c} = Simd::<f32, 16>::from_slice("
      f"&kcache[kb + {off}..kb + {off + 16}]);")
    for h in range(4):
        A(f"                a{h}_{c // 2} += k{c} * "
          f"Simd::<f32, 16>::from_slice(&q_c[qb{h} + {off}..qb{h} + {off + 16}]);")
for h in range(4):
    A(f"                {BUF[h]}[s] = ((a{h}_0 + a{h}_1) + "
      f"(a{h}_2 + a{h}_3)).reduce_sum() * scale;")
    A(f"                if {BUF[h]}[s] > mx{h} {{ mx{h} = {BUF[h]}[s]; }}")
A("                s += 1;")
A("            }")
# causal tail s = pos0+1 ..= pos1, heads 2,3 only
A("            while s <= pos1 {")
A("                let kb = kbase + s * d;")
A("                if scalar_dot {")
for h in (2, 3):
    A(f"                    let mut dot{h} = 0.0f32;")
A("                    let mut i = 0;")
A("                    while i < d {")
A("                        let kval = kcache[kb + i];")
for h in (2, 3):
    A(f"                        dot{h} += q_c[qb{h} + i] * kval;")
A("                        i += 1;")
A("                    }")
for h in (2, 3):
    A(f"                    {BUF[h]}[s] = dot{h} * scale;")
    A(f"                    if {BUF[h]}[s] > mx{h} {{ mx{h} = {BUF[h]}[s]; }}")
A("                    s += 1;")
A("                    continue;")
A("                }")
for h in (2, 3):
    for a in range(4):
        A(f"                let mut a{h}_{a} = Simd::<f32, 16>::splat(0.0);")
for c in range(8):
    off = c * 16
    A(f"                let k{c} = Simd::<f32, 16>::from_slice("
      f"&kcache[kb + {off}..kb + {off + 16}]);")
    for h in (2, 3):
        A(f"                a{h}_{c // 2} += k{c} * "
          f"Simd::<f32, 16>::from_slice(&q_c[qb{h} + {off}..qb{h} + {off + 16}]);")
for h in (2, 3):
    A(f"                {BUF[h]}[s] = ((a{h}_0 + a{h}_1) + "
      f"(a{h}_2 + a{h}_3)).reduce_sum() * scale;")
    A(f"                if {BUF[h]}[s] > mx{h} {{ mx{h} = {BUF[h]}[s]; }}")
A("                s += 1;")
A("            }")
# softmax in-place per head, ascending s (shipped op order)
for h in range(4):
    pos = "pos0" if h < 2 else "pos1"
    A(f"            let mut denom{h} = 0.0f32;")
    A("            s = 0;")
    A(f"            while s <= {pos} {{")
    A(f"                {BUF[h]}[s] = ({BUF[h]}[s] - mx{h}).exp();")
    A(f"                denom{h} += {BUF[h]}[s];")
    A("                s += 1;")
    A("            }")
    A(f"            guard_denom(denom{h});")
    A("            s = 0;")
    A(f"            while s <= {pos} {{")
    A(f"                {BUF[h]}[s] = {BUF[h]}[s] / denom{h};")
    A("                s += 1;")
    A("            }")
# phase 3 shared s <= pos0, 4 heads share each V row
for h in range(4):
    for o in range(8):
        A(f"            let mut o{h}_{o} = Simd::<f32, 16>::splat(0.0);")
A("            s = 0;")
A("            while s <= pos0 {")
A("                let vb = kbase + s * d;")
for h in range(4):
    A(f"                let p{h} = Simd::<f32, 16>::splat({BUF[h]}[s]);")
for c in range(8):
    off = c * 16
    A(f"                let v{c} = Simd::<f32, 16>::from_slice("
      f"&vcache[vb + {off}..vb + {off + 16}]);")
    for h in range(4):
        A(f"                o{h}_{c} += v{c} * p{h};")
A("                s += 1;")
A("            }")
# tail s = pos0+1 ..= pos1, heads 2,3
A("            while s <= pos1 {")
A("                let vb = kbase + s * d;")
for h in (2, 3):
    A(f"                let p{h} = Simd::<f32, 16>::splat({BUF[h]}[s]);")
for c in range(8):
    off = c * 16
    A(f"                let v{c} = Simd::<f32, 16>::from_slice("
      f"&vcache[vb + {off}..vb + {off + 16}]);")
    for h in (2, 3):
        A(f"                o{h}_{c} += v{c} * p{h};")
A("                s += 1;")
A("            }")
for h in range(4):
    for o in range(8):
        off = o * 16
        A(f"            o{h}_{o}.copy_to_slice("
          f"&mut attn_c[qb{h} + {off}..qb{h} + {off + 16}]);")
A("            kv += 1;")
A("        }")
A("        t += 2;")
A("    }")
A("}")
A("")
c = "\n".join(L)
open(os.path.join(HERE, "engine_bq2.rt"), "w").write(head + c + tail)
print(f"engine_bq2.rt {len((head+c+tail).splitlines())} lines "
      f"(src {len(src.splitlines())}, fn {len(L)} lines)")
