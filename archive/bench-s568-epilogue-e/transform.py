#!/usr/bin/env python3
"""s568: derive engine_ereg.rt from shipped engine-v19-kvauto.

Restructure matmat_n4_q4 + matmat_n8_q6 r->b->c into r->c->b
with named f32 eacc_i across blocks (epilogue E, s461).
Anchor-asserted: every replacement must match exactly the
expected count, else abort. Dot kernels untouched.
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto", "engine.rt")
src = open(SRC).read()


def sub1(text, old, new, tag):
    n = text.count(old)
    assert n == 1, f"{tag}: anchor count {n} != 1"
    return text.replace(old, new)


def restructure(text, fn, rows_tile, scratch_decl, epi_re, epi_new, tag):
    # 1. loop swap: r -> b becomes r -> c (+eacc decls) -> b
    eacc = "".join(
        f"            let mut eacc_{i} = Simd::<f32, 32>::splat(0.0);\n"
        for i in range(rows_tile))
    text = sub1(text,
        f"    {scratch_decl}\n"
        f"    let mut r = 0;\n"
        f"    while r < rows {{\n"
        f"        let mut b = 0;\n"
        f"        while b < blocks {{",
        f"    {scratch_decl}\n"
        f"    let mut r = 0;\n"
        f"    while r < rows {{\n"
        f"        let mut c = 0;\n"
        f"        while c < t_count / 32 {{\n"
        f"{eacc}"
        f"            let mut b = 0;\n"
        f"            while b < blocks {{",
        f"{tag} loop-swap")
    # 2. drop inner c-loop header (c now outer); dot body stays
    text = sub1(text,
        "            let mut c = 0;\n"
        "            while c < t_count / 32 {\n",
        "", f"{tag} inner-c")
    # 3. epilogue: out RMW -> eacc_i accumulate, exact association
    text, n = re.subn(epi_re, epi_new, text)
    assert n == rows_tile, f"{tag} epilogue count {n} != {rows_tile}"
    # 4. tail: close b, store eacc once, advance c, advance r
    stores = "".join(
        f"            eacc_{i}.copy_to_slice(&mut out[(r + {i}) * t_count"
        f" + c * 32..(r + {i}) * t_count + c * 32 + 32]);\n"
        for i in range(rows_tile))
    text = sub1(text,
        "                c += 1;\n"
        "            }\n"
        "            b += 1;\n"
        "        }\n"
        f"        r += {rows_tile};",
        "                b += 1;\n"
        "            }\n"
        f"{stores}"
        "            c += 1;\n"
        "        }\n"
        f"        r += {rows_tile};",
        f"{tag} tail")
    return text


# Q4 epilogue pattern (per row i, s_acc_i_0 / m_acc_i_0)
q4_epi_re = (
    r"                let dv = Simd::<f32, 32>::from_slice\(\n"
    r"                    &at\.d\[b \* t_count \+ c \* 32\.\.b \* t_count \+ c \* 32 \+ 32\]\);\n"
    r"                let ov = Simd::<f32, 32>::from_slice\(\n"
    r"                    &out\[\(r \+ (\d)\) \* t_count \+ c \* 32\.\.\(r \+ \1\) \* t_count \+ c \* 32 \+ 32\]\);\n"
    r"                \(ov \+ dv \* \(Simd::splat\(ds\[\1\]\) \* s_acc_\1_0\.cast::<f32>\(\)\n"
    r"                    - Simd::splat\(dmins\[\1\]\) \* m_acc_\1_0\.cast::<f32>\(\)\)\)\n"
    r"                    \.copy_to_slice\(&mut out\[\(r \+ \1\) \* t_count \+ c \* 32\.\.\(r \+ \1\) \* t_count \+ c \* 32 \+ 32\]\);")
q4_epi_new = (
    r"                let dv = Simd::<f32, 32>::from_slice(" "\n"
    r"                    &at.d[b * t_count + c * 32..b * t_count + c * 32 + 32]);" "\n"
    r"                eacc_\1 = eacc_\1 + dv * (Simd::splat(ds[\1]) * s_acc_\1_0.cast::<f32>()" "\n"
    r"                    - Simd::splat(dmins[\1]) * m_acc_\1_0.cast::<f32>());")

# Q6 epilogue pattern (per row i, t_acc_i)
q6_epi_re = (
    r"                let dv = Simd::<f32, 32>::from_slice\(\n"
    r"                    &at\.d\[b \* t_count \+ c \* 32\.\.b \* t_count \+ c \* 32 \+ 32\]\);\n"
    r"                let ov = Simd::<f32, 32>::from_slice\(\n"
    r"                    &out\[\(r \+ (\d)\) \* t_count \+ c \* 32\.\.\(r \+ \1\) \* t_count \+ c \* 32 \+ 32\]\);\n"
    r"                \(ov \+ dv \* Simd::splat\(ds\[\1\]\) \* t_acc_\1\.cast::<f32>\(\)\)\n"
    r"                    \.copy_to_slice\(&mut out\[\(r \+ \1\) \* t_count \+ c \* 32\.\.\(r \+ \1\) \* t_count \+ c \* 32 \+ 32\]\);")
q6_epi_new = (
    r"                let dv = Simd::<f32, 32>::from_slice(" "\n"
    r"                    &at.d[b * t_count + c * 32..b * t_count + c * 32 + 32]);" "\n"
    r"                eacc_\1 = eacc_\1 + dv * Simd::splat(ds[\1]) * t_acc_\1.cast::<f32>();")

# Apply per-fn on the fn slice only, so anchors cannot hit
# tlane/rep variants with similar text.
def fn_slice(text, start_marker, end_marker):
    a = text.index(start_marker)
    b = text.index(end_marker, a)
    return a, b, text[a:b]

out = src
a, b, q4 = fn_slice(out, "fn matmat_n4_q4(", "// ---- n8 Q6:")
q4 = restructure(q4, "matmat_n4_q4", 4, "let mut wu = [[0i16; 256]; 4];",
                 q4_epi_re, q4_epi_new, "q4")
out = out[:a] + q4 + out[b:]

a, b, q6 = fn_slice(out, "fn matmat_n8_q6(",
                    "// ---------- forward pieces")
q6 = restructure(q6, "matmat_n8_q6", 8, "let mut wc = [[0i16; 256]; 8];",
                 q6_epi_re, q6_epi_new, "q6")
out = out[:a] + q6 + out[b:]

assert out != src
assert out.count("eacc_") == 4 * 4 + 8 * 4, out.count("eacc_")
dst = os.path.join(HERE, "engine_ereg.rt")
open(dst, "w").write(out)
print(f"wrote {dst}: {len(out)} bytes (ship {len(src)})")
