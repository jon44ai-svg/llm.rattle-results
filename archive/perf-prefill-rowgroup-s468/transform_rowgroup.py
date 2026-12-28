#!/usr/bin/env python3
"""s468: row-group scheduling transform.

Rewrites only the loop nest head/tail of matmat_n4_q4 and
matmat_n8_q6 in shipped engine-v19-kvauto/engine.rt:

  shipped:  for tile r: for b: BODY(r,b)
  variant:  for group g (G rows): for b: for tile r in group: BODY(r,b)

BODY text is untouched; per-out-element b order is preserved, so
results must be bit-identical. Usage: transform_rowgroup.py G OUT.rt
G is rows per group (multiple of 8 covers both tiles; huge G =
block-major). Anchor counts asserted == 1 each.
"""
import os, sys

G = int(sys.argv[1])
OUT = sys.argv[2]
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(REPO, "engine-v19-kvauto/engine.rt")).read()


def head(scratch, tile):
    old = (f"    let mut {scratch};\n"
           "    let mut r = 0;\n"
           "    while r < rows {\n"
           "        let mut b = 0;\n"
           "        while b < blocks {\n")
    new = (f"    let mut {scratch};\n"
           "    let mut g = 0;\n"
           "    while g < rows {\n"
           f"        let mut gend = g + {G};\n"
           "        if gend > rows { gend = rows; }\n"
           "        let mut b = 0;\n"
           "        while b < blocks {\n"
           "            let mut r = g;\n"
           "            while r < gend {\n")
    return old, new


def tail(tile):
    old = ("            b += 1;\n"
           "        }\n"
           f"        r += {tile};\n"
           "    }\n"
           "}\n")
    new = (f"                r += {tile};\n"
           "            }\n"
           "            b += 1;\n"
           "        }\n"
           "        g = gend;\n"
           "    }\n"
           "}\n")
    return old, new


for old, new in [head("wu = [[0i16; 256]; 4]", 4),
                 head("wc = [[0i16; 256]; 8]", 8),
                 tail(4), tail(8)]:
    assert src.count(old) == 1, (src.count(old), old[:60])
    src = src.replace(old, new)

open(OUT, "w").write(src)
print(f"g{G} -> {OUT} ({len(src)} B)")
