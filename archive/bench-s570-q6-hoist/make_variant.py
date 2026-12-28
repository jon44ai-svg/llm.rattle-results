#!/usr/bin/env python3
"""s570: shipped engine.rt with ONLY q6_t_r32 replaced by decode2 s414 form."""
import os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ship = open(os.path.join(ROOT, "engine-v19-kvauto/engine.rt")).read()
dec2 = open(os.path.join(ROOT, "engine-v19-kvauto-decode2/engine.rt")).read()

def extract(src):
    # comment block + fn q6_t_r32 ... up to fn matvec_r32_q6
    m = re.search(r"(///[^\n]*\n)+fn q6_t_r32.*?\n\}\n(?=\nfn matvec_r32_q6)", src, re.S)
    assert m, "q6_t_r32 not found"
    return m.group(0)

old, new = extract(ship), extract(dec2)
assert old != new and "let c = &rep.c[c_base..c_base + 256 * 32];" in new
assert "k += 4;" in new
variant = ship.replace(old, new, 1)
assert variant != ship
# confinement: removing the swapped block from each yields identical text
assert variant.replace(new, "", 1) == ship.replace(old, "", 1), "diff not confined to q6_t_r32"
# Q4 kernel untouched (implied, but assert explicitly)
for marker in ["fn q4_", "slice-hoist+u8"]:
    assert variant.count(marker) == ship.count(marker), marker
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine_q6hoist.rt")
open(out, "w").write(variant)
print(f"OK variant {out} bytes={len(variant)} ship={len(ship)} old_fn={len(old)} new_fn={len(new)}")
