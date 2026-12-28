#!/usr/bin/env python3
"""s505: shipped kvauto + ONLY d!=128 f32 kv_write fallback
SIMD (Simd<f32,16> chunk + scalar tail). Unbundled from
s423 (whose f16 conversion missed its gate and parked this
copy as collateral). d==128 both modes and d!=128 f16 stay
byte-identical to shipped; anchor + base sha asserted."""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")
BASE_SHA = ("544fb7dfb174c3fe8b807cda1460bd64d64b338062841"
            "067551d1434ad6813e4")

OLD = """        let mut j = 0;
        while j < nkv {
            let base = ((li * nkv + j) * cap + pos) * d;
            let mut i = 0;
            while i < d {
                if kv_f16 {
                    kcache16[base + i] =
                        f32_to_f16(k[j * d + i]);
                    vcache16[base + i] =
                        f32_to_f16(v[j * d + i]);
                } else {
                    kcache[base + i] = k[j * d + i];
                    vcache[base + i] = v[j * d + i];
                }
                i += 1;
            }
            j += 1;
        }
        return;"""

NEW = """        let mut j = 0;
        while j < nkv {
            let base = ((li * nkv + j) * cap + pos) * d;
            let mut i = 0;
            if kv_f16 {
                while i < d {
                    kcache16[base + i] =
                        f32_to_f16(k[j * d + i]);
                    vcache16[base + i] =
                        f32_to_f16(v[j * d + i]);
                    i += 1;
                }
            } else {
                // s505: Simd chunk copy + scalar tail;
                // same values/addresses as scalar copy.
                while i + 16 <= d {
                    Simd::<f32, 16>::from_slice(
                        &k[j * d + i..j * d + i + 16])
                        .copy_to_slice(
                            &mut kcache[base + i..base + i + 16]);
                    Simd::<f32, 16>::from_slice(
                        &v[j * d + i..j * d + i + 16])
                        .copy_to_slice(
                            &mut vcache[base + i..base + i + 16]);
                    i += 16;
                }
                while i < d {
                    kcache[base + i] = k[j * d + i];
                    vcache[base + i] = v[j * d + i];
                    i += 1;
                }
            }
            j += 1;
        }
        return;"""

def main():
    src = open(SRC).read()
    base = hashlib.sha256(src.encode()).hexdigest()
    assert base == BASE_SHA, (base, BASE_SHA)
    assert src.count(OLD) == 1, src.count(OLD)
    out = src.replace(OLD, NEW)
    open(OUT, "w").write(out)
    print(f"base kvauto sha256 {base[:12]} -> engine.rt "
          f"{hashlib.sha256(out.encode()).hexdigest()[:12]} "
          f"{len(out.splitlines())} lines "
          f"(+{len(out.splitlines())-len(src.splitlines())})")

if __name__ == "__main__":
    main()
