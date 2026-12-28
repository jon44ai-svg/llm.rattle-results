#!/usr/bin/env python3
"""s565: shipped engine-v19-kvauto + q8 tiled-transpose
quantize_repack (s467 D form). Anchor-asserted: replaces the
whole quantize_repack body and the banner string, nothing else.
Same quantize_block, same ActsT values/layout => bit-identical
output expected (gen_sha 6f9867799d6f)."""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")

OLD = '''fn quantize_repack(x: &[f32], n: usize, t_count: usize, cols: usize,
                   at: &mut ActsT, stats: &mut QuantStats) {
    assert!(cols % 256 == 0);
    let blocks = cols / 256;
    let t0 = Instant::now();
    let mut tmp = q8k_zero();
    let mut t = 0;
    while t < t_count {
        let mut b = 0;
        while b < blocks {
            if t < n {
                quantize_block(&x[t * cols + b * 256..t * cols + (b + 1) * 256],
                               &mut tmp);
            } else {
                tmp = q8k_zero();
            }
            at.d[b * t_count + t] = tmp.d;
            let mut j = 0;
            while j < 16 {
                at.bsums[(b * 16 + j) * t_count + t] = tmp.bsums[j];
                j += 1;
            }
            let mut i = 0;
            while i < 256 {
                at.qs[(b * 256 + i) * t_count + t] = tmp.qs[i];
                i += 1;
            }
            b += 1;
        }
        t += 1;
    }
    stats.ns += t0.elapsed().as_nanos();
    stats.calls += n;
    stats.blocks += n * blocks;
}'''

NEW = '''fn quantize_repack(x: &[f32], n: usize, t_count: usize, cols: usize,
                   at: &mut ActsT, stats: &mut QuantStats) {
    // s565 tiled transpose (s467 D): per block-column, quantize a
    // 32-token tile into flat buffers, then transpose-write
    // contiguous 32-lane runs into ActsT. Same values/slots as
    // the shipped stride-t_count scalar scatter.
    assert!(cols % 256 == 0);
    let blocks = cols / 256;
    let t0 = Instant::now();
    let mut tmp = q8k_zero();
    let mut tile_qs = [0i8; 8192];
    let mut tile_bsums = [0i16; 512];
    let mut tile_d = [0.0f32; 32];
    let mut t_base = 0;
    while t_base < t_count {
        let tile = if t_count - t_base < 32 { t_count - t_base } else { 32 };
        let mut b = 0;
        while b < blocks {
            let mut k = 0;
            while k < tile {
                let t = t_base + k;
                if t < n {
                    quantize_block(
                        &x[t * cols + b * 256..t * cols + (b + 1) * 256],
                        &mut tmp);
                } else {
                    tmp = q8k_zero();
                }
                tile_d[k] = tmp.d;
                let mut j = 0;
                while j < 16 {
                    tile_bsums[k * 16 + j] = tmp.bsums[j];
                    j += 1;
                }
                let mut i = 0;
                while i < 256 {
                    tile_qs[k * 256 + i] = tmp.qs[i];
                    i += 1;
                }
                k += 1;
            }
            let mut k = 0;
            while k < tile {
                at.d[b * t_count + t_base + k] = tile_d[k];
                k += 1;
            }
            let mut j = 0;
            while j < 16 {
                let dst = (b * 16 + j) * t_count + t_base;
                let mut k = 0;
                while k < tile {
                    at.bsums[dst + k] = tile_bsums[k * 16 + j];
                    k += 1;
                }
                j += 1;
            }
            let mut i = 0;
            while i < 256 {
                let dst = (b * 256 + i) * t_count + t_base;
                let mut k = 0;
                while k < tile {
                    at.qs[dst + k] = tile_qs[k * 256 + i];
                    k += 1;
                }
                i += 1;
            }
            b += 1;
        }
        t_base += tile;
    }
    stats.ns += t0.elapsed().as_nanos();
    stats.calls += n;
    stats.blocks += n * blocks;
}'''

def main():
    src = open(SRC).read()
    print("src sha256", hashlib.sha256(src.encode()).hexdigest())
    assert src.count(OLD) == 1, ("quantize_repack", src.count(OLD))
    src = src.replace(OLD, NEW)
    assert src.count("v19-kvauto attn=") == 1
    src = src.replace("v19-kvauto attn=", "v19-kvauto-q8transpose-s565 attn=")
    open(OUT, "w").write(src)
    print("wrote", OUT, len(src))

if __name__ == "__main__":
    main()
