#!/usr/bin/env python3
"""s574: shipped kvauto + rope freq hoist (s475 verdict).

freq = theta.powf(-2i/d) depends only on i; shipped build
recomputes it cap times per i. Precompute rope_freq[half]
once with the identical expression, then ang = pos *
rope_freq[ri]. Same powf inputs, same mul, same cos/sin
calls => bit-identical table. Banner unchanged.
"""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")

OLD = """    let half = d / 2;
    let mut rope_cos = vec![0.0f32; cap * half];
    let mut rope_sin = vec![0.0f32; cap * half];
    let mut rp = 0;
    while rp < cap {
        let mut ri = 0;
        while ri < half {
            let freq = cfg.theta.powf(-(2.0 * (ri as f32)) / (d as f32));
            let ang = (rp as f32) * freq;
            rope_cos[rp * half + ri] = ang.cos();
            rope_sin[rp * half + ri] = ang.sin();
            ri += 1;
        }
        rp += 1;
    }
"""
NEW = """    let half = d / 2;
    // s574: freq depends only on ri; hoist powf out of the
    // pos loop (identical inputs => bit-identical table).
    let mut rope_freq = vec![0.0f32; half];
    let mut fi = 0;
    while fi < half {
        rope_freq[fi] =
            cfg.theta.powf(-(2.0 * (fi as f32)) / (d as f32));
        fi += 1;
    }
    let mut rope_cos = vec![0.0f32; cap * half];
    let mut rope_sin = vec![0.0f32; cap * half];
    let mut rp = 0;
    while rp < cap {
        let mut ri = 0;
        while ri < half {
            let ang = (rp as f32) * rope_freq[ri];
            rope_cos[rp * half + ri] = ang.cos();
            rope_sin[rp * half + ri] = ang.sin();
            ri += 1;
        }
        rp += 1;
    }
"""

def main():
    src = open(SRC).read()
    base = hashlib.sha256(src.encode()).hexdigest()
    assert src.count(OLD) == 1, ("rope-build anchor", src.count(OLD))
    out = src.replace(OLD, NEW)
    assert out.count("rope_freq") == 4, out.count("rope_freq")
    assert "let freq = cfg.theta.powf" not in out
    with open(OUT, "w") as f:
        f.write(out)
    print(f"s574 transform ok base_sha256={base[:12]} "
          f"out_sha256={hashlib.sha256(out.encode()).hexdigest()[:12]} "
          f"lines={out.count(chr(10))}")

if __name__ == "__main__":
    main()
