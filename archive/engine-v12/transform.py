#!/usr/bin/env python3
"""engine-v12 = engine-v11 + SIMD blocked transpose / fused
transpose-add residual (profile2: prefill resid 5.14% +
transpose 2.01% orig-drop chunk64), nothing else.

Why not fuse into the matmat kernels' epilogue proper: those
epilogues run per (row, K-block) as out += contrib_b, so adding
straight into xc there would reassociate the f32 sum
((xc+c0)+c1+... vs xc+(0+c0+c1+...)) and break bit-identical
ids; holding row-tile accumulators across the block loop in all
5 kernels (n4/tlane-q6/rep-q4/rep-q6/tlane-q4-fallback) risks
register pressure in the 80%-of-prefill kernels to save a 7%
pass. The bit-identical fusion point is the epilogue pass over
out_c: one fused transpose-add kernel replaces both the scalar
transpose_rt (q/k/v/gate/up) and the two scalar residual
scatter-adds (wo/down).

v11 scalar resid: xc[t*h+i] += out_c[i*t_count+t], i outer /
t inner -- xc stride h*4=4096 B puts every t in the same L1 set
(64 lines, 8-way: thrash), scalar f32. v11 transpose_rt: dst
sequential, out stride t_count*4 scalar gather.

v12: 8x8 in-register transpose tiles, Simd<f32,8> (ymm; f32
interleave shuffles exist at lane count 8 in core, not 16).
Load 8 rows x 8 t contiguous from out, transpose via
interleave (1-lane) + shuffle (2-lane) + shuffle (4-lane)
stages, store 8 contiguous dst segments; resid form loads the
xc segment, adds lane-wise (same operands, same single f32 add
per element as v11), stores. Pure permutation + identical add
=> bit-identical by construction. Loop order t-tile outer /
row-tile inner: out read row-sequential, 8 dst write streams.
Tails (n%8 t lanes, rows%8 rows; no Qwen3-0.6B shape hits the
rows tail, prompt tail chunks can hit the t tail) scalar.

Deliberately untouched: all matmat/matvec kernels and their
epilogues, attention, norms, RoPE, SiLU, quantize, sampler,
load/repack layouts, decode entirely (resid/transpose are
prefill-only; decode is the noise control in bench).

Also labelling only: header banner, usage, `v11 attn=` -> v12.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V11 = os.path.join(HERE, "..", "engine-v11", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")


def sub1(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new, 1)


def subn(src, old, new, n, what):
    assert src.count(old) == n, (what, src.count(old), n)
    return src.replace(old, new)


TILE = """/// One 8x8 tile: out[(r0+i)*t_count + t0 .. +8] for i in 0..8
/// transposed to dst[(t0+k)*rows + r0 .. +8] for k in 0..8;
/// add=true first adds the existing dst segment lane-wise
/// (residual). Requires r0+8<=rows, t0+8<=t_count.
fn transpose8_tile(out: &[f32], dst: &mut [f32], rows: usize,
                   t_count: usize, r0: usize, t0: usize, add: bool) {
    let r0v = Simd::<f32, 8>::from_slice(
        &out[r0 * t_count + t0..r0 * t_count + t0 + 8]);
    let r1v = Simd::<f32, 8>::from_slice(
        &out[(r0 + 1) * t_count + t0..(r0 + 1) * t_count + t0 + 8]);
    let r2v = Simd::<f32, 8>::from_slice(
        &out[(r0 + 2) * t_count + t0..(r0 + 2) * t_count + t0 + 8]);
    let r3v = Simd::<f32, 8>::from_slice(
        &out[(r0 + 3) * t_count + t0..(r0 + 3) * t_count + t0 + 8]);
    let r4v = Simd::<f32, 8>::from_slice(
        &out[(r0 + 4) * t_count + t0..(r0 + 4) * t_count + t0 + 8]);
    let r5v = Simd::<f32, 8>::from_slice(
        &out[(r0 + 5) * t_count + t0..(r0 + 5) * t_count + t0 + 8]);
    let r6v = Simd::<f32, 8>::from_slice(
        &out[(r0 + 6) * t_count + t0..(r0 + 6) * t_count + t0 + 8]);
    let r7v = Simd::<f32, 8>::from_slice(
        &out[(r0 + 7) * t_count + t0..(r0 + 7) * t_count + t0 + 8]);
    // stage 1: 1-lane interleave of row pairs
    let (a0, a1) = r0v.interleave(r1v);
    let (a2, a3) = r2v.interleave(r3v);
    let (a4, a5) = r4v.interleave(r5v);
    let (a6, a7) = r6v.interleave(r7v);
    // stage 2: 2-lane shuffle of row quads (b0/b1 = t0+0..3 rows
    // r0..r0+3, b2/b3 = t0+4..7 rows r0..r0+3, b4..b7 rows +4..+7)
    let b0 = a0.shuffle(a2, [0, 1, 8, 9, 2, 3, 10, 11]);
    let b1 = a0.shuffle(a2, [4, 5, 12, 13, 6, 7, 14, 15]);
    let b2 = a1.shuffle(a3, [0, 1, 8, 9, 2, 3, 10, 11]);
    let b3 = a1.shuffle(a3, [4, 5, 12, 13, 6, 7, 14, 15]);
    let b4 = a4.shuffle(a6, [0, 1, 8, 9, 2, 3, 10, 11]);
    let b5 = a4.shuffle(a6, [4, 5, 12, 13, 6, 7, 14, 15]);
    let b6 = a5.shuffle(a7, [0, 1, 8, 9, 2, 3, 10, 11]);
    let b7 = a5.shuffle(a7, [4, 5, 12, 13, 6, 7, 14, 15]);
    // stage 3: 4-lane shuffle; ck = column t0+k, rows r0..r0+7
    let c0 = b0.shuffle(b4, [0, 1, 2, 3, 8, 9, 10, 11]);
    let c1 = b0.shuffle(b4, [4, 5, 6, 7, 12, 13, 14, 15]);
    let c2 = b1.shuffle(b5, [0, 1, 2, 3, 8, 9, 10, 11]);
    let c3 = b1.shuffle(b5, [4, 5, 6, 7, 12, 13, 14, 15]);
    let c4 = b2.shuffle(b6, [0, 1, 2, 3, 8, 9, 10, 11]);
    let c5 = b2.shuffle(b6, [4, 5, 6, 7, 12, 13, 14, 15]);
    let c6 = b3.shuffle(b7, [0, 1, 2, 3, 8, 9, 10, 11]);
    let c7 = b3.shuffle(b7, [4, 5, 6, 7, 12, 13, 14, 15]);
    if add {
        (Simd::<f32, 8>::from_slice(&dst[t0 * rows + r0..t0 * rows + r0 + 8]) + c0)
            .copy_to_slice(&mut dst[t0 * rows + r0..t0 * rows + r0 + 8]);
        (Simd::<f32, 8>::from_slice(&dst[(t0 + 1) * rows + r0..(t0 + 1) * rows + r0 + 8]) + c1)
            .copy_to_slice(&mut dst[(t0 + 1) * rows + r0..(t0 + 1) * rows + r0 + 8]);
        (Simd::<f32, 8>::from_slice(&dst[(t0 + 2) * rows + r0..(t0 + 2) * rows + r0 + 8]) + c2)
            .copy_to_slice(&mut dst[(t0 + 2) * rows + r0..(t0 + 2) * rows + r0 + 8]);
        (Simd::<f32, 8>::from_slice(&dst[(t0 + 3) * rows + r0..(t0 + 3) * rows + r0 + 8]) + c3)
            .copy_to_slice(&mut dst[(t0 + 3) * rows + r0..(t0 + 3) * rows + r0 + 8]);
        (Simd::<f32, 8>::from_slice(&dst[(t0 + 4) * rows + r0..(t0 + 4) * rows + r0 + 8]) + c4)
            .copy_to_slice(&mut dst[(t0 + 4) * rows + r0..(t0 + 4) * rows + r0 + 8]);
        (Simd::<f32, 8>::from_slice(&dst[(t0 + 5) * rows + r0..(t0 + 5) * rows + r0 + 8]) + c5)
            .copy_to_slice(&mut dst[(t0 + 5) * rows + r0..(t0 + 5) * rows + r0 + 8]);
        (Simd::<f32, 8>::from_slice(&dst[(t0 + 6) * rows + r0..(t0 + 6) * rows + r0 + 8]) + c6)
            .copy_to_slice(&mut dst[(t0 + 6) * rows + r0..(t0 + 6) * rows + r0 + 8]);
        (Simd::<f32, 8>::from_slice(&dst[(t0 + 7) * rows + r0..(t0 + 7) * rows + r0 + 8]) + c7)
            .copy_to_slice(&mut dst[(t0 + 7) * rows + r0..(t0 + 7) * rows + r0 + 8]);
    } else {
        c0.copy_to_slice(&mut dst[t0 * rows + r0..t0 * rows + r0 + 8]);
        c1.copy_to_slice(&mut dst[(t0 + 1) * rows + r0..(t0 + 1) * rows + r0 + 8]);
        c2.copy_to_slice(&mut dst[(t0 + 2) * rows + r0..(t0 + 2) * rows + r0 + 8]);
        c3.copy_to_slice(&mut dst[(t0 + 3) * rows + r0..(t0 + 3) * rows + r0 + 8]);
        c4.copy_to_slice(&mut dst[(t0 + 4) * rows + r0..(t0 + 4) * rows + r0 + 8]);
        c5.copy_to_slice(&mut dst[(t0 + 5) * rows + r0..(t0 + 5) * rows + r0 + 8]);
        c6.copy_to_slice(&mut dst[(t0 + 6) * rows + r0..(t0 + 6) * rows + r0 + 8]);
        c7.copy_to_slice(&mut dst[(t0 + 7) * rows + r0..(t0 + 7) * rows + r0 + 8]);
    }
}

/// out[row*T+t] (matmat) -> dst[t*rows+row] for t<n, optionally
/// adding into dst (residual). 8x8 SIMD tiles + scalar tails.
fn transpose_add_rt(out: &[f32], dst: &mut [f32], rows: usize,
                    t_count: usize, n: usize, add: bool) {
    let n8 = n - n % 8;
    let rows8 = rows - rows % 8;
    let mut t0 = 0;
    while t0 < n8 {
        let mut r0 = 0;
        while r0 < rows8 {
            transpose8_tile(out, dst, rows, t_count, r0, t0, add);
            r0 += 8;
        }
        t0 += 8;
    }
    // scalar tails: t in [n8, n) all rows; rows in [rows8, rows)
    // for t < n8 (disjoint, together cover the rest exactly once)
    let mut t = n8;
    while t < n {
        let mut r = 0;
        while r < rows {
            if add {
                dst[t * rows + r] += out[r * t_count + t];
            } else {
                dst[t * rows + r] = out[r * t_count + t];
            }
            r += 1;
        }
        t += 1;
    }
    t = 0;
    while t < n8 {
        let mut r = rows8;
        while r < rows {
            if add {
                dst[t * rows + r] += out[r * t_count + t];
            } else {
                dst[t * rows + r] = out[r * t_count + t];
            }
            r += 1;
        }
        t += 1;
    }
}

/// out[row*T+t] (matmat) -> dst[t*rows+row] for t<n (per-token layout
/// norms/RoPE/attention/SiLU consume).
fn transpose_rt(out: &[f32], dst: &mut [f32], rows: usize,
                t_count: usize, n: usize) {
    transpose_add_rt(out, dst, rows, t_count, n, false);
}

/// Fused transpose-add residual: xc[t*h+i] += out[i*T+t], t<n.
fn resid_add_rt(out: &[f32], xc: &mut [f32], h: usize,
                t_count: usize, n: usize) {
    transpose_add_rt(out, xc, h, t_count, n, true);
}
"""

OLD_TRANSPOSE = """/// out[row*T+t] (matmat) -> dst[t*rows+row] for t<n (per-token layout
/// norms/RoPE/attention/SiLU consume).
fn transpose_rt(out: &[f32], dst: &mut [f32], rows: usize,
                t_count: usize, n: usize) {
    let mut t = 0;
    while t < n {
        let mut r = 0;
        while r < rows {
            dst[t * rows + r] = out[r * t_count + t];
            r += 1;
        }
        t += 1;
    }
}
"""

OLD_RESID_WO = """                matmat_any(arena_opt, &store, &fb, lw.wo, &at, t_count, &mut out_c);
                let mut i = 0;
                while i < h {
                    t = 0;
                    while t < n {
                        xc[t * h + i] += out_c[i * t_count + t];
                        t += 1;
                    }
                    i += 1;
                }
"""

OLD_RESID_DOWN = """                matmat_any(arena_opt, &store, &fb, lw.wdown, &at, t_count, &mut out_c);
                i = 0;
                while i < h {
                    t = 0;
                    while t < n {
                        xc[t * h + i] += out_c[i * t_count + t];
                        t += 1;
                    }
                    i += 1;
                }
"""


def main():
    src = open(V11).read()
    v11_lines = len(src.splitlines())

    # ---- SIMD transpose + fused transpose-add resid ----
    src = sub1(src, OLD_TRANSPOSE, TILE, "transpose_rt splice")
    src = sub1(src, OLD_RESID_WO,
               "                matmat_any(arena_opt, &store, &fb, lw.wo, &at, t_count, &mut out_c);\n"
               "                let mut i = 0; // reused by SiLU/down/last-chunk below\n"
               "                resid_add_rt(&out_c, &mut xc, h, t_count, n);\n",
               "wo resid splice")
    src = sub1(src, OLD_RESID_DOWN,
               "                matmat_any(arena_opt, &store, &fb, lw.wdown, &at, t_count, &mut out_c);\n"
               "                resid_add_rt(&out_c, &mut xc, h, t_count, n);\n",
               "down resid splice")
    # scope guards: no scalar scatter left, call sites as expected
    assert "xc[t * h + i] += out_c" not in src
    assert src.count("resid_add_rt(&out_c, &mut xc, h, t_count, n);") == 2
    assert src.count("transpose_rt(&out_c,") == 5  # q/k/v/gate/up

    # ---- labelling ----
    subs = [
        ("// Engine-v11: engine-v10 + i16 prefill scratch",
         "// Engine-v12: engine-v11 + SIMD 8x8 blocked transpose /\n"
         "// fused transpose-add residual (profile2 resid 5.14% +\n"
         "// transpose 2.01% prefill; per-block matmat-epilogue fusion\n"
         "// would reassociate the f32 residual sum, so the fusion\n"
         "// point is the epilogue pass over out_c). Bit-identical ids.\n"
         "// Base:\n"
         "// Engine-v11: engine-v10 + i16 prefill scratch"),
        ("// Usage: engine_v11 <file.gguf>", "// Usage: engine_v12 <file.gguf>"),
        ('eprintln!("usage: engine_v11 <file.gguf>',
         'eprintln!("usage: engine_v12 <file.gguf>'),
        ('println!("v11 attn={} debug={} chunk={} rope_table_bytes={}"',
         'println!("v12 attn={} debug={} chunk={} rope_table_bytes={}"'),
    ]
    for a, b in subs:
        src = sub1(src, a, b, a)

    open(OUT, "w").write(src)
    print(f"engine.rt written: {len(src.splitlines())} lines "
          f"(v11 {v11_lines})")


if __name__ == "__main__":
    sys.exit(main())
