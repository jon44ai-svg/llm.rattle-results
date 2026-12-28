#!/usr/bin/env python3
"""engine-v18-fusedswiglu = engine-v17 + fused SwiGLU+quantize
(s147). Anchor-asserted, bit-identical by construction.

Decode: swiglu_quant_fused computes act=silu(gate)*up per
256-block while tracking the quantizer's signed max/amax (same
`>` first-wins tie rule as quantize_block), then writes qs/bsums
(bsums accumulated in the qs pass) into acts; wdown consumes via
matvec_q_rep. Removes quantize_block's amax re-scan of act and
its bsums re-read of qs. act is still materialized (fallback
consumer + matvec_q_rep x assert). ffn%256!=0 keeps v17 path.

Prefill: swiglu_quant_repack_fused does the same per token/block
and writes ActsT (d/bsums/qs strided) directly, removing the
amax re-scan and the tmp Q8K roundtrip in quantize_repack.
Tail lanes t>=n zeroed exactly as quantize_repack.

Same f32 silu expression, same iscale/nearest_int/clamp/d as
quantize_block (perf-q8quant semantics) => identical acts =>
identical gen_sha. No FMA. QuantStats calls/blocks unchanged;
stats.ns now also covers the silu pass (quant line not
comparable to v17).
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V17 = os.path.join(HERE, "..", "engine-v17", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")

FUSED = r'''
/// Fused SwiGLU + Q8_K quantize (decode, s147): per 256-block,
/// act = silu(gate)*up (same f32 expression as the v17 loop)
/// while tracking quantize_block's signed max/amax (first wins
/// ties), then qs/bsums/d exactly as quantize_block (bsums
/// accumulated in the qs pass). Bit-identical acts to
/// silu-loop + quantize_input; saves the amax re-scan of act
/// and the bsums re-read of qs. Requires ffn % 256 == 0.
fn swiglu_quant_fused(gate: &[f32], up: &[f32], ffn: usize,
                      act: &mut [f32], acts: &mut [Q8K],
                      stats: &mut QuantStats) {
    assert!(ffn % 256 == 0 && acts.len() >= ffn / 256);
    let t = Instant::now();
    let blocks = ffn / 256;
    let mut b = 0;
    while b < blocks {
        let base = b * 256;
        let mut max: f32 = 0.0;
        let mut amax: f32 = 0.0;
        let mut j = 0;
        while j < 256 {
            let g = gate[base + j];
            let a = (g / (1.0 + (-g).exp())) * up[base + j];
            act[base + j] = a;
            let ax = if a < 0.0 { -a } else { a };
            if ax > amax {
                amax = ax;
                max = a;
            }
            j += 1;
        }
        if amax == 0.0 {
            acts[b].d = 0.0;
            acts[b].qs = [0i8; 256];
            acts[b].bsums = [0i16; 16];
        } else {
            let iscale = -127.0f32 / max;
            let mut sum: i32 = 0;
            j = 0;
            while j < 256 {
                let v = nearest_int(iscale * act[base + j]);
                let q = if v > 127 { 127 } else { v as i8 };
                acts[b].qs[j] = q;
                sum += q as i32;
                if j % 16 == 15 {
                    acts[b].bsums[j / 16] = sum as i16;
                    sum = 0;
                }
                j += 1;
            }
            acts[b].d = 1.0f32 / iscale;
        }
        b += 1;
    }
    stats.ns += t.elapsed().as_nanos();
    stats.calls += 1;
    stats.blocks += blocks;
}

/// Fused SwiGLU + Q8_K quantize+repack (prefill, s147):
/// act_c[t] = silu(gate_c[t]) * act_c[t] in place per 256-block
/// with quantize_block's max/amax tracked in the silu pass,
/// then d/bsums/qs written straight into ActsT layout.
/// Bit-identical to silu loop + quantize_repack; saves the
/// amax re-scan and the tmp Q8K roundtrip. Tail lanes t>=n
/// zeroed as quantize_repack. Requires ffn % 256 == 0.
fn swiglu_quant_repack_fused(gate_c: &[f32], act_c: &mut [f32],
                             n: usize, t_count: usize,
                             ffn: usize, at: &mut ActsT,
                             stats: &mut QuantStats) {
    assert!(ffn % 256 == 0);
    let blocks = ffn / 256;
    let t0 = Instant::now();
    let mut t = 0;
    while t < t_count {
        let mut b = 0;
        while b < blocks {
            if t < n {
                let base = t * ffn + b * 256;
                let mut max: f32 = 0.0;
                let mut amax: f32 = 0.0;
                let mut j = 0;
                while j < 256 {
                    let g = gate_c[base + j];
                    let a = (g / (1.0 + (-g).exp()))
                        * act_c[base + j];
                    act_c[base + j] = a;
                    let ax = if a < 0.0 { -a } else { a };
                    if ax > amax {
                        amax = ax;
                        max = a;
                    }
                    j += 1;
                }
                if amax == 0.0 {
                    at.d[b * t_count + t] = 0.0;
                    j = 0;
                    while j < 16 {
                        at.bsums[(b * 16 + j) * t_count + t] = 0;
                        j += 1;
                    }
                    j = 0;
                    while j < 256 {
                        at.qs[(b * 256 + j) * t_count + t] = 0;
                        j += 1;
                    }
                } else {
                    let iscale = -127.0f32 / max;
                    at.d[b * t_count + t] = 1.0f32 / iscale;
                    let mut sum: i32 = 0;
                    j = 0;
                    while j < 256 {
                        let v = nearest_int(
                            iscale * act_c[base + j]);
                        let q = if v > 127 { 127 }
                            else { v as i8 };
                        at.qs[(b * 256 + j) * t_count + t] = q;
                        sum += q as i32;
                        if j % 16 == 15 {
                            at.bsums[(b * 16 + j / 16)
                                * t_count + t] = sum as i16;
                            sum = 0;
                        }
                        j += 1;
                    }
                }
            } else {
                at.d[b * t_count + t] = 0.0;
                let mut j = 0;
                while j < 16 {
                    at.bsums[(b * 16 + j) * t_count + t] = 0;
                    j += 1;
                }
                j = 0;
                while j < 256 {
                    at.qs[(b * 256 + j) * t_count + t] = 0;
                    j += 1;
                }
            }
            b += 1;
        }
        t += 1;
    }
    stats.ns += t0.elapsed().as_nanos();
    stats.calls += n;
    stats.blocks += n * blocks;
}

'''


def sub1(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new, 1)


def main():
    src = open(V17).read()
    v17_lines = len(src.splitlines())
    v17_sha = hashlib.sha256(src.encode()).hexdigest()
    assert "mul_add" not in src and "swiglu_quant" not in src

    anchor = "/// One 8x8 tile:"
    src = sub1(src, anchor, FUSED.lstrip("\n") + anchor,
               "insert fused fns after quantize_repack")

    # Prefill caller: silu loop + quantize_repack -> fused.
    src = sub1(src, """                t = 0;
                while t < n {
                    i = 0;
                    while i < ffn {
                        let g = gate_c[t * ffn + i];
                        act_c[t * ffn + i] =
                            (g / (1.0 + (-g).exp())) * act_c[t * ffn + i];
                        i += 1;
                    }
                    t += 1;
                }
                quantize_repack(&act_c, n, t_count, ffn, &mut at, &mut qstats);
""", """                swiglu_quant_repack_fused(&gate_c, &mut act_c, n,
                                          t_count, ffn, &mut at,
                                          &mut qstats);
""", "prefill fused caller")

    # Decode caller: silu loop + matvec_rep -> fused + q_rep,
    # v17 path kept when ffn % 256 != 0.
    src = sub1(src, """            i = 0;
            while i < ffn {
                act[i] = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
                i += 1;
            }
            matvec_rep(&store, &fb, lw.wdown, &act, &mut proj, &mut acts, &mut qstats);
""", """            if ffn % 256 == 0 {
                swiglu_quant_fused(&gate, &up, ffn, &mut act,
                                   &mut acts, &mut qstats);
                matvec_q_rep(&store, &fb, lw.wdown, &act, &acts,
                             &mut proj);
            } else {
                i = 0;
                while i < ffn {
                    act[i] = (gate[i] / (1.0 + (-gate[i]).exp()))
                        * up[i];
                    i += 1;
                }
                matvec_rep(&store, &fb, lw.wdown, &act, &mut proj,
                           &mut acts, &mut qstats);
            }
""", "decode fused caller")

    src = sub1(src, 'println!("v17 attn={} debug={} chunk={} rope_table_bytes={}",',
               'println!("v18fusedswiglu attn={} debug={} chunk={} rope_table_bytes={}",',
               "banner")
    assert "mul_add" not in src
    assert src.count("fn swiglu_quant_fused(") == 1
    assert src.count("fn swiglu_quant_repack_fused(") == 1

    with open(OUT, "w") as f:
        f.write(src)
    print(f"engine.rt written: {len(src.splitlines())} lines "
          f"(v17 {v17_lines})")
    print(f"v17 sha256={v17_sha}")
    print(f"v18 sha256={hashlib.sha256(src.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
