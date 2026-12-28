#!/usr/bin/env python3
"""engine-v18-fusedgateup (s144) = engine-v17 + fused gate+up decode
matvec single pass. Anchor-asserted; no numerics change.

Decode FFN in v17: rmsnorm_quant_fused quantizes hn once into acts,
then matvec_q_rep(wgate) and matvec_q_rep(wup) each stream their
repacked nib64 Q4 weights (3072x1024, 48 row-groups x 4 blocks)
over the same 4 Q8K activation blocks. profile2 (v11 shares):
mv_gate 12.23% + mv_up 12.49% of decode; quantize already shared,
so the only fusable redundancy is the acts re-read (4 blocks,
~1.2 KiB, L1-resident), loop/call overhead, and whatever ILP /
prefetch-stream interleaving two independent weight streams give.

Change: matvec_nib64_q4_pair interleaves gate/up per (row-group,
block): q4_sm_nib64 + identical f32 epilogue for gate, then up,
sharing acts[b] in registers/L1 and keeping two weight streams
in flight. Per-output arithmetic order is byte-for-byte the v17
expression, so outputs are bit-identical by construction.
matvec_q_rep_pair dispatches: both rep_kind==1 and same shape ->
pair kernel; else the exact two v17 calls (fallback shapes,
Q6 gate/up models). Prefill matmat gate/up untouched (matvec
task; ActsT already shared there too).

Gate: build.log zero 'simplify' notes; pp128 gen128 gen_sha
6f9867799d6f both modes; Paris QA.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
V17 = os.path.join(HERE, "..", "engine-v17", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")

PAIR = '''
/// s144 fused gate+up: one pass over acts, gate/up row-groups
/// interleaved per block. Same q4_sm_nib64 + epilogue expressions
/// per output as matvec_nib64_q4, so bit-identical results.
fn matvec_nib64_q4_pair(rep_g: &RepQ4Nib64, rep_u: &RepQ4Nib64,
                        acts: &[Q8K], gate: &mut [f32],
                        up: &mut [f32]) {
    assert!(rep_g.rows == rep_u.rows && rep_g.cols == rep_u.cols);
    let groups = rep_g.rows / 64;
    let mut rg = 0;
    while rg < groups {
        let mut g_e = Simd::<f32, 32>::splat(0.0);
        let mut g_o = Simd::<f32, 32>::splat(0.0);
        let mut u_e = Simd::<f32, 32>::splat(0.0);
        let mut u_o = Simd::<f32, 32>::splat(0.0);
        let mut b = 0;
        while b < rep_g.blocks {
            let (s_e, m_e, s_o, m_o) =
                q4_sm_nib64(rep_g, rg, b, &acts[b]);
            let doff = (rg * rep_g.blocks + b) * 64;
            let d_e = Simd::<f32, 32>::from_slice(&rep_g.d[doff..doff + 32]);
            let d_o = Simd::<f32, 32>::from_slice(
                &rep_g.d[doff + 32..doff + 64]);
            let dm_e = Simd::<f32, 32>::from_slice(
                &rep_g.dmin[doff..doff + 32]);
            let dm_o = Simd::<f32, 32>::from_slice(
                &rep_g.dmin[doff + 32..doff + 64]);
            g_e += Simd::splat(acts[b].d)
                * (d_e * s_e.cast::<f32>() - dm_e * m_e.cast::<f32>());
            g_o += Simd::splat(acts[b].d)
                * (d_o * s_o.cast::<f32>() - dm_o * m_o.cast::<f32>());
            let (s_e, m_e, s_o, m_o) =
                q4_sm_nib64(rep_u, rg, b, &acts[b]);
            let d_e = Simd::<f32, 32>::from_slice(&rep_u.d[doff..doff + 32]);
            let d_o = Simd::<f32, 32>::from_slice(
                &rep_u.d[doff + 32..doff + 64]);
            let dm_e = Simd::<f32, 32>::from_slice(
                &rep_u.dmin[doff..doff + 32]);
            let dm_o = Simd::<f32, 32>::from_slice(
                &rep_u.dmin[doff + 32..doff + 64]);
            u_e += Simd::splat(acts[b].d)
                * (d_e * s_e.cast::<f32>() - dm_e * m_e.cast::<f32>());
            u_o += Simd::splat(acts[b].d)
                * (d_o * s_o.cast::<f32>() - dm_o * m_o.cast::<f32>());
            b += 1;
        }
        let gl_e = g_e.to_array();
        let gl_o = g_o.to_array();
        let ul_e = u_e.to_array();
        let ul_o = u_o.to_array();
        let mut p = 0;
        while p < 32 {
            gate[rg * 64 + 2 * p] = gl_e[p];
            gate[rg * 64 + 2 * p + 1] = gl_o[p];
            up[rg * 64 + 2 * p] = ul_e[p];
            up[rg * 64 + 2 * p + 1] = ul_o[p];
            p += 1;
        }
        rg += 1;
    }
}

/// s144 dispatch: fused pair when both gate/up are repacked Q4 of
/// identical shape, else the exact two v17 matvec_q_rep calls.
fn matvec_q_rep_pair(store: &RepStore, fb: &[Vec<u8>],
                     wg: Weight, wu: Weight, x: &[f32],
                     acts: &[Q8K], gate: &mut [f32],
                     up: &mut [f32]) {
    if wg.rep_kind == 1 && wu.rep_kind == 1
        && wg.rows == wu.rows && wg.cols == wu.cols {
        assert!(acts.len() >= wg.cols / 256);
        assert!(gate.len() >= wg.rows && up.len() >= wu.rows);
        matvec_nib64_q4_pair(&store.q4[wg.rep_idx],
                             &store.q4[wu.rep_idx], acts, gate, up);
    } else {
        matvec_q_rep(store, fb, wg, x, acts, gate);
        matvec_q_rep(store, fb, wu, x, acts, up);
    }
}
'''


def sub1(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new, 1)


def main():
    src = open(V17).read()
    # 1. Insert pair kernel+dispatch after matvec_nib64_q4, before
    #    the prefill matmat section banner.
    anchor = "// ---------- batched prefill matmat (perf-prefill tlane) ----------"
    src = sub1(src, anchor, PAIR.strip() + "\n\n" + anchor, "insert pair")
    # 2. Decode FFN call site: two matvecs -> fused pair.
    old = """            matvec_q_rep(&store, &fb, lw.wgate, &hn, &acts, &mut gate);
            matvec_q_rep(&store, &fb, lw.wup, &hn, &acts, &mut up);"""
    new = """            matvec_q_rep_pair(&store, &fb, lw.wgate, lw.wup, &hn,
                              &acts, &mut gate, &mut up);"""
    src = sub1(src, old, new, "decode gate/up call site")
    open(OUT, "w").write(src)
    print(f"wrote {OUT} ({len(src)} bytes)")


if __name__ == "__main__":
    main()
