#!/usr/bin/env python3
"""s495: gate+up fused decode matvec candidates from shipped kvauto.

pair:  s144 granularity ported — per (rg, b) q4_sm_nib64 + shipped
       f32 epilogue for gate, then up, sharing acts[b].
pairj: finer — gate/up interleaved inside the sub-block (j) loop,
       sharing each act.qs splat and the bsums splat; 8 i16
       accumulator sets. Per-output integer sums and f32 epilogue
       order identical to matvec_nib64_q4 in both arms.
Dispatch: both rep_kind==1 and identical shape -> pair kernel,
else the exact two shipped matvec_q_rep calls.
Usage: transform.py <pair|pairj> <dest.rt>  (anchor-asserted)
"""
import pathlib, sys

MODE = sys.argv[1]
assert MODE in ("pair", "pairj"), MODE
ROOT = pathlib.Path(__file__).resolve().parent.parent
src = (ROOT / "engine-v19-kvauto/engine.rt").read_text()


def epilogue(rep, pre):
    return f"""            let d_e = Simd::<f32, 32>::from_slice(&{rep}.d[doff..doff + 32]);
            let d_o = Simd::<f32, 32>::from_slice(&{rep}.d[doff + 32..doff + 64]);
            let dm_e = Simd::<f32, 32>::from_slice(&{rep}.dmin[doff..doff + 32]);
            let dm_o = Simd::<f32, 32>::from_slice(&{rep}.dmin[doff + 32..doff + 64]);
            {pre}_e += Simd::splat(acts[b].d)
                * (d_e * {pre}s_e.cast::<f32>() - dm_e * {pre}m_e.cast::<f32>());
            {pre}_o += Simd::splat(acts[b].d)
                * (d_o * {pre}s_o.cast::<f32>() - dm_o * {pre}m_o.cast::<f32>());"""


STORE = """        let gl_e = g_e.to_array();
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
        }"""

HEAD = """fn matvec_nib64_q4_pair495(rep_g: &RepQ4Nib64, rep_u: &RepQ4Nib64,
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
        while b < rep_g.blocks {"""

TAIL = f"""            b += 1;
        }}
{STORE}
        rg += 1;
    }}
}}"""


def gen_pair():
    body = f"""            let (gs_e, gm_e, gs_o, gm_o) =
                q4_sm_nib64(rep_g, rg, b, &acts[b]);
            let doff = (rg * rep_g.blocks + b) * 64;
{epilogue("rep_g", "g")}
            let (us_e, um_e, us_o, um_o) =
                q4_sm_nib64(rep_u, rg, b, &acts[b]);
{epilogue("rep_u", "u")}"""
    return ("// ---- s495 pair: gate+up decode pair, per (rg, b) ----\n"
            + HEAD + "\n" + body + "\n" + TAIL + "\n")


def k_steps(acc_a, acc_b):
    """One k-unroll-4 chunk body for both reps sharing q splats.
    acc_a/acc_b: 'a' (k<16) or 'b' (k>=16) accumulator suffix."""
    lines = []
    for t in range(4):
        lines.append(
            f"                let q{t} = Simd::splat("
            f"act.qs[j * 32 + k + {t}] as i16);")
    for pre, rep in (("g", "rep_g"), ("u", "rep_u")):
        for t in range(4):
            lines.append(
                f"                let off{t} = {pre}_u_base + "
                f"(j * 32 + k + {t}) * 32;")
            lines.append(
                f"                let v{t} = Simd::<u8, 32>::from_slice("
                f"&{rep}.u[off{t}..off{t} + 32]).cast::<i16>();")
            lines.append(
                f"                {pre}_acc_{acc_a}e += "
                f"(v{t} & Simd::splat(0x0f)) * q{t};")
            lines.append(
                f"                {pre}_acc_{acc_b}o += "
                f"(v{t} >> Simd::splat(4)) * q{t};")
    return "\n".join(lines)


def gen_pairj():
    j_epilogue = []
    for pre, rep in (("g", "rep_g"), ("u", "rep_u")):
        j_epilogue.append(f"""            let moff = {pre}_meta_base + j * 64;
            let scale_e = Simd::<u8, 32>::from_slice(&{rep}.scales[moff..moff + 32])
                .cast::<i16>().cast::<i32>();
            let scale_o = Simd::<u8, 32>::from_slice(&{rep}.scales[moff + 32..moff + 64])
                .cast::<i16>().cast::<i32>();
            let mn_e = Simd::<u8, 32>::from_slice(&{rep}.mins[moff..moff + 32])
                .cast::<i16>().cast::<i32>();
            let mn_o = Simd::<u8, 32>::from_slice(&{rep}.mins[moff + 32..moff + 64])
                .cast::<i16>().cast::<i32>();
            {pre}s_e += ({pre}_acc_ae.cast::<i32>() + {pre}_acc_be.cast::<i32>()) * scale_e;
            {pre}s_o += ({pre}_acc_ao.cast::<i32>() + {pre}_acc_bo.cast::<i32>()) * scale_o;
            {pre}m_e += mn_e * bs;
            {pre}m_o += mn_o * bs;""")
    body = f"""            let act = &acts[b];
            let g_u_base = (rg * rep_g.blocks + b) * 256 * 32;
            let u_u_base = (rg * rep_u.blocks + b) * 256 * 32;
            let g_meta_base = (rg * rep_g.blocks + b) * 8 * 64;
            let u_meta_base = (rg * rep_u.blocks + b) * 8 * 64;
            let mut gs_e = Simd::<i32, 32>::splat(0);
            let mut gm_e = Simd::<i32, 32>::splat(0);
            let mut gs_o = Simd::<i32, 32>::splat(0);
            let mut gm_o = Simd::<i32, 32>::splat(0);
            let mut us_e = Simd::<i32, 32>::splat(0);
            let mut um_e = Simd::<i32, 32>::splat(0);
            let mut us_o = Simd::<i32, 32>::splat(0);
            let mut um_o = Simd::<i32, 32>::splat(0);
            let mut j = 0;
            while j < 8 {{
                let mut g_acc_ae = Simd::<i16, 32>::splat(0);
                let mut g_acc_be = Simd::<i16, 32>::splat(0);
                let mut g_acc_ao = Simd::<i16, 32>::splat(0);
                let mut g_acc_bo = Simd::<i16, 32>::splat(0);
                let mut u_acc_ae = Simd::<i16, 32>::splat(0);
                let mut u_acc_be = Simd::<i16, 32>::splat(0);
                let mut u_acc_ao = Simd::<i16, 32>::splat(0);
                let mut u_acc_bo = Simd::<i16, 32>::splat(0);
                let mut k = 0;
                while k < 16 {{
{k_steps("a", "a")}
                    k += 4;
                }}
                while k < 32 {{
{k_steps("b", "b")}
                    k += 4;
                }}
                let bs = Simd::splat(act.bsums[2 * j] as i32 + act.bsums[2 * j + 1] as i32);
{chr(10).join(j_epilogue)}
                j += 1;
            }}
            let doff = (rg * rep_g.blocks + b) * 64;
{epilogue("rep_g", "g")}
{epilogue("rep_u", "u")}"""
    return ("// ---- s495 pairj: gate+up decode pair, per (rg, b, j) ----\n"
            "// Shared act.qs/bsums splats; q4_sm_nib64 arithmetic per rep.\n"
            + HEAD + "\n" + body + "\n" + TAIL + "\n")


DISPATCH = """
/// s495 dispatch: fused pair when both gate/up are repacked Q4 of
/// identical shape, else the exact two shipped matvec_q_rep calls.
fn matvec_q_rep_pair495(store: &RepStore, fb: &[Vec<u8>],
                        wg: Weight, wu: Weight, x: &[f32],
                        acts: &[Q8K], gate: &mut [f32],
                        up: &mut [f32]) {
    if wg.rep_kind == 1 && wu.rep_kind == 1
        && wg.rows == wu.rows && wg.cols == wu.cols {
        assert!(acts.len() >= wg.cols / 256);
        assert!(gate.len() >= wg.rows && up.len() >= wu.rows);
        matvec_nib64_q4_pair495(&store.q4[wg.rep_idx],
                                &store.q4[wu.rep_idx], acts, gate, up);
    } else {
        matvec_q_rep(store, fb, wg, x, acts, gate);
        matvec_q_rep(store, fb, wu, x, acts, up);
    }
}
"""


def sub1(s, old, new, what):
    assert s.count(old) == 1, (what, s.count(old))
    return s.replace(old, new, 1)


kernel = gen_pair() if MODE == "pair" else gen_pairj()
anchor = "// ---------- batched prefill matmat (perf-prefill tlane) ----------"
src = sub1(src, anchor, kernel + DISPATCH.strip() + "\n\n" + anchor,
           "insert pair kernel+dispatch")
old = ("            matvec_q_rep(&store, &fb, lw.wgate, &hn, &acts, &mut gate);\n"
       "            matvec_q_rep(&store, &fb, lw.wup, &hn, &acts, &mut up);")
new = ("            matvec_q_rep_pair495(&store, &fb, lw.wgate, lw.wup, &hn,\n"
       "                                 &acts, &mut gate, &mut up);")
src = sub1(src, old, new, "decode gate/up call site")
pathlib.Path(sys.argv[2]).write_text(src)
print(f"wrote {sys.argv[2]} mode={MODE} ({len(src)} bytes)")
