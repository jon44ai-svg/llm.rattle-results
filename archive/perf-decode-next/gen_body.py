#!/usr/bin/env python3
"""Generate body.rt: Q4/Q6 decode next-slice variants.

Base kernels/converters are extracted verbatim from engine-v14 by
transform.py (q4_sm_nib64 = r64-nib-x16-u4, q6_t_r32 = r32-i8-2acci).
Variants here share the exact same layouts (Q4 152 B/blk, Q6 276 B/blk)
except meta16 (168 B/blk, scales/mins pre-cast to i16).

Q4 variant ids:
 0 base-x16-u4      engine verbatim (halves: k<16 -> acc_a, k>=16 -> acc_b)
 1 2acci-u2         even k -> acc_a, odd k -> acc_b, interleaved pairs
 2 2acci-u4         4 k/iter assigned a,b,a,b
 3 pb-halves-u4     pre-broadcast act vectors, build timed per matvec
 4 pb-2acci-u2      pre-broadcast + 2acci, build timed per matvec
 5 u8               halves, k-unroll x8
 6 la-u4            halves u4, explicit load-ahead of v0..v3/q0..q3
 7 meta16           scales/mins i16 (168 B/blk), halves u4
 8 pb-excl          pre-broadcast halves u4, build NOT timed (bound)
 9 pb-2acci-excl    pre-broadcast 2acci-u2, build NOT timed (bound)
Q6 variant ids: 0 base-2acci, 1 pb (build timed), 2 pb-excl (bound)
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def q_expr(pb, kexpr):
    if pb == "q16":
        return f"Simd::splat(qs16[b * 256 + j * 32 + {kexpr}])"
    if pb:
        return (f"Simd::<i16, 32>::from_slice("
                f"&actvec[((b * 256 + j * 32 + {kexpr}) * 32).."
                f"((b * 256 + j * 32 + {kexpr}) * 32) + 32])")
    return f"Simd::splat(act.qs[j * 32 + {kexpr}] as i16)"


def step(pb, kexpr, ae, ao, ind="            "):
    return (
        f"{ind}let off = u_base + (j * 32 + {kexpr}) * 32;\n"
        f"{ind}let v = Simd::<u8, 32>::from_slice(&rep.u[off..off + 32])"
        f".cast::<i16>();\n"
        f"{ind}let q = {q_expr(pb, kexpr)};\n"
        f"{ind}{ae} += (v & Simd::splat(0x0f)) * q;\n"
        f"{ind}{ao} += (v >> Simd::splat(4)) * q;\n")


def epilogue(meta16):
    if meta16:
        load = lambda src, off: (
            f"Simd::<i16, 32>::from_slice(&meta.{src}[{off}..{off} + 32])"
            f".cast::<i32>()")
    else:
        load = lambda src, off: (
            f"Simd::<u8, 32>::from_slice(&rep.{src}[{off}..{off} + 32])"
            f".cast::<i16>().cast::<i32>()")
    return f"""        let moff = meta_base + j * 64;
        let scale_e = {load('scales', 'moff')};
        let scale_o = {load('scales', 'moff + 32')};
        let mn_e = {load('mins', 'moff')};
        let mn_o = {load('mins', 'moff + 32')};
        let bs = Simd::splat(act.bsums[2 * j] as i32 + act.bsums[2 * j + 1] as i32);
        s_e += (acc_ae.cast::<i32>() + acc_be.cast::<i32>()) * scale_e;
        s_o += (acc_ao.cast::<i32>() + acc_bo.cast::<i32>()) * scale_o;
        m_e += mn_e * bs;
        m_o += mn_o * bs;
        j += 1;
"""


def q4_kernel(name, mode, pb=False, meta16=False):
    """mode: 2acci-u2 | 2acci-u4 | halves-u4 | u8 | la-u4"""
    sig_extra = ""
    if pb == "q16":
        sig_extra = ", qs16: &[i16]"
    elif pb:
        sig_extra = ", actvec: &[i16]"
    if meta16:
        sig_extra = ", meta: &Meta16"
    body = ""
    if mode == "2acci-u2":
        body = ("        let mut k = 0;\n        while k < 32 {\n"
                + step(pb, "k + 0", "acc_ae", "acc_ao")
                + step(pb, "k + 1", "acc_be", "acc_bo")
                + "            k += 2;\n        }\n")
    elif mode == "2acci-u4":
        body = ("        let mut k = 0;\n        while k < 32 {\n"
                + step(pb, "k + 0", "acc_ae", "acc_ao")
                + step(pb, "k + 1", "acc_be", "acc_bo")
                + step(pb, "k + 2", "acc_ae", "acc_ao")
                + step(pb, "k + 3", "acc_be", "acc_bo")
                + "            k += 4;\n        }\n")
    elif mode in ("halves-u4", "u8", "meta16-u8", "q16-u4"):
        un = 8 if mode in ("u8", "meta16-u8") else 4
        for lo, hi, ae, ao in [(0, 16, "acc_ae", "acc_ao"),
                               (16, 32, "acc_be", "acc_bo")]:
            body += (f"        let mut k = {lo};\n"
                     f"        while k < {hi} {{\n")
            for t in range(un):
                body += step(pb, f"k + {t}", ae, ao)
            body += f"            k += {un};\n        }}\n"
    elif mode == "la-u4":
        for lo, hi, ae, ao in [(0, 16, "acc_ae", "acc_ao"),
                               (16, 32, "acc_be", "acc_bo")]:
            body += (f"        let mut k = {lo};\n"
                     f"        while k < {hi} {{\n")
            for t in range(4):
                body += (f"            let off{t} = u_base + "
                         f"(j * 32 + k + {t}) * 32;\n"
                         f"            let v{t} = Simd::<u8, 32>::from_slice"
                         f"(&rep.u[off{t}..off{t} + 32]).cast::<i16>();\n"
                         f"            let q{t} = Simd::splat("
                         f"act.qs[j * 32 + k + {t}] as i16);\n")
            for t in range(4):
                body += (f"            {ae} += (v{t} & Simd::splat(0x0f))"
                         f" * q{t};\n"
                         f"            {ao} += (v{t} >> Simd::splat(4))"
                         f" * q{t};\n")
            body += "            k += 4;\n        }\n"
    else:
        raise ValueError(mode)
    return f"""fn {name}(rep: &RepQ4Nib64, rg: usize, b: usize, act: &Q8K{sig_extra})
    -> (Simd<i32, 32>, Simd<i32, 32>, Simd<i32, 32>, Simd<i32, 32>) {{
    let u_base = (rg * rep.blocks + b) * 256 * 32;
    let meta_base = (rg * rep.blocks + b) * 8 * 64;
    let mut s_e = Simd::<i32, 32>::splat(0);
    let mut m_e = Simd::<i32, 32>::splat(0);
    let mut s_o = Simd::<i32, 32>::splat(0);
    let mut m_o = Simd::<i32, 32>::splat(0);
    let mut j = 0;
    while j < 8 {{
        let mut acc_ae = Simd::<i16, 32>::splat(0);
        let mut acc_be = Simd::<i16, 32>::splat(0);
        let mut acc_ao = Simd::<i16, 32>::splat(0);
        let mut acc_bo = Simd::<i16, 32>::splat(0);
{body}{epilogue(meta16)}    }}
    (s_e, m_e, s_o, m_o)
}}

"""


def q4_matvec(name, sm, pb=False, meta16=False):
    sig_extra = ""
    call_extra = ""
    if pb == "q16":
        sig_extra = ", qs16: &[i16]"
        call_extra = ", qs16"
    elif pb:
        sig_extra = ", actvec: &[i16]"
        call_extra = ", actvec"
    if meta16:
        sig_extra = ", meta: &Meta16"
        call_extra = ", meta"
    return f"""fn {name}(rep: &RepQ4Nib64, acts: &[Q8K]{sig_extra}, out: &mut [f32]) {{
    let groups = rep.rows / 64;
    let mut rg = 0;
    while rg < groups {{
        let mut out_e = Simd::<f32, 32>::splat(0.0);
        let mut out_o = Simd::<f32, 32>::splat(0.0);
        let mut b = 0;
        while b < rep.blocks {{
            let (s_e, m_e, s_o, m_o) = {sm}(rep, rg, b, &acts[b]{call_extra});
            let doff = (rg * rep.blocks + b) * 64;
            let d_e = Simd::<f32, 32>::from_slice(&rep.d[doff..doff + 32]);
            let d_o = Simd::<f32, 32>::from_slice(&rep.d[doff + 32..doff + 64]);
            let dm_e = Simd::<f32, 32>::from_slice(&rep.dmin[doff..doff + 32]);
            let dm_o = Simd::<f32, 32>::from_slice(&rep.dmin[doff + 32..doff + 64]);
            out_e += Simd::splat(acts[b].d)
                * (d_e * s_e.cast::<f32>() - dm_e * m_e.cast::<f32>());
            out_o += Simd::splat(acts[b].d)
                * (d_o * s_o.cast::<f32>() - dm_o * m_o.cast::<f32>());
            b += 1;
        }}
        let lanes_e = out_e.to_array();
        let lanes_o = out_o.to_array();
        let mut p = 0;
        while p < 32 {{
            out[rg * 64 + 2 * p] = lanes_e[p];
            out[rg * 64 + 2 * p + 1] = lanes_o[p];
            p += 1;
        }}
        rg += 1;
    }}
}}

"""


Q6_PB = """
fn q6_t_r32_pb(rep: &RepQ6, rg: usize, b: usize, act: &Q8K,
               actvec: &[i16]) -> Simd<i32, 32> {
    let c_base = (rg * rep.blocks + b) * 256 * 32;
    let meta_base = (rg * rep.blocks + b) * 16 * 32;
    let mut t_acc = Simd::<i32, 32>::splat(0);
    let mut j = 0;
    while j < 16 {
        let mut acc_a = Simd::<i16, 32>::splat(0);
        let mut acc_b = Simd::<i16, 32>::splat(0);
        let mut k = 0;
        while k < 16 {
            acc_a += Simd::<i8, 32>::from_slice(&rep.c[c_base + (j * 16 + k) * 32..c_base + (j * 16 + k) * 32 + 32]).cast::<i16>() * Simd::<i16, 32>::from_slice(&actvec[((b * 256 + j * 16 + k) * 32)..((b * 256 + j * 16 + k) * 32) + 32]);
            acc_b += Simd::<i8, 32>::from_slice(&rep.c[c_base + (j * 16 + k + 1) * 32..c_base + (j * 16 + k + 1) * 32 + 32]).cast::<i16>() * Simd::<i16, 32>::from_slice(&actvec[((b * 256 + j * 16 + k + 1) * 32)..((b * 256 + j * 16 + k + 1) * 32) + 32]);
            k += 2;
        }
        let dsum = acc_a.cast::<i32>() + acc_b.cast::<i32>();
        let moff = meta_base + j * 32;
        let scale = Simd::<i8, 32>::from_slice(&rep.scales[moff..moff + 32])
            .cast::<i16>().cast::<i32>();
        t_acc += dsum * scale;
        j += 1;
    }
    t_acc
}

fn matvec_r32_pb_q6(rep: &RepQ6, acts: &[Q8K], actvec: &[i16],
                    out: &mut [f32]) {
    let groups = rep.rows / 32;
    let mut rg = 0;
    while rg < groups {
        let mut out_acc = Simd::<f32, 32>::splat(0.0);
        let mut b = 0;
        while b < rep.blocks {
            let t_acc = q6_t_r32_pb(rep, rg, b, &acts[b], actvec);
            let doff = (rg * rep.blocks + b) * 32;
            let d_vec = Simd::<f32, 32>::from_slice(&rep.d[doff..doff + 32]);
            out_acc += Simd::splat(acts[b].d) * d_vec * t_acc.cast::<f32>();
            b += 1;
        }
        let lanes = out_acc.to_array();
        let mut lane = 0;
        while lane < 32 {
            out[rg * 32 + lane] = lanes[lane];
            lane += 1;
        }
        rg += 1;
    }
}

"""

SLICE_I32 = r"""
fn q4_sm_slice(rep: &RepQ4Nib64, rg: usize, b: usize, act: &Q8K)
    -> (Simd<i32, 32>, Simd<i32, 32>, Simd<i32, 32>, Simd<i32, 32>) {
    let u = &rep.u[(rg * rep.blocks + b) * 256 * 32
                   ..(rg * rep.blocks + b + 1) * 256 * 32];
    let scales = &rep.scales[(rg * rep.blocks + b) * 8 * 64
                             ..(rg * rep.blocks + b + 1) * 8 * 64];
    let mins = &rep.mins[(rg * rep.blocks + b) * 8 * 64
                         ..(rg * rep.blocks + b + 1) * 8 * 64];
    let mut s_e = Simd::<i32, 32>::splat(0);
    let mut m_e = Simd::<i32, 32>::splat(0);
    let mut s_o = Simd::<i32, 32>::splat(0);
    let mut m_o = Simd::<i32, 32>::splat(0);
    let mut j = 0;
    while j < 8 {
        let mut acc_ae = Simd::<i16, 32>::splat(0);
        let mut acc_be = Simd::<i16, 32>::splat(0);
        let mut acc_ao = Simd::<i16, 32>::splat(0);
        let mut acc_bo = Simd::<i16, 32>::splat(0);
        let mut k = 0;
        while k < 16 {
            let off0 = (j * 32 + k + 0) * 32;
            let v0 = Simd::<u8, 32>::from_slice(&u[off0..off0 + 32]).cast::<i16>();
            let q0 = Simd::splat(act.qs[j * 32 + k + 0] as i16);
            acc_ae += (v0 & Simd::splat(0x0f)) * q0;
            acc_ao += (v0 >> Simd::splat(4)) * q0;
            let off1 = (j * 32 + k + 1) * 32;
            let v1 = Simd::<u8, 32>::from_slice(&u[off1..off1 + 32]).cast::<i16>();
            let q1 = Simd::splat(act.qs[j * 32 + k + 1] as i16);
            acc_ae += (v1 & Simd::splat(0x0f)) * q1;
            acc_ao += (v1 >> Simd::splat(4)) * q1;
            let off2 = (j * 32 + k + 2) * 32;
            let v2 = Simd::<u8, 32>::from_slice(&u[off2..off2 + 32]).cast::<i16>();
            let q2 = Simd::splat(act.qs[j * 32 + k + 2] as i16);
            acc_ae += (v2 & Simd::splat(0x0f)) * q2;
            acc_ao += (v2 >> Simd::splat(4)) * q2;
            let off3 = (j * 32 + k + 3) * 32;
            let v3 = Simd::<u8, 32>::from_slice(&u[off3..off3 + 32]).cast::<i16>();
            let q3 = Simd::splat(act.qs[j * 32 + k + 3] as i16);
            acc_ae += (v3 & Simd::splat(0x0f)) * q3;
            acc_ao += (v3 >> Simd::splat(4)) * q3;
            k += 4;
        }
        while k < 32 {
            let off0 = (j * 32 + k + 0) * 32;
            let v0 = Simd::<u8, 32>::from_slice(&u[off0..off0 + 32]).cast::<i16>();
            let q0 = Simd::splat(act.qs[j * 32 + k + 0] as i16);
            acc_be += (v0 & Simd::splat(0x0f)) * q0;
            acc_bo += (v0 >> Simd::splat(4)) * q0;
            let off1 = (j * 32 + k + 1) * 32;
            let v1 = Simd::<u8, 32>::from_slice(&u[off1..off1 + 32]).cast::<i16>();
            let q1 = Simd::splat(act.qs[j * 32 + k + 1] as i16);
            acc_be += (v1 & Simd::splat(0x0f)) * q1;
            acc_bo += (v1 >> Simd::splat(4)) * q1;
            let off2 = (j * 32 + k + 2) * 32;
            let v2 = Simd::<u8, 32>::from_slice(&u[off2..off2 + 32]).cast::<i16>();
            let q2 = Simd::splat(act.qs[j * 32 + k + 2] as i16);
            acc_be += (v2 & Simd::splat(0x0f)) * q2;
            acc_bo += (v2 >> Simd::splat(4)) * q2;
            let off3 = (j * 32 + k + 3) * 32;
            let v3 = Simd::<u8, 32>::from_slice(&u[off3..off3 + 32]).cast::<i16>();
            let q3 = Simd::splat(act.qs[j * 32 + k + 3] as i16);
            acc_be += (v3 & Simd::splat(0x0f)) * q3;
            acc_bo += (v3 >> Simd::splat(4)) * q3;
            k += 4;
        }
        let moff = j * 64;
        let scale_e = Simd::<u8, 32>::from_slice(&scales[moff..moff + 32])
            .cast::<i16>().cast::<i32>();
        let scale_o = Simd::<u8, 32>::from_slice(&scales[moff + 32..moff + 64])
            .cast::<i16>().cast::<i32>();
        let mn_e = Simd::<u8, 32>::from_slice(&mins[moff..moff + 32])
            .cast::<i16>().cast::<i32>();
        let mn_o = Simd::<u8, 32>::from_slice(&mins[moff + 32..moff + 64])
            .cast::<i16>().cast::<i32>();
        let bs = Simd::splat(act.bsums[2 * j] as i32 + act.bsums[2 * j + 1] as i32);
        s_e += (acc_ae.cast::<i32>() + acc_be.cast::<i32>()) * scale_e;
        s_o += (acc_ao.cast::<i32>() + acc_bo.cast::<i32>()) * scale_o;
        m_e += mn_e * bs;
        m_o += mn_o * bs;
        j += 1;
    }
    (s_e, m_e, s_o, m_o)
}

/// i32 accumulators over the full subblock (madd-fusion probe):
/// acc += ((v & 0x0f) * q).cast::<i32>() per k.
fn q4_sm_i32acc(rep: &RepQ4Nib64, rg: usize, b: usize, act: &Q8K)
    -> (Simd<i32, 32>, Simd<i32, 32>, Simd<i32, 32>, Simd<i32, 32>) {
    let u_base = (rg * rep.blocks + b) * 256 * 32;
    let meta_base = (rg * rep.blocks + b) * 8 * 64;
    let mut s_e = Simd::<i32, 32>::splat(0);
    let mut m_e = Simd::<i32, 32>::splat(0);
    let mut s_o = Simd::<i32, 32>::splat(0);
    let mut m_o = Simd::<i32, 32>::splat(0);
    let mut j = 0;
    while j < 8 {
        let mut acc_e = Simd::<i32, 32>::splat(0);
        let mut acc_o = Simd::<i32, 32>::splat(0);
        let mut k = 0;
        while k < 32 {
            let off0 = u_base + (j * 32 + k + 0) * 32;
            let v0 = Simd::<u8, 32>::from_slice(&rep.u[off0..off0 + 32]).cast::<i16>();
            let q0 = Simd::splat(act.qs[j * 32 + k + 0] as i16);
            acc_e += ((v0 & Simd::splat(0x0f)) * q0).cast::<i32>();
            acc_o += ((v0 >> Simd::splat(4)) * q0).cast::<i32>();
            let off1 = u_base + (j * 32 + k + 1) * 32;
            let v1 = Simd::<u8, 32>::from_slice(&rep.u[off1..off1 + 32]).cast::<i16>();
            let q1 = Simd::splat(act.qs[j * 32 + k + 1] as i16);
            acc_e += ((v1 & Simd::splat(0x0f)) * q1).cast::<i32>();
            acc_o += ((v1 >> Simd::splat(4)) * q1).cast::<i32>();
            k += 2;
        }
        let moff = meta_base + j * 64;
        let scale_e = Simd::<u8, 32>::from_slice(&rep.scales[moff..moff + 32])
            .cast::<i16>().cast::<i32>();
        let scale_o = Simd::<u8, 32>::from_slice(&rep.scales[moff + 32..moff + 64])
            .cast::<i16>().cast::<i32>();
        let mn_e = Simd::<u8, 32>::from_slice(&rep.mins[moff..moff + 32])
            .cast::<i16>().cast::<i32>();
        let mn_o = Simd::<u8, 32>::from_slice(&rep.mins[moff + 32..moff + 64])
            .cast::<i16>().cast::<i32>();
        let bs = Simd::splat(act.bsums[2 * j] as i32 + act.bsums[2 * j + 1] as i32);
        s_e += acc_e * scale_e;
        s_o += acc_o * scale_o;
        m_e += mn_e * bs;
        m_o += mn_o * bs;
        j += 1;
    }
    (s_e, m_e, s_o, m_o)
}

fn q6_t_r32_q16(rep: &RepQ6, rg: usize, b: usize, act: &Q8K,
                qs16: &[i16]) -> Simd<i32, 32> {
    let c_base = (rg * rep.blocks + b) * 256 * 32;
    let meta_base = (rg * rep.blocks + b) * 16 * 32;
    let mut t_acc = Simd::<i32, 32>::splat(0);
    let mut j = 0;
    while j < 16 {
        let mut acc_a = Simd::<i16, 32>::splat(0);
        let mut acc_b = Simd::<i16, 32>::splat(0);
        let mut k = 0;
        while k < 16 {
            acc_a += Simd::<i8, 32>::from_slice(&rep.c[c_base + (j * 16 + k) * 32..c_base + (j * 16 + k) * 32 + 32]).cast::<i16>() * Simd::splat(qs16[b * 256 + j * 16 + k]);
            acc_b += Simd::<i8, 32>::from_slice(&rep.c[c_base + (j * 16 + k + 1) * 32..c_base + (j * 16 + k + 1) * 32 + 32]).cast::<i16>() * Simd::splat(qs16[b * 256 + j * 16 + k + 1]);
            k += 2;
        }
        let dsum = acc_a.cast::<i32>() + acc_b.cast::<i32>();
        let moff = meta_base + j * 32;
        let scale = Simd::<i8, 32>::from_slice(&rep.scales[moff..moff + 32])
            .cast::<i16>().cast::<i32>();
        t_acc += dsum * scale;
        j += 1;
    }
    t_acc
}

fn matvec_r32_q16_q6(rep: &RepQ6, acts: &[Q8K], qs16: &[i16],
                     out: &mut [f32]) {
    let groups = rep.rows / 32;
    let mut rg = 0;
    while rg < groups {
        let mut out_acc = Simd::<f32, 32>::splat(0.0);
        let mut b = 0;
        while b < rep.blocks {
            let t_acc = q6_t_r32_q16(rep, rg, b, &acts[b], qs16);
            let doff = (rg * rep.blocks + b) * 32;
            let d_vec = Simd::<f32, 32>::from_slice(&rep.d[doff..doff + 32]);
            out_acc += Simd::splat(acts[b].d) * d_vec * t_acc.cast::<f32>();
            b += 1;
        }
        let lanes = out_acc.to_array();
        let mut lane = 0;
        while lane < 32 {
            out[rg * 32 + lane] = lanes[lane];
            lane += 1;
        }
        rg += 1;
    }
}

"""


def slice_kernel(name, unroll, meta16):
    def steps(lo, hi, ae, ao):
        out = f"        let mut k = {lo};\n        while k < {hi} {{\n"
        for t in range(unroll):
            out += (f"            let off{t} = (j * 32 + k + {t}) * 32;\n"
                    f"            let v{t} = Simd::<u8, 32>::from_slice(&u[off{t}..off{t} + 32]).cast::<i16>();\n"
                    f"            let q{t} = Simd::splat(act.qs[j * 32 + k + {t}] as i16);\n"
                    f"            {ae} += (v{t} & Simd::splat(0x0f)) * q{t};\n"
                    f"            {ao} += (v{t} >> Simd::splat(4)) * q{t};\n")
        out += f"            k += {unroll};\n        }}\n"
        return out
    if meta16:
        meta_sig = ", meta: &Meta16"
        meta_load = """    let scales = &meta.scales[(rg * rep.blocks + b) * 8 * 64
                              ..(rg * rep.blocks + b + 1) * 8 * 64];
    let mins = &meta.mins[(rg * rep.blocks + b) * 8 * 64
                          ..(rg * rep.blocks + b + 1) * 8 * 64];
"""
        load = lambda src, off: (f"Simd::<i16, 32>::from_slice(&{src}[{off}..{off} + 32])"
                                 f".cast::<i32>()")
    else:
        meta_sig = ""
        meta_load = """    let scales = &rep.scales[(rg * rep.blocks + b) * 8 * 64
                             ..(rg * rep.blocks + b + 1) * 8 * 64];
    let mins = &rep.mins[(rg * rep.blocks + b) * 8 * 64
                         ..(rg * rep.blocks + b + 1) * 8 * 64];
"""
        load = lambda src, off: (f"Simd::<u8, 32>::from_slice(&{src}[{off}..{off} + 32])"
                                 f".cast::<i16>().cast::<i32>()")
    return f"""fn {name}(rep: &RepQ4Nib64, rg: usize, b: usize, act: &Q8K{meta_sig})
    -> (Simd<i32, 32>, Simd<i32, 32>, Simd<i32, 32>, Simd<i32, 32>) {{
    let u = &rep.u[(rg * rep.blocks + b) * 256 * 32
                   ..(rg * rep.blocks + b + 1) * 256 * 32];
{meta_load}    let mut s_e = Simd::<i32, 32>::splat(0);
    let mut m_e = Simd::<i32, 32>::splat(0);
    let mut s_o = Simd::<i32, 32>::splat(0);
    let mut m_o = Simd::<i32, 32>::splat(0);
    let mut j = 0;
    while j < 8 {{
        let mut acc_ae = Simd::<i16, 32>::splat(0);
        let mut acc_be = Simd::<i16, 32>::splat(0);
        let mut acc_ao = Simd::<i16, 32>::splat(0);
        let mut acc_bo = Simd::<i16, 32>::splat(0);
{steps(0, 16, "acc_ae", "acc_ao")}{steps(16, 32, "acc_be", "acc_bo")}        let moff = j * 64;
        let scale_e = {load('scales', 'moff')};
        let scale_o = {load('scales', 'moff + 32')};
        let mn_e = {load('mins', 'moff')};
        let mn_o = {load('mins', 'moff + 32')};
        let bs = Simd::splat(act.bsums[2 * j] as i32 + act.bsums[2 * j + 1] as i32);
        s_e += (acc_ae.cast::<i32>() + acc_be.cast::<i32>()) * scale_e;
        s_o += (acc_ao.cast::<i32>() + acc_bo.cast::<i32>()) * scale_o;
        m_e += mn_e * bs;
        m_o += mn_o * bs;
        j += 1;
    }}
    (s_e, m_e, s_o, m_o)
}}

"""


HARNESS = r'''
// ---- harness ----
struct Meta16 { scales: Vec<i16>, mins: Vec<i16> }

fn make_meta16(rep: &RepQ4Nib64) -> Meta16 {
    let mut scales = vec![0i16; rep.scales.len()];
    let mut mins = vec![0i16; rep.mins.len()];
    let mut i = 0;
    while i < rep.scales.len() {
        scales[i] = rep.scales[i] as i16;
        mins[i] = rep.mins[i] as i16;
        i += 1;
    }
    Meta16 { scales, mins }
}

/// actvec[(b*256+k)*32 .. +32] = splat(acts[b].qs[k]).
fn build_actvec(acts: &[Q8K], actvec: &mut [i16]) {
    let mut b = 0;
    while b < acts.len() {
        let mut k = 0;
        while k < 256 {
            let off = (b * 256 + k) * 32;
            Simd::<i16, 32>::splat(acts[b].qs[k] as i16)
                .copy_to_slice(&mut actvec[off..off + 32]);
            k += 1;
        }
        b += 1;
    }
}

fn build_qs16(acts: &[Q8K], qs16: &mut [i16]) {
    let mut b = 0;
    while b < acts.len() {
        let mut k = 0;
        while k < 256 {
            qs16[b * 256 + k] = acts[b].qs[k] as i16;
            k += 1;
        }
        b += 1;
    }
}

fn q4_label(id: usize) -> &'static str {
    match id {
        0 => "base-x16-u4",
        1 => "2acci-u2",
        2 => "2acci-u4",
        3 => "pb-halves-u4",
        4 => "pb-2acci-u2",
        5 => "u8",
        6 => "la-u4",
        7 => "meta16",
        8 => "pb-excl",
        9 => "pb-2acci-excl",
        10 => "meta16-u8",
        11 => "slice-u4",
        12 => "q16-u4",
        13 => "i32acc",
        14 => "slice-u8",
        _ => "slice-meta16-u8",
    }
}

fn q4_rep_bytes(id: usize, rep: &RepQ4Nib64) -> usize {
    let base = rep.u.len() + rep.scales.len() + rep.mins.len()
        + (rep.d.len() + rep.dmin.len()) * 4;
    if id == 7 || id == 10 || id == 15 { base + rep.scales.len() + rep.mins.len() } else { base }
}

/// One Q4 matvec; pb ids 3/4 rebuild actvec inside (timed by caller),
/// 8/9 use the prebuilt actvec.
fn run_q4(id: usize, rep: &RepQ4Nib64, meta: &Meta16, acts: &[Q8K],
          actvec: &mut [i16], qs16: &[i16], out: &mut [f32]) {
    match id {
        0 => matvec_nib64_q4(rep, acts, out),
        1 => matvec_2acci_u2(rep, acts, out),
        2 => matvec_2acci_u4(rep, acts, out),
        3 => { build_actvec(acts, actvec);
               matvec_pb_halves(rep, acts, actvec, out); }
        4 => { build_actvec(acts, actvec);
               matvec_pb_2acci(rep, acts, actvec, out); }
        5 => matvec_u8(rep, acts, out),
        6 => matvec_la(rep, acts, out),
        7 => matvec_meta16(rep, acts, meta, out),
        8 => matvec_pb_halves(rep, acts, actvec, out),
        9 => matvec_pb_2acci(rep, acts, actvec, out),
        10 => matvec_meta16_u8(rep, acts, meta, out),
        11 => matvec_slice(rep, acts, out),
        12 => matvec_q16(rep, acts, qs16, out),
        13 => matvec_i32acc(rep, acts, out),
        14 => matvec_slice_u8(rep, acts, out),
        _ => matvec_slice_meta16_u8(rep, acts, meta, out),
    }
}

fn q6_label(id: usize) -> &'static str {
    match id { 0 => "base-2acci", 1 => "pb", 2 => "pb-excl", _ => "q16" }
}

fn run_q6(id: usize, rep: &RepQ6, acts: &[Q8K], actvec: &mut [i16],
          qs16: &[i16], out: &mut [f32]) {
    match id {
        0 => matvec_r32_q6(rep, acts, out),
        1 => { build_actvec(acts, actvec);
               matvec_r32_pb_q6(rep, acts, actvec, out); }
        2 => matvec_r32_pb_q6(rep, acts, actvec, out),
        _ => matvec_r32_q16_q6(rep, acts, qs16, out),
    }
}

fn checksum(out: &[f32]) -> f64 {
    let mut s: f64 = 0.0;
    let mut i = 0;
    while i < out.len() { s += out[i] as f64; i += 1; }
    s
}

fn compare(name: &str, variant: &str, reference: &[f32], out: &[f32]) {
    let mut bad: usize = 0;
    let mut maxdiff: f32 = 0.0;
    let mut i = 0;
    while i < reference.len() {
        if reference[i].to_bits() != out[i].to_bits() { bad += 1; }
        let d = reference[i] - out[i];
        let ad = if d < 0.0 { -d } else { d };
        if ad > maxdiff { maxdiff = ad; }
        i += 1;
    }
    println!("compare {} variant={} rows={} max_abs_diff={:.9e} bad_bits={}",
             name, variant, reference.len(), maxdiff, bad);
}

fn sort_u64(v: &mut Vec<u64>) {
    let mut i = 1;
    while i < v.len() {
        let x = v[i];
        let mut j = i;
        while j > 0 && v[j - 1] > x { v[j] = v[j - 1]; j -= 1; }
        v[j] = x;
        i += 1;
    }
}

fn print_bench(name: &str, variant: &str, elems: usize, orig_bytes: usize,
               rep_bytes: usize, times: &mut Vec<u64>, cs: f64) {
    sort_u64(times);
    let best = times[0] as f64;
    let med = times[times.len() / 2] as f64;
    println!("bench {} variant={} elems={} orig_bytes={} rep_bytes={} rounds={} best_ms={:.4} median_ms={:.4} gelem_s_best={:.3} gb_s_orig_best={:.3} gb_s_rep_best={:.3} checksum={:.9e}",
             name, variant, elems, orig_bytes, rep_bytes, times.len(),
             best / 1.0e6, med / 1.0e6,
             elems as f64 / best,
             orig_bytes as f64 / best,
             rep_bytes as f64 / best, cs);
}

/// Paired interleaved AB/BA: base (id 0) vs variant, same tensor.
fn bench_pair_q4(name: &str, rep: &RepQ4Nib64, meta: &Meta16,
                 acts: &[Q8K], actvec: &mut [i16], qs16: &[i16], id: usize,
                 rounds: usize) {
    let rows = rep.rows;
    let mut out = vec![0.0f32; rows];
    let mut t_base: Vec<u64> = Vec::new();
    let mut t_var: Vec<u64> = Vec::new();
    let mut cs: f64 = 0.0;
    // warmup both
    run_q4(0, rep, meta, acts, actvec, qs16, &mut out);
    run_q4(id, rep, meta, acts, actvec, qs16, &mut out);
    let mut r = 0;
    while r < rounds {
        if r % 2 == 0 {
            let t = Instant::now();
            run_q4(0, rep, meta, acts, actvec, qs16, &mut out);
            t_base.push(t.elapsed().as_nanos() as u64);
            cs += out[0] as f64;
            let t = Instant::now();
            run_q4(id, rep, meta, acts, actvec, qs16, &mut out);
            t_var.push(t.elapsed().as_nanos() as u64);
            cs += out[0] as f64;
        } else {
            let t = Instant::now();
            run_q4(id, rep, meta, acts, actvec, qs16, &mut out);
            t_var.push(t.elapsed().as_nanos() as u64);
            cs += out[0] as f64;
            let t = Instant::now();
            run_q4(0, rep, meta, acts, actvec, qs16, &mut out);
            t_base.push(t.elapsed().as_nanos() as u64);
            cs += out[0] as f64;
        }
        r += 1;
    }
    let orig = rows * (rep.cols / 256) * 144;
    // paired per-round ratios (t_base[i] vs t_var[i] are same round)
    let mut ratios: Vec<u64> = Vec::new();
    let mut i = 0;
    while i < rounds {
        ratios.push((t_base[i] as f64 / t_var[i] as f64 * 1.0e6) as u64);
        i += 1;
    }
    print_bench(name, "base-x16-u4", rows * rep.cols, orig,
                q4_rep_bytes(0, rep), &mut t_base, cs);
    print_bench(name, q4_label(id), rows * rep.cols, orig,
                q4_rep_bytes(id, rep), &mut t_var, cs);
    sort_u64(&mut ratios);
    println!("paired {} variant={} ratio_best_round={:.4} ratio_median_round={:.4} rounds={}",
             name, q4_label(id), ratios[ratios.len() - 1] as f64 / 1.0e6,
             ratios[ratios.len() / 2] as f64 / 1.0e6, rounds);
}

fn bench_pair_q6(name: &str, rep: &RepQ6, acts: &[Q8K],
                 actvec: &mut [i16], qs16: &[i16], id: usize, rounds: usize) {
    let rows = rep.rows;
    let mut out = vec![0.0f32; rows];
    let mut t_base: Vec<u64> = Vec::new();
    let mut t_var: Vec<u64> = Vec::new();
    let mut cs: f64 = 0.0;
    run_q6(0, rep, acts, actvec, qs16, &mut out);
    run_q6(id, rep, acts, actvec, qs16, &mut out);
    let mut r = 0;
    while r < rounds {
        if r % 2 == 0 {
            let t = Instant::now();
            run_q6(0, rep, acts, actvec, qs16, &mut out);
            t_base.push(t.elapsed().as_nanos() as u64);
            cs += out[0] as f64;
            let t = Instant::now();
            run_q6(id, rep, acts, actvec, qs16, &mut out);
            t_var.push(t.elapsed().as_nanos() as u64);
            cs += out[0] as f64;
        } else {
            let t = Instant::now();
            run_q6(id, rep, acts, actvec, qs16, &mut out);
            t_var.push(t.elapsed().as_nanos() as u64);
            cs += out[0] as f64;
            let t = Instant::now();
            run_q6(0, rep, acts, actvec, qs16, &mut out);
            t_base.push(t.elapsed().as_nanos() as u64);
            cs += out[0] as f64;
        }
        r += 1;
    }
    let orig = rows * (rep.cols / 256) * 210;
    let repb = rep.c.len() + rep.scales.len() + rep.d.len() * 4;
    let mut ratios: Vec<u64> = Vec::new();
    let mut i = 0;
    while i < rounds {
        ratios.push((t_base[i] as f64 / t_var[i] as f64 * 1.0e6) as u64);
        i += 1;
    }
    print_bench(name, "base-2acci", rows * rep.cols, orig, repb,
                &mut t_base, cs);
    print_bench(name, q6_label(id), rows * rep.cols, orig, repb,
                &mut t_var, cs);
    sort_u64(&mut ratios);
    println!("paired {} variant={} ratio_best_round={:.4} ratio_median_round={:.4} rounds={}",
             name, q6_label(id), ratios[ratios.len() - 1] as f64 / 1.0e6,
             ratios[ratios.len() / 2] as f64 / 1.0e6, rounds);
}

/// Stream: 28 attn_q tensors, base vs variant paired. pb ids 3/4
/// rebuild actvec per matvec (per-layer worst case, no q/k/v sharing).
fn bench_stream_q4(reps: &Vec<RepQ4Nib64>, metas: &Vec<Meta16>,
                   acts: &[Q8K], actvec: &mut [i16], qs16: &[i16], id: usize,
                   rounds: usize) {
    let rows = reps[0].rows;
    let cols = reps[0].cols;
    let mut out = vec![0.0f32; rows];
    let mut t_base: Vec<u64> = Vec::new();
    let mut t_var: Vec<u64> = Vec::new();
    let mut cs: f64 = 0.0;
    let mut r = 0;
    while r < rounds {
        let order_base_first = r % 2 == 0;
        let mut pass = 0;
        while pass < 2 {
            let vid = if (pass == 0) == order_base_first { 0 } else { id };
            let t = Instant::now();
            let mut l = 0;
            while l < reps.len() {
                run_q4(vid, &reps[l], &metas[l], acts, actvec, qs16, &mut out);
                l += 1;
            }
            let took = t.elapsed().as_nanos() as u64;
            if vid == 0 { t_base.push(took); } else { t_var.push(took); }
            cs += out[0] as f64;
            pass += 1;
        }
        r += 1;
    }
    let orig = reps.len() * rows * (cols / 256) * 144;
    let mut ratios: Vec<u64> = Vec::new();
    let mut i = 0;
    while i < rounds {
        ratios.push((t_base[i] as f64 / t_var[i] as f64 * 1.0e6) as u64);
        i += 1;
    }
    print_bench("stream28_attn_q", "base-x16-u4", reps.len() * rows * cols,
                orig, reps.len() * q4_rep_bytes(0, &reps[0]),
                &mut t_base, cs);
    print_bench("stream28_attn_q", q4_label(id), reps.len() * rows * cols,
                orig, reps.len() * q4_rep_bytes(id, &reps[0]),
                &mut t_var, cs);
    sort_u64(&mut ratios);
    println!("paired stream28_attn_q variant={} ratio_best_round={:.4} ratio_median_round={:.4} rounds={}",
             q4_label(id), ratios[ratios.len() - 1] as f64 / 1.0e6,
             ratios[ratios.len() / 2] as f64 / 1.0e6, rounds);
}

fn bench_build_actvec(cols: usize, acts: &[Q8K], actvec: &mut [i16]) {
    let mut times: Vec<u64> = Vec::new();
    let mut r = 0;
    while r < 200 {
        let t = Instant::now();
        build_actvec(acts, actvec);
        times.push(t.elapsed().as_nanos() as u64);
        r += 1;
    }
    sort_u64(&mut times);
    println!("build_actvec cols={} bytes={} best_ns={} median_ns={} checksum={}",
             cols, actvec.len() * 2, times[0], times[times.len() / 2],
             actvec[123] as i32);
}

fn check_q4_tensor(name: &str, data: &[u8], rows: usize, cols: usize,
                   acts: &[Q8K], actvec: &mut [i16], qs16: &[i16]) -> (RepQ4Nib64, Meta16) {
    let rep = convert_q4_nib64(data, rows, cols);
    let meta = make_meta16(&rep);
    build_actvec(acts, actvec);
    let mut reference = vec![0.0f32; rows];
    let mut out = vec![0.0f32; rows];
    run_q4(0, &rep, &meta, acts, actvec, qs16, &mut reference);
    // scalar oracle, all rows
    let mut bad: usize = 0;
    let mut row = 0;
    while row < rows {
        let s = q4k_row_int(data, row, cols, acts, false);
        if s.to_bits() != reference[row].to_bits() { bad += 1; }
        row += 1;
    }
    println!("oracle {} variant=base-x16-u4 rows={} bad_bits={}",
             name, rows, bad);
    let mut id = 1;
    while id < 16 {
        build_actvec(acts, actvec);
        run_q4(id, &rep, &meta, acts, actvec, qs16, &mut out);
        compare(name, q4_label(id), &reference, &out);
        id += 1;
    }
    (rep, meta)
}

fn main() {
    let path = match std::env::args().nth(1) {
        Some(p) => p,
        None => {
            eprintln!("usage: perf_decode_next <file.gguf>");
            std::process::exit(2);
        }
    };
    let bytes = std::fs::read(&path).unwrap();
    let dir = parse_directory(&bytes).unwrap();
    println!("file len={} data_start={} tensors={}",
             bytes.len(), dir.data_start, dir.tensors.len());

    let acts1024 = make_acts(&make_x(1024));
    let acts3072 = make_acts(&make_x(3072));
    let mut actvec1024 = vec![0i16; 4 * 256 * 32];
    let mut actvec3072 = vec![0i16; 12 * 256 * 32];
    let mut qs161024 = vec![0i16; 4 * 256];
    let mut qs163072 = vec![0i16; 12 * 256];
    build_qs16(&acts1024, &mut qs161024);
    build_qs16(&acts3072, &mut qs163072);
    bench_build_actvec(1024, &acts1024, &mut actvec1024);
    bench_build_actvec(3072, &acts3072, &mut actvec3072);

    // attn_q 2048x1024 Q4 (task text said 1024x1024; real q is 2048 rows)
    {
        let t = find_tensor(&bytes, &dir, "blk.0.attn_q.weight").unwrap();
        let data = tensor_data(&bytes, &dir, t);
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        println!("tensor blk.0.attn_q.weight type={} dims={},{} bytes={}",
                 t.type_id, t.dims[0], t.dims[1], t.byte_size);
        let (rep, meta) = check_q4_tensor("attn_q", data, rows, cols,
                                          &acts1024, &mut actvec1024, &qs161024);
        build_actvec(&acts1024, &mut actvec1024);
        let mut id = 1;
        while id < 16 {
            bench_pair_q4("attn_q", &rep, &meta, &acts1024,
                          &mut actvec1024, &qs161024, id, 120);
            build_actvec(&acts1024, &mut actvec1024);
            id += 1;
        }
    }
    // ffn_gate 3072x1024 Q4
    {
        let t = find_tensor(&bytes, &dir, "blk.0.ffn_gate.weight").unwrap();
        let data = tensor_data(&bytes, &dir, t);
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        println!("tensor blk.0.ffn_gate.weight type={} dims={},{} bytes={}",
                 t.type_id, t.dims[0], t.dims[1], t.byte_size);
        let (rep, meta) = check_q4_tensor("ffn_gate", data, rows, cols,
                                          &acts1024, &mut actvec1024, &qs161024);
        build_actvec(&acts1024, &mut actvec1024);
        let mut id = 1;
        while id < 16 {
            bench_pair_q4("ffn_gate", &rep, &meta, &acts1024,
                          &mut actvec1024, &qs161024, id, 100);
            build_actvec(&acts1024, &mut actvec1024);
            id += 1;
        }
    }
    // stream 28x attn_q Q4
    {
        let mut reps: Vec<RepQ4Nib64> = Vec::new();
        let mut metas: Vec<Meta16> = Vec::new();
        let mut layer = 0;
        while layer < 28 {
            let name = format!("blk.{}.attn_q.weight", layer);
            let t = find_tensor(&bytes, &dir, &name).unwrap();
            let data = tensor_data(&bytes, &dir, t);
            let rep = convert_q4_nib64(data, 2048, 1024);
            metas.push(make_meta16(&rep));
            reps.push(rep);
            layer += 1;
        }
        build_actvec(&acts1024, &mut actvec1024);
        let mut id = 1;
        while id < 16 {
            bench_stream_q4(&reps, &metas, &acts1024, &mut actvec1024, &qs161024,
                            id, 25);
            build_actvec(&acts1024, &mut actvec1024);
            id += 1;
        }
    }
    // ffn_down blk0 1024x3072 Q6
    {
        let t = find_tensor(&bytes, &dir, "blk.0.ffn_down.weight").unwrap();
        let data = tensor_data(&bytes, &dir, t);
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        println!("tensor blk.0.ffn_down.weight type={} dims={},{} bytes={}",
                 t.type_id, t.dims[0], t.dims[1], t.byte_size);
        let rep = convert_q6(data, rows, cols, 32);
        build_actvec(&acts3072, &mut actvec3072);
        let mut reference = vec![0.0f32; rows];
        let mut out = vec![0.0f32; rows];
        run_q6(0, &rep, &acts3072, &mut actvec3072, &qs163072, &mut reference);
        let mut bad: usize = 0;
        let mut row = 0;
        while row < rows {
            let s = q6k_row_int(data, row, cols, &acts3072, false);
            if s.to_bits() != reference[row].to_bits() { bad += 1; }
            row += 1;
        }
        println!("oracle ffn_down variant=base-2acci rows={} bad_bits={}",
                 rows, bad);
        let mut id = 1;
        while id < 4 {
            build_actvec(&acts3072, &mut actvec3072);
            run_q6(id, &rep, &acts3072, &mut actvec3072, &qs163072, &mut out);
            compare("ffn_down", q6_label(id), &reference, &out);
            id += 1;
        }
        build_actvec(&acts3072, &mut actvec3072);
        bench_pair_q6("ffn_down", &rep, &acts3072, &mut actvec3072, &qs163072, 1, 100);
        build_actvec(&acts3072, &mut actvec3072);
        bench_pair_q6("ffn_down", &rep, &acts3072, &mut actvec3072, &qs163072, 2, 100);
        build_actvec(&acts3072, &mut actvec3072);
        bench_pair_q6("ffn_down", &rep, &acts3072, &mut actvec3072, &qs163072, 3, 100);
    }
    // logits token_embd 151936x1024 Q6 streaming
    {
        let t = find_tensor(&bytes, &dir, "token_embd.weight").unwrap();
        let data = tensor_data(&bytes, &dir, t);
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        println!("tensor token_embd.weight type={} dims={},{} bytes={}",
                 t.type_id, t.dims[0], t.dims[1], t.byte_size);
        let start = Instant::now();
        let rep = convert_q6(data, rows, cols, 32);
        println!("convert token_embd ms={:.3}",
                 start.elapsed().as_nanos() as f64 / 1.0e6);
        build_actvec(&acts1024, &mut actvec1024);
        let mut reference = vec![0.0f32; rows];
        let mut out = vec![0.0f32; rows];
        run_q6(0, &rep, &acts1024, &mut actvec1024, &qs161024, &mut reference);
        let mut bad: usize = 0;
        let mut sampled: usize = 0;
        let mut row = 0;
        while row < rows {
            let s = q6k_row_int(data, row, cols, &acts1024, false);
            if s.to_bits() != reference[row].to_bits() { bad += 1; }
            sampled += 1;
            row += 9973;
        }
        println!("oracle token_embd variant=base-2acci sampled_rows={} bad_bits={}",
                 sampled, bad);
        let mut id = 1;
        while id < 4 {
            build_actvec(&acts1024, &mut actvec1024);
            run_q6(id, &rep, &acts1024, &mut actvec1024, &qs161024, &mut out);
            compare("token_embd", q6_label(id), &reference, &out);
            id += 1;
        }
        build_actvec(&acts1024, &mut actvec1024);
        bench_pair_q6("token_embd", &rep, &acts1024, &mut actvec1024, &qs161024, 1, 15);
        build_actvec(&acts1024, &mut actvec1024);
        bench_pair_q6("token_embd", &rep, &acts1024, &mut actvec1024, &qs161024, 2, 15);
        build_actvec(&acts1024, &mut actvec1024);
        bench_pair_q6("token_embd", &rep, &acts1024, &mut actvec1024, &qs161024, 3, 15);
    }
    println!("DONE");
}
'''


def main():
    parts = ["\n// ---- perf-decode-next body (generated by gen_body.py) ----\n"]
    for name, mode, pb, meta16 in [
            ("q4_sm_2acci_u2", "2acci-u2", False, False),
            ("q4_sm_2acci_u4", "2acci-u4", False, False),
            ("q4_sm_pb_halves", "halves-u4", True, False),
            ("q4_sm_pb_2acci", "2acci-u2", True, False),
            ("q4_sm_u8", "u8", False, False),
            ("q4_sm_la", "la-u4", False, False),
            ("q4_sm_meta16", "halves-u4", False, True),
            ("q4_sm_meta16_u8", "meta16-u8", False, True),
            ("q4_sm_q16", "q16-u4", "q16", False)]:
        parts.append(q4_kernel(name, mode, pb, meta16))
    for name, sm, pb, meta16 in [
            ("matvec_2acci_u2", "q4_sm_2acci_u2", False, False),
            ("matvec_2acci_u4", "q4_sm_2acci_u4", False, False),
            ("matvec_pb_halves", "q4_sm_pb_halves", True, False),
            ("matvec_pb_2acci", "q4_sm_pb_2acci", True, False),
            ("matvec_u8", "q4_sm_u8", False, False),
            ("matvec_la", "q4_sm_la", False, False),
            ("matvec_meta16", "q4_sm_meta16", False, True),
            ("matvec_meta16_u8", "q4_sm_meta16_u8", False, True),
            ("matvec_q16", "q4_sm_q16", "q16", False),
            ("matvec_slice", "q4_sm_slice", False, False),
            ("matvec_i32acc", "q4_sm_i32acc", False, False),
            ("matvec_slice_u8", "q4_sm_slice_u8", False, False),
            ("matvec_slice_meta16_u8", "q4_sm_slice_meta16_u8", False, True)]:
        parts.append(q4_matvec(name, sm, pb, meta16))
    parts.append(Q6_PB)
    parts.append(SLICE_I32)
    parts.append(slice_kernel("q4_sm_slice_u8", 8, False))
    parts.append(slice_kernel("q4_sm_slice_meta16_u8", 8, True))
    parts.append(HARNESS)
    (HERE / "body.rt").write_text("".join(parts))
    print(f"body.rt: {''.join(parts).count(chr(10))} lines")


if __name__ == "__main__":
    main()
