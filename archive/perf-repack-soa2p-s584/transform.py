#!/usr/bin/env python3
"""s584: decode2 + soa2p schedule (s483) in q4/q6 decode kernels.

Raw per-j sums over the whole u/c chunk first (named vars),
then meta pass j-ascending. Inner k-loops identical to
decode2 (Q4 slice-hoist/u8, Q6 slice-hoist/u4); layouts,
converters and per-accumulator order unchanged, bit-exact
by construction. Source: ../engine-v19-kvauto-decode2/.
"""
import os, re
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto-decode2", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")

def q4_kernel():
    L = []
    L.append("/// s584 soa2p (s483): raw per-j even/odd sums over the")
    L.append("/// whole u chunk first, scales/mins after, j-ascending;")
    L.append("/// same layout/converter/order as decode2, bit-identical.")
    L.append("fn q4_sm_nib64(rep: &RepQ4Nib64, rg: usize, b: usize, act: &Q8K)")
    L.append("    -> (Simd<i32, 32>, Simd<i32, 32>, Simd<i32, 32>, Simd<i32, 32>) {")
    L.append("    let u_base = (rg * rep.blocks + b) * 256 * 32;")
    L.append("    let u = &rep.u[u_base..u_base + 256 * 32];")
    # pass 1: raw sums, no meta reads
    for j in range(8):
        for v in ("ae", "be", "ao", "bo"):
            L.append(f"    let mut {v}{j} = Simd::<i16, 32>::splat(0);")
        for half, (ae, ao) in enumerate((("ae", "ao"), ("be", "bo"))):
            lo = half * 16
            L.append(f"    let mut k = {lo};")
            L.append(f"    while k < {lo + 16} {{")
            for t in range(8):
                L.append(f"        let v{t} = Simd::<u8, 32>::from_slice(&u[({j} * 32 + k + {t}) * 32..({j} * 32 + k + {t}) * 32 + 32]).cast::<i16>();")
                L.append(f"        let q{t} = Simd::splat(act.qs[{j} * 32 + k + {t}] as i16);")
                L.append(f"        {ae}{j} += (v{t} & Simd::splat(0x0f)) * q{t};")
                L.append(f"        {ao}{j} += (v{t} >> Simd::splat(4)) * q{t};")
            L.append("        k += 8;")
            L.append("    }")
        L.append(f"    let raw_e{j} = ae{j}.cast::<i32>() + be{j}.cast::<i32>();")
        L.append(f"    let raw_o{j} = ao{j}.cast::<i32>() + bo{j}.cast::<i32>();")
    # pass 2: meta sequentially, j ascending
    L.append("    let meta_base = (rg * rep.blocks + b) * 8 * 64;")
    L.append("    let scales = &rep.scales[meta_base..meta_base + 8 * 64];")
    L.append("    let mins = &rep.mins[meta_base..meta_base + 8 * 64];")
    for v in ("s_e", "m_e", "s_o", "m_o"):
        L.append(f"    let mut {v} = Simd::<i32, 32>::splat(0);")
    for j in range(8):
        moff = j * 64
        L.append(f"    let scale_e = Simd::<u8, 32>::from_slice(&scales[{moff}..{moff} + 32]).cast::<i16>().cast::<i32>();")
        L.append(f"    let scale_o = Simd::<u8, 32>::from_slice(&scales[{moff} + 32..{moff} + 64]).cast::<i16>().cast::<i32>();")
        L.append(f"    let mn_e = Simd::<u8, 32>::from_slice(&mins[{moff}..{moff} + 32]).cast::<i16>().cast::<i32>();")
        L.append(f"    let mn_o = Simd::<u8, 32>::from_slice(&mins[{moff} + 32..{moff} + 64]).cast::<i16>().cast::<i32>();")
        L.append(f"    let bs = Simd::splat(act.bsums[{2*j}] as i32 + act.bsums[{2*j+1}] as i32);")
        L.append(f"    s_e += raw_e{j} * scale_e;")
        L.append(f"    s_o += raw_o{j} * scale_o;")
        L.append("    m_e += mn_e * bs;")
        L.append("    m_o += mn_o * bs;")
    L.append("    (s_e, m_e, s_o, m_o)")
    L.append("}")
    return "\n".join(L) + "\n"

def q6_kernel():
    L = []
    L.append("/// s584 soa2p (s483): raw per-j sums over the whole c")
    L.append("/// chunk first, scales after, j-ascending; same layout/")
    L.append("/// converter/order as decode2, bit-identical T.")
    L.append("fn q6_t_r32(rep: &RepQ6, rg: usize, b: usize, act: &Q8K) -> Simd<i32, 32> {")
    L.append("    let c_base = (rg * rep.blocks + b) * 256 * 32;")
    L.append("    let c = &rep.c[c_base..c_base + 256 * 32];")
    for j in range(16):
        L.append(f"    let mut aa{j} = Simd::<i16, 32>::splat(0);")
        L.append(f"    let mut ab{j} = Simd::<i16, 32>::splat(0);")
        L.append("    let mut k = 0;")
        L.append("    while k < 16 {")
        for t in range(4):
            acc = f"aa{j}" if t % 2 == 0 else f"ab{j}"
            L.append(f"        {acc} += Simd::<i8, 32>::from_slice(&c[({j} * 16 + k + {t}) * 32..({j} * 16 + k + {t}) * 32 + 32]).cast::<i16>() * Simd::splat(act.qs[{j} * 16 + k + {t}] as i16);")
        L.append("        k += 4;")
        L.append("    }")
        L.append(f"    let raw{j} = aa{j}.cast::<i32>() + ab{j}.cast::<i32>();")
    L.append("    let meta_base = (rg * rep.blocks + b) * 16 * 32;")
    L.append("    let scales = &rep.scales[meta_base..meta_base + 16 * 32];")
    L.append("    let mut t_acc = Simd::<i32, 32>::splat(0);")
    for j in range(16):
        L.append(f"    t_acc += raw{j} * Simd::<i8, 32>::from_slice(&scales[{j} * 32..{j} * 32 + 32]).cast::<i16>().cast::<i32>();")
    L.append("    t_acc")
    L.append("}")
    return "\n".join(L) + "\n"

def main():
    src = open(SRC).read()
    src, n = re.subn(r"/// s413 slice-hoist.*?^}\n(?=\nfn matvec_nib64_q4)",
                     lambda m: q4_kernel(), src, flags=re.S | re.M)
    assert n == 1, ("q4 anchor", n)
    src, n = re.subn(r"/// s414 slice-hoist.*?^}\n(?=\nfn matvec_r32_q6)",
                     lambda m: q6_kernel(), src, flags=re.S | re.M)
    assert n == 1, ("q6 anchor", n)
    open(OUT, "w").write(src)
    print("wrote", OUT, len(src))

if __name__ == "__main__":
    main()
