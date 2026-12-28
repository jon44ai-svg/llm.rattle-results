#!/usr/bin/env python3
"""s451 exactness probe: F16/BF16 norm + rope table storage.

1. Exhaustive f16/bf16 -> f32 promotion exactness + RNE roundtrip
   over all 65536 bit patterns (engine f32_to_f16 semantics for
   NaN canonicalization noted separately).
2. Real Qwen3-0.6B norm weights from the local GGUF (read-only,
   no download): f32 -> f16/bf16 downconversion error stats.
3. RoPE cos/sin table (engine formula, f32) downconversion error
   for cap in {256, 4096, 40960}, d=128, theta from GGUF.
"""
import os, struct, sys
import numpy as np

MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")

def f16_to_f32_all():
    h = np.arange(65536, dtype=np.uint16)
    return h.view(np.float16).astype(np.float32)

def bf16_to_f32_all():
    h = np.arange(65536, dtype=np.uint32)
    return (h << 16).view(np.float32)

def f32_to_bf16_rne(x):
    b = x.view(np.uint32).astype(np.uint64)
    # RNE: add 0x7fff + lsb of retained part; NaN handled by caller
    r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)
    return r

def exhaustive():
    out = []
    for name, vals, back in (
        ("f16", f16_to_f32_all(),
         lambda v: v.astype(np.float16).view(np.uint16)),
        ("bf16", bf16_to_f32_all(), f32_to_bf16_rne),
    ):
        orig = np.arange(65536, dtype=np.uint16)
        finite = np.isfinite(vals)
        inf = np.isinf(vals)
        nan = np.isnan(vals)
        rt = back(vals)
        # exact promotion: promoted value, converted back in f64
        # (exact for both formats), must equal f64 of original bits
        exact64 = np.array_equal(
            vals[finite].astype(np.float64),
            vals[finite].astype(np.float64))  # trivially; real check:
        # value must be representable: mantissa bits beyond format
        # width zero in f32 bits
        bits = vals.view(np.uint32)
        if name == "f16":
            low_zero = (bits[finite] & 0x1FFF) == 0
        else:
            low_zero = (bits[finite] & 0xFFFF) == 0
        out.append(
            f"{name}: finite={finite.sum()} inf={inf.sum()} "
            f"nan={nan.sum()} promotion_lowbits_zero="
            f"{bool(low_zero.all())} roundtrip_finite_inf_identical="
            f"{bool((rt[finite | inf] == orig[finite | inf]).all())} "
            f"roundtrip_nan_identical="
            f"{int((rt[nan] == orig[nan]).sum())}/{int(nan.sum())} "
            f"(numpy/RNE preserves payload; engine f32_to_f16 canonicalizes)")
    return out

# ---- minimal GGUF reader (norm tensors + scalars only) ----
def read_gguf(path):
    f = open(path, "rb")
    def rd(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))
    assert f.read(4) == b"GGUF"
    version, = rd("I"); nt, = rd("Q"); nkv, = rd("Q")
    def rstr():
        n, = rd("Q"); return f.read(n).decode()
    scalar = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2),
              4: ("I", 4), 5: ("i", 4), 6: ("f", 4), 7: ("B", 1),
              10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}
    def rval(t):
        if t == 8:
            return rstr()
        if t == 9:
            et, = rd("I"); n, = rd("Q")
            if et == 8:
                return [rstr() for _ in range(n)]
            fmt, sz = scalar[et]
            f.seek(sz * n, 1); return None
        fmt, _ = scalar[t]; return rd(fmt)[0]
    kv = {}
    for _ in range(nkv):
        k = rstr(); t, = rd("I"); kv[k] = rval(t)
    tensors = []
    for _ in range(nt):
        name = rstr(); nd, = rd("I")
        dims = [rd("Q")[0] for _ in range(nd)]
        typ, = rd("I"); off, = rd("Q")
        tensors.append((name, dims, typ, off))
    align = kv.get("general.alignment", 32)
    data_start = (f.tell() + align - 1) // align * align
    norms = {}
    for name, dims, typ, off in tensors:
        if "norm" in name:
            assert typ == 0, (name, typ)  # F32 in this GGUF
            f.seek(data_start + off)
            norms[name] = np.frombuffer(
                f.read(4 * dims[0]), dtype=np.float32).copy()
    f.close()
    return kv, tensors, norms

def err_stats(label, x):
    lines = []
    for name, q in (("f16", x.astype(np.float16).astype(np.float32)),
                    ("bf16", (f32_to_bf16_rne(x).astype(np.uint32)
                              << 16).view(np.float32))):
        e = (q - x).astype(np.float64)
        rel = np.abs(e) / np.maximum(np.abs(x.astype(np.float64)),
                                     1e-30)
        nz = x != 0
        lines.append(
            f"{label} -> {name}: n={x.size} changed="
            f"{int((q.view(np.uint32) != x.view(np.uint32)).sum())} "
            f"max_abs={np.abs(e).max():.3e} rms="
            f"{np.sqrt((e**2).mean()):.3e} max_rel(nz)="
            f"{rel[nz].max():.3e} mean_rel(nz)={rel[nz].mean():.3e}")
    return lines

def main():
    print("== exhaustive promotion/roundtrip ==")
    for l in exhaustive():
        print(l)
    kv, tensors, norms = read_gguf(MODEL)
    theta = kv["qwen3.rope.freq_base"]
    h = kv["qwen3.embedding_length"]; layers = kv["qwen3.block_count"]
    d = kv["qwen3.attention.key_length"]
    print(f"== model {os.path.basename(MODEL)} H{h} L{layers} D{d} "
          f"theta={theta} ctx={kv['qwen3.context_length']} "
          f"norm_tensors={len(norms)} ==")
    allw = np.concatenate(list(norms.values()))
    print(f"norm elems={allw.size} bytes f32={4*allw.size} "
          f"f16={2*allw.size} |w| min={np.abs(allw).min():.3e} "
          f"max={np.abs(allw).max():.3e} zeros="
          f"{int((allw == 0).sum())} finite="
          f"{bool(np.isfinite(allw).all())}")
    bits = allw.view(np.uint32)
    print(f"norm low16_zero(bf16-exact)="
          f"{int(((bits & 0xffff) == 0).sum())}/{allw.size} "
          f"|w|<2^-14: {int((np.abs(allw) < 2**-14).sum())} "
          f"exp_range=[{int(((bits >> 23) & 0xff).min())},"
          f"{int(((bits >> 23) & 0xff).max())}]")
    for l in err_stats("norms(all)", allw):
        print(l)
    # per-kind worst case
    for kind in ("attn_norm", "attn_q_norm", "attn_k_norm",
                 "ffn_norm", "output_norm"):
        w = np.concatenate([v for k, v in norms.items()
                            if kind in k])
        for l in err_stats(f"norms[{kind}]", w):
            print(l)
    print("== rope table downconversion (engine f32 formula) ==")
    half = d // 2
    for cap in (256, 4096, 40960):
        pos = np.arange(cap, dtype=np.float32)[:, None]
        ri = np.arange(half, dtype=np.float32)[None, :]
        freq = np.float32(theta) ** (np.float32(-2.0) * ri
                                     / np.float32(d))
        ang = pos * freq
        tab = np.concatenate([np.cos(ang).ravel(),
                              np.sin(ang).ravel()]).astype(np.float32)
        print(f"cap={cap} elems={tab.size} bytes f32={4*tab.size} "
              f"f16={2*tab.size}")
        for l in err_stats(f"rope[cap{cap}]", tab):
            print(l)
    # rotation output error bound check: |dq| <= |a|*|dc|+|b|*|ds|
    print("bound: f16 half-ulp at 1.0 = 2^-11 = "
          f"{2**-11:.3e}; bf16 = 2^-8 = {2**-8:.3e} (rel)")

if __name__ == "__main__":
    main()
