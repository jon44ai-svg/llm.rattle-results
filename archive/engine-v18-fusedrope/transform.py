#!/usr/bin/env python3
"""engine-v18-fusedrope = engine-v17 + fused QK-norm+RoPE+KV append
(s146). Anchor-asserted.

v17 per layer/token (prefill chunk + decode alike) ran four
in-place passes plus a KV copy:
  head_norm_fast(q); head_norm_fast(k);
  rope_table_inplace(q); rope_table_inplace(k);
  kcache[..] = k[..]; vcache[..] = v[..]   (decode: scalar copy)

Fused qk_norm_rope_kv (d==128; other d falls back to the exact
v17 sequence):
  Q head: scalar ss in the same order, same inv; then one SIMD
    pass computing an = a*w_a*inv, bn = b*w_b*inv (same mul
    association as scalar v*w[i]*inv, per-lane f32) and storing
    the RoPE pair an*cv-bn*sv / bn*cv+an*sv in place. Removes
    the norm write + RoPE re-read of q.
  K head: same, but RoPE output stores directly into
    kcache[((li*nkv+j)*cap+pos)*d ..] (k buffer is never read
    after append in either path; attention reads kcache), and
    v is SIMD-copied to vcache in the same chunk loop (decode
    copy was scalar in v17). Removes k norm write, RoPE re-read,
    k RoPE write, KV-append re-read.
No arithmetic changes, no FMA (mul_add asserted absent);
bit-identical by construction, gated on gen_sha 6f9867799d6f
(pp128 gen128, both prefill modes) + Paris QA + --attn w
checksum. profile2 ceiling: qk_norm_rope_kv 1.62% of prefill;
head_norm+rope 0.33% + kv_write 0.68% of decode [VM t1] -- the
fusion removes passes, not the arithmetic or compulsory KV
writes, so expect well under those ceilings.
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V17 = os.path.join(HERE, "..", "engine-v17", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")


def sub1(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new, 1)


FUSED_FN = '''/// Fused QK-norm + RoPE + KV append (s146, d==128): per head,
/// scalar ss/inv exactly as head_norm_fast, then one SIMD pass
/// an=a*w_a*inv / bn=b*w_b*inv (same association, per-lane f32)
/// storing RoPE an*cv-bn*sv / bn*cv+an*sv. Q in place; K RoPE
/// output goes straight to kcache (k never read after append),
/// v SIMD-copied to vcache in the same loop. d!=128 falls back
/// to the exact v17 sequence. Bit-identical; no FMA.
fn qk_norm_rope_kv(q: &mut [f32], k: &mut [f32], v: &[f32],
                   q_norm: &[f32], k_norm: &[f32],
                   cos: &[f32], sin: &[f32], pos: usize,
                   nq: usize, nkv: usize, d: usize, eps: f32,
                   kcache: &mut [f32], vcache: &mut [f32],
                   li: usize, cap: usize) {
    if d != 128 {
        head_norm_fast(q, q_norm, nq, d, eps);
        head_norm_fast(k, k_norm, nkv, d, eps);
        rope_table_inplace(q, cos, sin, pos, nq, d);
        rope_table_inplace(k, cos, sin, pos, nkv, d); // v NOT roped
        let mut j = 0;
        while j < nkv {
            let base = ((li * nkv + j) * cap + pos) * d;
            let mut i = 0;
            while i < d {
                kcache[base + i] = k[j * d + i];
                vcache[base + i] = v[j * d + i];
                i += 1;
            }
            j += 1;
        }
        return;
    }
    let half = 64usize;
    let mut j = 0;
    while j < nq {
        let base = j * d;
        let mut ss = 0.0f32;
        let mut i = 0;
        while i < d {
            ss += q[base + i] * q[base + i];
            i += 1;
        }
        let inv = Simd::<f32, 16>::splat(
            1.0 / (ss / (d as f32) + eps).sqrt());
        let mut c = 0;
        while c < half {
            let a = Simd::<f32, 16>::from_slice(&q[base + c..base + c + 16]);
            let b = Simd::<f32, 16>::from_slice(
                &q[base + half + c..base + half + c + 16]);
            let an = a * Simd::<f32, 16>::from_slice(&q_norm[c..c + 16]) * inv;
            let bn = b * Simd::<f32, 16>::from_slice(
                &q_norm[half + c..half + c + 16]) * inv;
            let cv = Simd::<f32, 16>::from_slice(
                &cos[pos * half + c..pos * half + c + 16]);
            let sv = Simd::<f32, 16>::from_slice(
                &sin[pos * half + c..pos * half + c + 16]);
            (an * cv - bn * sv).copy_to_slice(&mut q[base + c..base + c + 16]);
            (bn * cv + an * sv).copy_to_slice(
                &mut q[base + half + c..base + half + c + 16]);
            c += 16;
        }
        j += 1;
    }
    j = 0;
    while j < nkv {
        let base = j * d;
        let kvbase = ((li * nkv + j) * cap + pos) * d;
        let mut ss = 0.0f32;
        let mut i = 0;
        while i < d {
            ss += k[base + i] * k[base + i];
            i += 1;
        }
        let inv = Simd::<f32, 16>::splat(
            1.0 / (ss / (d as f32) + eps).sqrt());
        let mut c = 0;
        while c < half {
            let a = Simd::<f32, 16>::from_slice(&k[base + c..base + c + 16]);
            let b = Simd::<f32, 16>::from_slice(
                &k[base + half + c..base + half + c + 16]);
            let an = a * Simd::<f32, 16>::from_slice(&k_norm[c..c + 16]) * inv;
            let bn = b * Simd::<f32, 16>::from_slice(
                &k_norm[half + c..half + c + 16]) * inv;
            let cv = Simd::<f32, 16>::from_slice(
                &cos[pos * half + c..pos * half + c + 16]);
            let sv = Simd::<f32, 16>::from_slice(
                &sin[pos * half + c..pos * half + c + 16]);
            (an * cv - bn * sv).copy_to_slice(
                &mut kcache[kvbase + c..kvbase + c + 16]);
            (bn * cv + an * sv).copy_to_slice(
                &mut kcache[kvbase + half + c..kvbase + half + c + 16]);
            Simd::<f32, 16>::from_slice(&v[base + c..base + c + 16])
                .copy_to_slice(&mut vcache[kvbase + c..kvbase + c + 16]);
            Simd::<f32, 16>::from_slice(
                &v[base + half + c..base + half + c + 16])
                .copy_to_slice(
                    &mut vcache[kvbase + half + c..kvbase + half + c + 16]);
            c += 16;
        }
        j += 1;
    }
}

'''


def main():
    src = open(V17).read()
    v17_lines = len(src.splitlines())
    v17_sha = hashlib.sha256(src.encode()).hexdigest()
    assert "mul_add" not in src
    assert "qk_norm_rope_kv" not in src

    anchor = "// ---------- engine-v5 decode non-matvec kernels (from engine-v3) ----------"
    src = sub1(src, anchor, FUSED_FN + anchor, "insert qk_norm_rope_kv")
    assert src.count("fn qk_norm_rope_kv(") == 1

    # Prefill chunk call site: 4 passes + KV copy loop -> fused.
    src = sub1(src, """                    head_norm_fast(&mut q_c[t * nq * d..(t + 1) * nq * d],
                                   &lw.q_norm, nq, d, cfg.eps);
                    head_norm_fast(&mut k_c[t * nkv * d..(t + 1) * nkv * d],
                                   &lw.k_norm, nkv, d, cfg.eps);
                    rope_table_inplace(&mut q_c[t * nq * d..(t + 1) * nq * d],
                                       &rope_cos, &rope_sin, pos_t, nq, d);
                    rope_table_inplace(&mut k_c[t * nkv * d..(t + 1) * nkv * d],
                                       &rope_cos, &rope_sin, pos_t, nkv, d); // v NOT roped
                    let mut j = 0;
                    while j < nkv {
                        let base = ((li * nkv + j) * cap + pos_t) * d;
                        if d == 128 {
                            let kb_c = t * nkv * d + j * d;
                            let mut c = 0;
                            while c < 128 {
                                Simd::<f32, 16>::from_slice(
                                    &k_c[kb_c + c..kb_c + c + 16])
                                    .copy_to_slice(
                                        &mut kcache[base + c..base + c + 16]);
                                Simd::<f32, 16>::from_slice(
                                    &v_c[kb_c + c..kb_c + c + 16])
                                    .copy_to_slice(
                                        &mut vcache[base + c..base + c + 16]);
                                c += 16;
                            }
                        } else {
                            let mut i = 0;
                            while i < d {
                                kcache[base + i] = k_c[t * nkv * d + j * d + i];
                                vcache[base + i] = v_c[t * nkv * d + j * d + i];
                                i += 1;
                            }
                        }
                        j += 1;
                    }
""", """                    qk_norm_rope_kv(
                        &mut q_c[t * nq * d..(t + 1) * nq * d],
                        &mut k_c[t * nkv * d..(t + 1) * nkv * d],
                        &v_c[t * nkv * d..(t + 1) * nkv * d],
                        &lw.q_norm, &lw.k_norm, &rope_cos, &rope_sin,
                        pos_t, nq, nkv, d, cfg.eps,
                        &mut kcache, &mut vcache, li, cap);
""", "prefill fused call site")

    # Decode call site: 4 passes + scalar KV copy -> fused.
    src = sub1(src, """            head_norm_fast(&mut q, &lw.q_norm, nq, d, cfg.eps);
            head_norm_fast(&mut k, &lw.k_norm, nkv, d, cfg.eps);
            rope_table_inplace(&mut q, &rope_cos, &rope_sin, pos, nq, d);
            rope_table_inplace(&mut k, &rope_cos, &rope_sin, pos, nkv, d); // v NOT roped

            let mut j = 0;
            while j < nkv {
                let base = ((li * nkv + j) * cap + pos) * d;
                let mut i = 0;
                while i < d {
                    kcache[base + i] = k[j * d + i];
                    vcache[base + i] = v[j * d + i];
                    i += 1;
                }
                j += 1;
            }
""", """            qk_norm_rope_kv(&mut q, &mut k, &v,
                            &lw.q_norm, &lw.k_norm,
                            &rope_cos, &rope_sin, pos,
                            nq, nkv, d, cfg.eps,
                            &mut kcache, &mut vcache, li, cap);
            let mut j = 0; // scalar-attn fallback below reuses j
""", "decode fused call site")
    assert src.count("qk_norm_rope_kv(") == 3  # def + 2 call sites
    # Old passes survive only as defs + d!=128 fallback inside fused fn.
    assert src.count("head_norm_fast(") == 3, src.count("head_norm_fast(")
    assert src.count("rope_table_inplace(") == 3

    # Labelling only.
    src = sub1(src, """// Engine-v17: engine-v15 + decode attention GQA""",
               """// Engine-v18-fusedrope: engine-v17 + fused QK-norm +
// RoPE + KV append (qk_norm_rope_kv, d==128; K RoPE output
// straight to kcache, SIMD V append; bit-identical, no FMA).
// Base: Engine-v17: engine-v15 + decode attention GQA""",
               "header v18")
    src = sub1(src, 'eprintln!("usage: engine_v17 <file.gguf>',
               'eprintln!("usage: engine_v18_fusedrope <file.gguf>', "usage v18")
    src = sub1(src, 'println!("v17 attn={} debug={} chunk={} rope_table_bytes={}",',
               'println!("v18 attn={} debug={} chunk={} rope_table_bytes={}",',
               "banner v18")
    assert "mul_add" not in src

    with open(OUT, "w") as f:
        f.write(src)
    print(f"engine.rt written: {len(src.splitlines())} lines (v17 {v17_lines})")
    print(f"v17 sha256={v17_sha}")
    print(f"v18 sha256={hashlib.sha256(src.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
