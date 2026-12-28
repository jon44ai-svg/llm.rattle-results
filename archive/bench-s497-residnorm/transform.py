#!/usr/bin/env python3
"""s497: shipped engine-v19-kvauto + decode residual+norm fusion.
fscal: scalar x+=proj inside norm ss pass. fsimd: 16-wide SIMD
x+=proj per block, scalar ss over block (exact ss order). Down
residual deferred into next layer attn_norm / output_norm.
Anchor-asserted; norm body otherwise shipped code."""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto", "engine.rt")
src = open(SRC).read()

FN_ANCHOR = """}

/// Decode attention, d==128, group==2 (v17 pair_fused):
/// attn_prefill_pair adapted to a single token"""
assert src.count(FN_ANCHOR) == 1

TAIL = """    guard_finite(ss, "rmsnorm_quant_fused_resid ss");
    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    if n % 256 != 0 {
        i = 0;
        while i < n {
            y[i] = x[i] * w[i] * inv;
            i += 1;
        }
        return;
    }
    assert!(acts.len() >= n / 256);
    let mut b = 0;
    while b < n / 256 {
        i = 0;
        while i < 256 {
            y[b * 256 + i] = x[b * 256 + i] * w[b * 256 + i] * inv;
            i += 1;
        }
        let t = Instant::now();
        quantize_block(&y[b * 256..(b + 1) * 256], &mut acts[b]);
        stats.ns += t.elapsed().as_nanos();
        b += 1;
    }
    stats.calls += 1;
    stats.blocks += n / 256;
}

"""
HEAD = """/// s497 fused residual + RMSNorm + Q8_K quantize (decode):
/// x[i] += proj[i] fused into the ss pass (same add, ss same
/// ascending order), then shipped rmsnorm_quant_fused body.
fn rmsnorm_quant_fused_resid(x: &mut [f32], proj: &[f32],
                             w: &[f32], y: &mut [f32], n: usize,
                             eps: f32, acts: &mut [Q8K],
                             stats: &mut QuantStats) {
"""
FSCAL_SS = """    let mut ss = 0.0f32;
    let mut i = 0;
    while i < n {
        x[i] += proj[i];
        ss += x[i] * x[i];
        i += 1;
    }
"""
FSIMD_SS = """    let mut ss = 0.0f32;
    let mut i = 0;
    let n16 = n - n % 16;
    while i < n16 {
        (Simd::<f32, 16>::from_slice(&x[i..i + 16])
            + Simd::<f32, 16>::from_slice(&proj[i..i + 16]))
            .copy_to_slice(&mut x[i..i + 16]);
        let mut j = 0;
        while j < 16 {
            ss += x[i + j] * x[i + j];
            j += 1;
        }
        i += 16;
    }
    while i < n {
        x[i] += proj[i];
        ss += x[i] * x[i];
        i += 1;
    }
"""

REPL = [
# A: layer-top attn_norm consumes deferred down residual (li>0)
("""            let lw = &layers[li];
            rmsnorm_quant_fused(&x, &lw.attn_norm, &mut hn, h, cfg.eps,
                                &mut acts, &mut qstats);""",
 """            let lw = &layers[li];
            if li == 0 {
                rmsnorm_quant_fused(&x, &lw.attn_norm, &mut hn, h,
                                    cfg.eps, &mut acts, &mut qstats);
            } else {
                // s497: proj = prev layer down out, residual deferred
                rmsnorm_quant_fused_resid(&mut x, &proj, &lw.attn_norm,
                                          &mut hn, h, cfg.eps,
                                          &mut acts, &mut qstats);
            }"""),
# B: wo residual fused into ffn_norm
("""            matvec_rep(&store, &fb, lw.wo, &attn, &mut proj, &mut acts, &mut qstats);
            let mut i = 0;
            while i < h {
                x[i] += proj[i];
                i += 1;
            }

            rmsnorm_quant_fused(&x, &lw.ffn_norm, &mut hn, h, cfg.eps,
                                &mut acts, &mut qstats);""",
 """            matvec_rep(&store, &fb, lw.wo, &attn, &mut proj, &mut acts, &mut qstats);
            let mut i = 0;
            rmsnorm_quant_fused_resid(&mut x, &proj, &lw.ffn_norm,
                                      &mut hn, h, cfg.eps,
                                      &mut acts, &mut qstats);"""),
# C: down residual deferred (consumed at A next layer / D output)
("""            matvec_rep(&store, &fb, lw.wdown, &act, &mut proj, &mut acts, &mut qstats);
            i = 0;
            while i < h {
                x[i] += proj[i];
                i += 1;
            }
            li += 1;""",
 """            matvec_rep(&store, &fb, lw.wdown, &act, &mut proj, &mut acts, &mut qstats);
            // s497: x += proj deferred into next norm's ss pass
            li += 1;"""),
# D: output_norm consumes deferred residual; !need_logits plain add
("""        let need_logits = score || pos + 1 >= prompt.len();
        let mut best = 0usize;
        if need_logits {
            rmsnorm_quant_fused(&x, &output_norm, &mut hn, h, cfg.eps,
                                &mut acts, &mut qstats);""",
 """        let need_logits = score || pos + 1 >= prompt.len();
        if !need_logits && cfg.layers > 0 {
            let mut i = 0;
            while i < h {
                x[i] += proj[i];
                i += 1;
            }
        }
        let mut best = 0usize;
        if need_logits {
            if cfg.layers > 0 {
                rmsnorm_quant_fused_resid(&mut x, &proj, &output_norm,
                                          &mut hn, h, cfg.eps,
                                          &mut acts, &mut qstats);
            } else {
                rmsnorm_quant_fused(&x, &output_norm, &mut hn, h,
                                    cfg.eps, &mut acts, &mut qstats);
            }"""),
]
for old, _ in REPL:
    assert src.count(old) == 1, f"anchor count {src.count(old)}: {old[:70]!r}"

for arm, ss in (("fscal", FSCAL_SS), ("fsimd", FSIMD_SS)):
    out = src.replace(FN_ANCHOR, "}\n\n" + HEAD + ss + TAIL
                      + FN_ANCHOR[3:])
    for old, new in REPL:
        out = out.replace(old, new)
    assert out.count("rmsnorm_quant_fused_resid") == 5  # fn+guard+3 sites
    path = os.path.join(HERE, f"engine_{arm}.rt")
    open(path, "w").write(out)
    print(arm, "sha256", hashlib.sha256(out.encode()).hexdigest()[:12],
          "lines", out.count("\n"))
print("ship sha256", hashlib.sha256(src.encode()).hexdigest()[:12],
      "lines", src.count("\n"))
