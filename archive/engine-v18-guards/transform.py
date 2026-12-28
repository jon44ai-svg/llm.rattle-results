#!/usr/bin/env python3
"""engine-v18-guards = engine-v17 + s208 P0 extreme guards.

Implements docs/PRODUCER-OBLIGATIONS.md P0 #1-#5 (assert first,
loud): quantizer hypothesis H at the quantize_block choke point
(all producers route through it), softmax denom > 0 finite at
every attention site + sampler, RMSNorm ss finite at the 3 norm
sites, stale-acts poison on the cols%256 fallback, NaN temp
rejected. Guards only fail() on inputs that silently produced
wrong answers in v17; normal-path arithmetic untouched, so
gen_sha must stay 6f9867799d6f. Anchor-asserted (counted where a
pattern repeats); banner v17 -> v18-guards.
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V17 = os.path.join(HERE, "..", "engine-v17", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")


def sub(src, old, new, what, count=1):
    assert src.count(old) == count, (what, src.count(old), count)
    return src.replace(old, new)


def main():
    src = open(V17).read()
    v17_sha = hashlib.sha256(src.encode()).hexdigest()

    # Guard helpers + quantizer H (P0 #1) at the choke point.
    src = sub(src, """fn quantize_block(x: &[f32], out: &mut Q8K) {
    // x.len() == 256. Signed max by amax, first wins ties (ggml `>`).
    let mut max: f32 = 0.0;
    let mut amax: f32 = 0.0;
    let mut j = 0;
    while j < 256 {
        let ax = if x[j] < 0.0 { -x[j] } else { x[j] };
        if ax > amax {
            amax = ax;
            max = x[j];
        }
        j += 1;
    }""", """/// s208 P0 guards (docs/PRODUCER-OBLIGATIONS.md): fail loudly on
/// extremes that silently produced wrong answers in v17.
/// x*0==0 iff x finite (inf/NaN give NaN); no is_finite needed.
fn guard_finite(x: f32, what: &str) {
    if x * 0.0 != 0.0 {
        fail(format!("guard: {} not finite", what));
    }
}

/// Softmax denom must be > 0 and finite: all--inf/+inf/NaN scores
/// or sentinel underflow made denom 0/NaN and NaN'd every output.
fn guard_denom(denom: f32) {
    if !(denom > 0.0) || denom * 0.0 != 0.0 {
        fail(format!("guard: softmax denom not positive finite"));
    }
}

fn quantize_block(x: &[f32], out: &mut Q8K) {
    // x.len() == 256. Signed max by amax, first wins ties (ggml `>`).
    let mut max: f32 = 0.0;
    let mut amax: f32 = 0.0;
    let mut j = 0;
    while j < 256 {
        // P0 #1 hypothesis H: every activation finite. A NaN/inf
        // element voids AllQ8 silently in v17 (q unspecified;
        // q=-128 overflows Q6 i16). Checked per element: a NaN
        // never wins amax, so amax alone would not see it.
        guard_finite(x[j], "quantize_block activation");
        let ax = if x[j] < 0.0 { -x[j] } else { x[j] };
        if ax > amax {
            amax = ax;
            max = x[j];
        }
        j += 1;
    }
    // H, second half: amax == 0 or >= 2^-121, else iscale =
    // -127/max overflows to inf and d/qs collapse (s174).
    if amax != 0.0 && amax < 3.7615819e-37 {
        fail(format!("guard: quantize_block amax tiny nonzero"));
    }""", "guard helpers + quantizer H")

    # P0 #4: poison stale acts on the cols%256 fallback.
    src = sub(src, """    if cols % 256 != 0 {
        return;
    }""", """    if cols % 256 != 0 {
        // P0 #4: poison acts so stale Q8K blocks consumed by
        // mistake propagate NaN loudly instead of stale values.
        let mut b = 0;
        while b < acts.len() {
            acts[b].d = f32::from_bits(0x7fc0_0000);
            b += 1;
        }
        return;
    }""", "stale acts poison")

    # P0 #3: RMSNorm ss finite, 3 sites (inv line + following
    # context disambiguates rmsnorm_into vs rmsnorm_quant_fused).
    src = sub(src, """    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    i = 0;
    while i < n {
        y[i] = x[i] * w[i] * inv;
        i += 1;
    }
}""", """    guard_finite(ss, "rmsnorm_into ss");
    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    i = 0;
    while i < n {
        y[i] = x[i] * w[i] * inv;
        i += 1;
    }
}""", "rmsnorm_into ss guard")
    src = sub(src, """        let inv = 1.0 / (ss / (d as f32) + eps).sqrt();""",
              """        guard_finite(ss, "head_norm_fast ss");
        let inv = 1.0 / (ss / (d as f32) + eps).sqrt();""",
              "head_norm_fast ss guard")
    src = sub(src, """    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    if n % 256 != 0 {""", """    guard_finite(ss, "rmsnorm_quant_fused ss");
    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    if n % 256 != 0 {""", "rmsnorm_quant_fused ss guard")

    # P0 #2: denom guard after every attention softmax loop.
    # Patterns are indent-distinct per site; counts asserted.
    paired8 = """        s = 0;
        while s <= pos {
            probs[s] = (scores[s] - mx).exp();
            denom += probs[s];
            probs_b[s] = (scores_b[s] - mx_b).exp();
            denom_b += probs_b[s];
            s += 1;
        }
"""
    src = sub(src, paired8, paired8 +
              "        guard_denom(denom);\n        guard_denom(denom_b);\n",
              "attn_decode_pair denom")
    paired12 = """            s = 0;
            while s <= pos {
                probs[s] = (scores[s] - mx).exp();
                denom += probs[s];
                probs_b[s] = (scores_b[s] - mx_b).exp();
                denom_b += probs_b[s];
                s += 1;
            }
"""
    src = sub(src, paired12, paired12 +
              "            guard_denom(denom);\n"
              "            guard_denom(denom_b);\n",
              "attn_prefill_pair denom")
    for indent, bound, what in ((8, "pos", "attn_decode_simd"),
                                (4, "pos", "attn_head_prefill_simd"),
                                (24, "pos_t", "prefill scalar attn"),
                                (16, "pos", "decode scalar attn")):
        pad = " " * indent
        loop = (f"{pad}s = 0;\n"
                f"{pad}while s <= {bound} {{\n"
                f"{pad}    probs[s] = (scores[s] - mx).exp();\n"
                f"{pad}    denom += probs[s];\n"
                f"{pad}    s += 1;\n"
                f"{pad}}}\n")
        src = sub(src, loop, loop + f"{pad}guard_denom(denom);\n", what)

    # P0 #5 + sampler denom: reject NaN temp at sampler entry
    # (tiny temp -> one-hot and inf -> uniform stay defined).
    src = sub(src, """    -> usize {
    assert!(want_top5 || temp > 0.0);""", """    -> usize {
    if temp != temp {
        fail(format!("guard: sampler temp is NaN"));
    }
    assert!(want_top5 || temp > 0.0);""", "NaN temp guard")
    src = sub(src, """    let r = ((rng_next(rng) >> 40) as f32) / 16777216.0;""",
              """    guard_denom(denom);
    let r = ((rng_next(rng) >> 40) as f32) / 16777216.0;""",
              "sampler denom guard")

    src = sub(src, 'println!("v17 attn={} debug={} chunk={} rope_table_bytes={}",',
              'println!("v18-guards attn={} debug={} chunk={} rope_table_bytes={}",',
              "banner v18-guards")
    assert src.count("guard_denom(denom)") == 7  # 6 attn + sampler
    assert src.count("guard_denom(denom_b)") == 2
    assert src.count("guard_finite(ss") == 3
    assert "mul_add" not in src

    with open(OUT, "w") as f:
        f.write(src)
    print(f"engine.rt written: {len(src.splitlines())} lines")
    print(f"v17 sha256={v17_sha}")
    print(f"v18-guards sha256={hashlib.sha256(src.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
