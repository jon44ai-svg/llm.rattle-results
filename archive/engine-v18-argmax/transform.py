#!/usr/bin/env python3
"""engine-v18-argmax = engine-v17 + s153 fused greedy argmax.

Greedy (!debug, temp<=0) with Q6_K repacked output (rep_kind==2,
the Qwen3-0.6B tied token_embd): argmax_r32_q6 runs the exact
matvec_r32_q6 per-32-row-group accumulator, adds mask_bias lanes
in-register and strict-> SIMD-selects best value/index per group.
No logits[151936] store and no separate argmax pass over
logits+bias. Tie-break identical to argmax_masked_simd (init
-1e6, strict >, smallest index among equal maxima); masked bias
-1e30 sinks masked ids exactly as before. Per-row arithmetic
order unchanged => greedy ids bit-identical (gen_sha gate).

Sampling (temp>0), --debug (top5/checksum), orig-drop prefill
(arena matvec) and non-Q6-repack outputs keep the full-logits
path untouched. Fused sites: decode step + repack-mode prefill
final token (quantize_input then fused, same acts as matvec_rep).

Ceiling (profile2): sample bucket 0.12% decode (0.040 ms/step)
+ logits store traffic inside mv_logits (608 KiB vs 167.7 MB
weights); expect <=~0.2% decode, i.e. at paired-noise floor.
Gate: zero simplify notes, gen_sha 6f9867799d6f, Paris.
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v17", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")

FUSED = '''/// s153: fused greedy argmax over the Q6_K r32 repack matvec.
/// Same per-group out_acc arithmetic as matvec_r32_q6; instead
/// of storing 32 logits, add mask_bias lanes (0 generatable,
/// -1e30 masked) and strict-> select best val/index in-register.
/// Init -1e6 and smallest-index tie-break in the final reduce
/// match argmax_masked_simd exactly. Greedy only: sampling and
/// --debug keep the full logits path.
fn argmax_r32_q6(rep: &RepQ6, acts: &[Q8K], bias: &[f32]) -> usize {
    assert!(bias.len() >= rep.rows);
    let groups = rep.rows / 32;
    let mut bv = Simd::<f32, 32>::splat(-1000000.0);
    let mut bi = Simd::<i32, 32>::splat(0);
    let mut cur = Simd::<i32, 32>::from_array(
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
         16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
         30, 31]);
    let step = Simd::<i32, 32>::splat(32);
    let mut rg = 0;
    while rg < groups {
        let mut out_acc = Simd::<f32, 32>::splat(0.0);
        let mut b = 0;
        while b < rep.blocks {
            let t_acc = q6_t_r32(rep, rg, b, &acts[b]);
            let doff = (rg * rep.blocks + b) * 32;
            let d_vec = Simd::<f32, 32>::from_slice(&rep.d[doff..doff + 32]);
            out_acc += Simd::splat(acts[b].d) * d_vec * t_acc.cast::<f32>();
            b += 1;
        }
        let v = out_acc
            + Simd::<f32, 32>::from_slice(&bias[rg * 32..rg * 32 + 32]);
        let m = v.simd_gt(bv);
        bv = m.select(v, bv);
        bi = m.select(cur, bi);
        cur += step;
        rg += 1;
    }
    let vals = bv.to_array();
    let idxs = bi.to_array();
    let mut best = idxs[0] as usize;
    let mut best_val = vals[0];
    let mut lane = 1;
    while lane < 32 {
        if vals[lane] > best_val
            || (vals[lane] == best_val && (idxs[lane] as usize) < best) {
            best_val = vals[lane];
            best = idxs[lane] as usize;
        }
        lane += 1;
    }
    best
}

'''


def sub1(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new, 1)


def main():
    src = open(SRC).read()
    src = sub1(src, "// Engine-v17: engine-v15 + decode attention GQA",
               "// Engine-v18-argmax: engine-v17 + s153 fused greedy\n"
               "// argmax in Q6 r32 logits matvec (no logits store;\n"
               "// sampling/debug keep full logits). Base:\n"
               "// Engine-v17: engine-v15 + decode attention GQA",
               "header")
    assert src.count("engine_v17") == 2
    src = src.replace("engine_v17", "engine_v18argmax")
    src = sub1(src, 'println!("v17 attn={}',
               'println!("v18-argmax attn={}', "banner")
    # Insert fused kernel before RepQ4Nib64 (right after matvec_r32_q6).
    src = sub1(src, "struct RepQ4Nib64 {", FUSED + "struct RepQ4Nib64 {",
               "fused fn")
    # Prefill final token (repack mode only; arena path unchanged).
    src = sub1(src, """                rmsnorm_into(&x, &output_norm, &mut hn, h, cfg.eps);
                if arena_opt.is_some() {""",
               """                rmsnorm_into(&x, &output_norm, &mut hn, h, cfg.eps);
                let fused = temp <= 0.0 && !debug
                    && arena_opt.is_none() && wout.rep_kind == 2;
                if fused {
                    quantize_input(&hn, wout.cols, &mut acts, &mut qstats);
                    best = argmax_r32_q6(&store.q6[wout.rep_idx],
                                         &acts, &mask_bias);
                } else if arena_opt.is_some() {""",
               "prefill fused dispatch")
    src = sub1(src, """                if temp <= 0.0 && !debug {
                    best = argmax_masked_simd(&logits, &mask_bias, vocab);
                } else {
                    let mut top_id = [0usize; 5];
                    let mut top_val = [-1000000.0f32; 5];
                    best = sample_token(&logits, &mask,
                                        temp, top_k, &mut rng,
                                        &mut cand_id, &mut cand_val,
                                        &mut top_id, &mut top_val, debug);
                    if debug {
                        println!("top5 pos={}""",
               """                if temp <= 0.0 && !debug {
                    if !fused {
                        best = argmax_masked_simd(&logits, &mask_bias,
                                                  vocab);
                    }
                } else {
                    let mut top_id = [0usize; 5];
                    let mut top_val = [-1000000.0f32; 5];
                    best = sample_token(&logits, &mask,
                                        temp, top_k, &mut rng,
                                        &mut cand_id, &mut cand_val,
                                        &mut top_id, &mut top_val, debug);
                    if debug {
                        println!("top5 pos={}""",
               "prefill argmax guard")
    # Decode step.
    src = sub1(src, """            matvec_q_rep(&store, &fb, wout, &hn, &acts, &mut logits);
            if temp <= 0.0 && !debug {
                best = argmax_masked_simd(&logits, &mask_bias, vocab);
            } else {""",
               """            let fused = temp <= 0.0 && !debug && wout.rep_kind == 2;
            if fused {
                best = argmax_r32_q6(&store.q6[wout.rep_idx],
                                     &acts, &mask_bias);
            } else {
                matvec_q_rep(&store, &fb, wout, &hn, &acts, &mut logits);
            }
            if temp <= 0.0 && !debug {
                if !fused {
                    best = argmax_masked_simd(&logits, &mask_bias, vocab);
                }
            } else {""",
               "decode fused dispatch")
    assert src.count("argmax_r32_q6") == 3  # def + 2 sites
    open(OUT, "w").write(src)
    print(f"engine.rt {len(src.splitlines())} lines sha256 "
          f"{hashlib.sha256(src.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
