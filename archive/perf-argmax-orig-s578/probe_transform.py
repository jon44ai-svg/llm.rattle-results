#!/usr/bin/env python3
"""s578 probe builds: repeat prefill-final head 20x (measurement
only, gen unchanged). base-probe = orig arena matvec+argmax;
cand-probe = fused argmax_r32_q6 (guard without arena)."""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto", "engine.rt")
src = open(SRC).read()

guard = """                let fused = temp <= 0.0 && !debug && !score
                    && arena_opt.is_none() && wout.rep_kind == 2;"""
assert src.count(guard) == 1

arena_branch = """                } else if arena_opt.is_some() {
                    matvec(arena_slice(arena_opt.unwrap(), wout), wout, &hn,
                           &mut logits, &mut acts, &mut qstats);"""
assert src.count(arena_branch) == 1
base_probe = src.replace(arena_branch, """                } else if arena_opt.is_some() {
                    // s578 probe: 20x orig head (measurement only)
                    let mut rep578 = 0;
                    while rep578 < 20 {
                        matvec(arena_slice(arena_opt.unwrap(), wout),
                               wout, &hn, &mut logits, &mut acts,
                               &mut qstats);
                        best = argmax_masked_simd(&logits, &mask_bias,
                                                  vocab);
                        rep578 += 1;
                    }""")

fused_branch = """                if fused {
                    quantize_input(&hn, wout.cols, &mut acts, &mut qstats);
                    best = argmax_r32_q6(&store.q6[wout.rep_idx],
                                         &acts, &mask_bias);"""
assert src.count(fused_branch) == 1
cand_probe = src.replace(guard, """                let fused = temp <= 0.0 && !debug && !score
                    && wout.rep_kind == 2;""").replace(
    fused_branch, """                if fused {
                    // s578 probe: 20x fused head (measurement only)
                    let mut rep578 = 0;
                    while rep578 < 20 {
                        quantize_input(&hn, wout.cols, &mut acts,
                                       &mut qstats);
                        best = argmax_r32_q6(&store.q6[wout.rep_idx],
                                             &acts, &mask_bias);
                        rep578 += 1;
                    }""")

for name, out in (("engine_base_probe.rt", base_probe),
                  ("engine_cand_probe.rt", cand_probe)):
    open(os.path.join(HERE, name), "w").write(out)
    print(name, hashlib.sha256(out.encode()).hexdigest())
