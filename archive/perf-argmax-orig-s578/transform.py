#!/usr/bin/env python3
"""s578: orig-drop prefill-final greedy argmax via r32 repack.

Single asserted substitution in shipped engine-v19-kvauto:
drop `arena_opt.is_none() &&` from the prefill-final fused
guard. wout is repacked before prefill even in orig-drop mode
(engine.rt:7384), so argmax_r32_q6 is available; sampling /
--debug / --score / rep_kind!=2 keep the arena full-logits
path. Writes candidate engine.rt next to this script.
"""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")
old = """                let fused = temp <= 0.0 && !debug && !score
                    && arena_opt.is_none() && wout.rep_kind == 2;"""
new = """                // s578: wout repacked pre-prefill even in
                // orig-drop mode, so fused r32 argmax applies;
                // arena matvec remains for temp/debug/score.
                let fused = temp <= 0.0 && !debug && !score
                    && wout.rep_kind == 2;"""
src = open(SRC).read()
assert src.count(old) == 1, ("guard", src.count(old))
out = src.replace(old, new)
open(OUT, "w").write(out)
print("base_sha256", hashlib.sha256(src.encode()).hexdigest())
print("cand_sha256", hashlib.sha256(out.encode()).hexdigest())
print("wrote", OUT)
