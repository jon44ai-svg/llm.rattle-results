#!/usr/bin/env python3
"""s630: engine-v20-vnni -> full-logits --score dump candidate.
s430 transform shape, positions 16..47, anchor-asserted."""
import pathlib
HERE = pathlib.Path(__file__).parent
s = (HERE.parent / "engine-v20-vnni/engine.rt").read_text()
anchor = """                println!("score pos={} tok={} target={} nll={:.6} top1={}",
                         pos, tok_id, target, nll, am);
"""
assert s.count(anchor) == 1, s.count(anchor)
fmt16 = " ".join(["{:.6}"] * 16)
args16 = ", ".join(f"logits[base + {i}]" for i in range(16))
dump = anchor + f"""                // s630 KL root: full raw logits pos 16..47.
                if pos >= 16 && pos <= 47 {{
                    println!("klpos pos={{}} lse={{:.6}} mx={{:.6}} vocab={{}}",
                             pos, mx + denom.ln(), mx, vocab);
                    let mut base = 0;
                    while base + 16 <= vocab {{
                        println!("L {{}} {{}} {fmt16}",
                                 pos, base, {args16});
                        base += 16;
                    }}
                    while base < vocab {{
                        println!("L1 {{}} {{}} {{:.6}}", pos, base,
                                 logits[base]);
                        base += 1;
                    }}
                }}
"""
(HERE / "engine_kl.rt").write_text(s.replace(anchor, dump))
print("wrote engine_kl.rt")
