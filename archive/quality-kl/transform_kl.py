#!/usr/bin/env python3
"""s430: engine-v19-kvauto -> full-logits dump variant (bench only).

Anchor-asserted single edit: inside the --score block (teacher
forcing, full raw unmasked logits already materialised), after
the score println, dump klpos header (lse/mx) + all vocab
logits at {:.6}, 16 per line, for positions 16..47 only.
No shipped-source edits; generated engine_kl.rt is gitignored.
"""
import pathlib

HERE = pathlib.Path(__file__).parent
src = HERE.parent / "engine-v19-kvauto/engine.rt"
out = HERE / "engine_kl.rt"
s = src.read_text()

anchor = """                println!("score pos={} tok={} target={} nll={:.6} top1={}",
                         pos, tok_id, target, nll, am);
"""
assert s.count(anchor) == 1, s.count(anchor)

fmt16 = " ".join(["{:.6}"] * 16)
args16 = ", ".join(f"logits[base + {i}]" for i in range(16))
dump = anchor + f"""                // s430 quality-kl: full raw logits, pos 16..47.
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
s = s.replace(anchor, dump)
out.write_text(s)
print(f"wrote {out} {len(s.splitlines())} lines")
