#!/usr/bin/env python3
"""s463: shipped engine-v19-kvauto + parser-only --chunk 256 acceptance.
Anchor-asserted; no kernel/buffer/stride changes."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto", "engine.rt")
src = open(SRC).read()
old = '''                } else if val == "128" {
                    chunk_t = 128;
                } else {
                    fail(format!("bad --chunk \\"{}\\" (32|64|128)",
                                 val));
                }'''
new = '''                } else if val == "128" {
                    chunk_t = 128;
                } else if val == "256" {
                    chunk_t = 256;
                } else {
                    fail(format!("bad --chunk \\"{}\\" (32|64|128|256)",
                                 val));
                }'''
assert src.count(old) == 1, f"anchor count {src.count(old)}"
out = src.replace(old, new)
assert out != src
open(os.path.join(HERE, "engine_chunk256.rt"), "w").write(out)
print(f"engine_chunk256.rt {len(out.splitlines())} lines (src {len(src.splitlines())})")
