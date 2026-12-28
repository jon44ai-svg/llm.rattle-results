#!/usr/bin/env python3
"""s166: engine-v17 -> top20 first-step logits variant (bench only).

Stock --debug prints masked top-5 at {:.4}. For a llama.cpp logits
diff we need raw (unmasked) top-20 at more digits. Anchor-asserted
edits only: widen top arrays 5->20, drop the generatable mask in
the top scan (llama logits are unmasked), print top20 at {:.6}.
Greedy return becomes raw argmax; use --gen 1 only.
"""
import pathlib, sys
src = pathlib.Path(__file__).parent.parent / "engine-v17/engine.rt"
out = pathlib.Path(__file__).parent / "engine_top20.rt"
s = src.read_text()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a))
    s = s.replace(a, b)
rep("top_id: &mut [usize; 5], top_val: &mut [f32; 5],",
    "top_id: &mut [usize; 20], top_val: &mut [f32; 20],")
rep("    while s < 5 {", "    while s < 20 {")
rep("if mask[i] != 0 && logits[i] > top_val[4]",
    "if logits[i] > top_val[19]  // s166: raw unmasked")
rep("            let mut slot = 4;", "            let mut slot = 19;")
rep("let mut top_id = [0usize; 5];", "let mut top_id = [0usize; 20];", 2)
rep("let mut top_val = [-1000000.0f32; 5];",
    "let mut top_val = [-1000000.0f32; 20];", 2)
import re
fmt = " ".join(["{}:{:.6}"] * 20)
args = ", ".join(f"top_id[{i}], top_val[{i}]" for i in range(20))
pat = re.compile(
    r'println!\("top5 pos=\{\}(?: \{\}:\{:\.4\}){5}",\s+'
    r'(prompt\.len\(\) - 1|pos), top_id\[0\][^;]*\);')
s, n = pat.subn(
    lambda m: f'println!("top20 pos={{}} {fmt}", {m.group(1)}, {args});', s)
assert n == 2, n
out.write_text(s)
print(f"wrote {out} {len(s.splitlines())} lines")
