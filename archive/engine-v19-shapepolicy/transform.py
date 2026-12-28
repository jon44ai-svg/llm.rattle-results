#!/usr/bin/env python3
"""s299: optstrict-kvguard + GGUF shape policy, exact.

Policy (audit P2, option b refined): metadata-driven dims stay;
row/head-shape fallbacks stay. The one load-time invariant is
the quantized block geometry: every Q4_K/Q6_K tensor's ne0
(row length) must be a multiple of the 256-element K block.
Before this, consistent shape sets with ne0=128/160/2/6 loaded
and blocks silently spanned rows (parser checked total elems
% 256 only; reference loader checks ne0 % block). Real
Qwen3-0.6B ne0 values are 1024/3072, so gen_sha both --kv
modes must stay exact; the four s236 shape gap probes flip
to reject, every other verdict unchanged.
"""
import hashlib, os
HERE=os.path.dirname(os.path.abspath(__file__))
SRC=os.path.join(HERE,"..","engine-v19-optstrict-kvguard","engine.rt")
OUT=os.path.join(HERE,"engine.rt")
def sub(s,old,new,what):
    assert s.count(old)==1,(what,s.count(old)); return s.replace(old,new)
def main():
    src=open(SRC).read(); base=hashlib.sha256(src.encode()).hexdigest()
    src=sub(src,"""    if !type_ok {
        fail(format!(
            "tensor {} has ggml type {}, engine dispatches only {} here \\
             (F32 norms / Q4_K+Q6_K matvec; Q8_0/F16 unsupported)",
            name, tensor.type_id,
            if is_norm { "F32(0)" } else { "Q4_K(12)/Q6_K(14)" }
        ));
    }""",
"""    if !type_ok {
        fail(format!(
            "tensor {} has ggml type {}, engine dispatches only {} here \\
             (F32 norms / Q4_K+Q6_K matvec; Q8_0/F16 unsupported)",
            name, tensor.type_id,
            if is_norm { "F32(0)" } else { "Q4_K(12)/Q6_K(14)" }
        ));
    }
    // s299 shape policy: quantized row length (ne0) must be a
    // multiple of the 256-element K block; blocks spanning rows
    // are a malformed GGUF, not a fallback shape.
    if !is_norm && dims0 % 256 != 0 {
        fail(format!(
            "tensor {} shape policy: quantized ne0={} not a \\
             multiple of 256 (K block)", name, dims0));
    }""","shapepolicy")
    src=sub(src,'println!("v19-optstrict-kvguard attn=',
            'println!("v19-shapepolicy attn=',"banner")
    open(OUT,"w").write(src)
    print(f"shapepolicy: base {base[:12]} -> {hashlib.sha256(src.encode()).hexdigest()[:12]}, {len(src.splitlines())} lines")
if __name__=="__main__": main()
