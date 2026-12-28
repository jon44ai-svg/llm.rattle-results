#!/usr/bin/env python3
"""s592 H4 static audit: source-order offsets in Pool.
Field sizes from s491 audit (AtomicU64/Usize=8, Mutex<Vec>=24
assumed after slots; only pre-slot offsets matter here)."""
# s491: generation 24, done 88, descriptor .. chunk 256..264,
# argmax_slots 264..328 unpatched.
chunk_end = 264
pad = 7 * 8
slot0 = chunk_end + pad
slots = [slot0 + i * 64 for i in range(8)]
print("chunk ends", chunk_end, "pad", pad, "slots", slots)
assert slot0 % 64 == 0, slot0
assert all(s % 64 == 0 for s in slots)
assert len({s // 64 for s in slots}) == 8
print("PASS each slot own 64B line (source order, 64B-aligned base;")
print("repr(Rust) reorder caveat FS-1 stands for integration)")
import pathlib
src = pathlib.Path(__file__).parent.joinpath("engine_patched.rt").read_text()
assert "[[AtomicU64; 8]; 8]" in src and "_pad_slots: [u64; 7]" in src
assert src.count("argmax_slots[idx][0].store") == 1
print("PASS patched source shape")
