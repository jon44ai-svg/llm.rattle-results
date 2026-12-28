#!/usr/bin/env python3
"""perf_repack.rt = perf-intdot head (GGUF walk, Q8_K quantizer, scalar/
SIMD int dots, dequant) verbatim up to the quantizer test vectors,
plus body.rt (repack layouts/converters/kernels/checks/bench/main)."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
head_src = (HERE.parent / "perf-intdot" / "perf_intdot.rt").read_text()
marker = "// ---- Quantizer test vectors"
assert head_src.count(marker) == 1, "head marker not unique"
head = head_src.split(marker)[0]
# Sanity anchors: the pieces body.rt depends on must be in the head.
for anchor in ["fn q4k_block_sm_scalar", "fn q4k_block_sm_simd",
               "fn q6k_block_t_scalar", "fn q6k_block_t_simd",
               "fn q4k_row_int", "fn q6k_row_int", "fn make_acts",
               "fn q4k_scale_min", "fn parse_directory"]:
    assert anchor in head, anchor
body = (HERE / "body.rt").read_text()
out = head + body
(HERE / "perf_repack.rt").write_text(out)
print(f"perf_repack.rt: head {head.count(chr(10))} lines + "
      f"body {body.count(chr(10))} lines")
