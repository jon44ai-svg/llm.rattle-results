#!/usr/bin/env python3
"""perf_decode2.rt = perf-intdot head verbatim up to the quantizer
test vectors, plus body.rt (Q4 decode v2 variants/checks/bench)."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
head_src = (HERE.parent / "perf-intdot" / "perf_intdot.rt").read_text()
marker = "// ---- Quantizer test vectors"
assert head_src.count(marker) == 1, "head marker not unique"
head = head_src.split(marker)[0]
for anchor in ["fn q4k_block_sm_scalar", "fn make_acts",
               "fn q4k_scale_min", "fn parse_directory", "fn q4k_row_int"]:
    assert anchor in head, anchor
body = (HERE / "body.rt").read_text()
(HERE / "perf_decode2.rt").write_text(head + body)
print(f"perf_decode2.rt: head {head.count(chr(10))} lines + "
      f"body {body.count(chr(10))} lines")
