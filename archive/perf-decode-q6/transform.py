#!/usr/bin/env python3
"""perf_decode_q6.rt = perf-intdot head verbatim up to the quantizer
test vectors, plus body.rt (Q6 decode v2 variants/checks/bench)."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
head_src = (HERE.parent / "perf-intdot" / "perf_intdot.rt").read_text()
marker = "// ---- Quantizer test vectors"
assert head_src.count(marker) == 1, "head marker not unique"
head = head_src.split(marker)[0]
for anchor in ["fn q6k_block_t_scalar", "fn q6k_row_int", "fn make_acts",
               "fn parse_directory", "fn f16_to_f32", "fn u16_at"]:
    assert anchor in head, anchor
body = (HERE / "body.rt").read_text()
(HERE / "perf_decode_q6.rt").write_text(head + body)
print(f"perf_decode_q6.rt: head {head.count(chr(10))} lines + "
      f"body {body.count(chr(10))} lines")
