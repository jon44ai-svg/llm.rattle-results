#!/usr/bin/env python3
"""perf_repack_q6n8.rt = perf-intdot head + perf-prefill kernels
(ActsT, make_xs/quantize/repack_acts, matmat_rep oracle; same recipe
as perf-next) + engine-v13 extracts verbatim (RepQ6 struct,
convert_q6, matmat_rep_q6 control) + generated variants.rt +
harness.rt. Extracts are anchor-asserted so the control is provably
the engine's current repack Q6 prefill kernel."""
import pathlib, re, subprocess, sys

here = pathlib.Path(__file__).parent
tier0 = here.parent
subprocess.run([sys.executable, str(here / "gen.py")], check=True)

src = (tier0 / "perf-intdot" / "perf_intdot.rt").read_text()
head, sep, _ = src.partition("// ---- Quantizer test vectors")
assert sep
body = (tier0 / "perf-prefill" / "prefill_body.rt").read_text()
kernels, sep, _ = body.partition("// ---- Correctness ----")
assert sep

engine = (tier0 / "engine-v13" / "engine.rt").read_text()


def extract(start_anchor, end_anchor):
    i = engine.index(start_anchor)
    j = engine.index(end_anchor, i)
    return engine[i:j]


repq6 = extract("struct RepQ6 {", "\n/// T[lane32] for one block")
assert "fn convert_q6(" in repq6 and "c: Vec<i8>" in repq6
# repq6_bytes is unused here; keep it (verbatim block, harmless).
control = extract("/// Batched prefill matmat reading r32-i8",
                  "\n/// Prefill matmat dispatch")
assert control.count("fn matmat_rep_q6(") == 1
assert "wc_all" in control and "to_array()" in control  # scalar epi control

out = (head + kernels
       + "\n// ---- engine-v13 extracts (verbatim) ----\n\n"
       + repq6 + "\n" + control + "\n"
       + (here / "variants.rt").read_text()
       + (here / "harness.rt").read_text())
# No duplicate definitions of the pieces we rely on.
for fn in ("matmat_rep_q6", "convert_q6", "rep_q6_n8v", "main"):
    assert len(re.findall(rf"^fn {fn}\(", out, re.M)) == 1, fn
(here / "perf_repack_q6n8.rt").write_text(out)
print(f"perf_repack_q6n8.rt: {len(out.splitlines())} lines "
      f"(engine extracts: RepQ6+convert_q6 {len(repq6.splitlines())} lines, "
      f"matmat_rep_q6 {len(control.splitlines())} lines)")
