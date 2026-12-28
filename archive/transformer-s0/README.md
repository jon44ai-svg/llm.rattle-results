# Transformer S0 — synthetic 1-layer forward (2026-12-26)

Implements DESIGN.md §7 stage S0 in isolation: one Qwen3-shaped layer,
H=256 D=64 nq=4 nkv=2 I=512, T=4 causal positions with f32 KV cache,
plain f32 matvec (no quant). Covers RMSNorm, per-head QK-norm before
RoPE, NeoX rotate-half RoPE (theta=1e6), GQA (kv head = j/2), causal
softmax attention, SwiGLU silu(gate)*up, residual adds.

- `ref.py` — Python reference, f64 forward, weights/inputs generated in
  f32 from the shared LCG spec (order/scales in its docstring).
- `s0.rt` — same algorithm in Rattle, f32, unproved (no contracts;
  DESIGN §8: float accuracy via reference vectors).
- `probe.rt` — f32/f64 exp/sqrt/sin/cos/powf availability probe.
- `compare.py` — per-stage max_abs / rel-L2 over all 16,464 dumped
  intermediate values (h q k v qnorm knorm qrope krope scores p attn
  xmid h2 gate up act xout, all positions).
- `build.sh <src.rt> <out>` — unproved build via the CI compiler
  checkout (`~/workspace/openrattle-01736db1`), same crate wiring as
  tier0 `build.sh`. `run.sh` runs everything.

## Results (VM, 2026-12-26)

- Probe: f32 `exp/sqrt/sin/cos/powf` and f64 `exp/sqrt/sin/cos` all
  exist (core `num/elementary/narrow.rt`, `num/floats.rt`) and work
  unproved; f32 exp(1.5) and sqrt(2) bit-exact vs correctly rounded
  (bits 1083140607 / 1068827891). DESIGN §10 blocker 2 (exp/sqrt) is
  resolved for scalar f32; f16/threads/file-IO not probed here.
- Compare PASS: worst stage max_abs 2.7e-6 (act), worst rel-L2
  5.8e-7 (act); xout max_abs 6.7e-7, rel-L2 2.1e-7. Tolerances
  max_abs<=2e-5, rel-L2<=1e-5 (DESIGN §6 target rel-L2<1e-4/layer).
- Negative control: interleaved-pair RoPE variant of ref.py FAILs
  compare (xout rel-L2 4.3e-2) — harness catches the DESIGN trap #3
  class, it is not vacuously passing.
- Build ~2-4 s unproved on VM. No Colab, q4k-asm untouched.

Next: S1 (real GGUF, all layers, logits vs oracle) needs loader +
Q4_K/Q6_K matvec + a Qwen3 GGUF; S0 code is dims-hardcoded synthetic
only and makes no claim about real-model shapes/config.
