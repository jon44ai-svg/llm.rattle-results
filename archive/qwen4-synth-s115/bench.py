"""s115 bench: measured tiny-model pp/tg [VM t1] + analytic quant model.

Measured numbers are CPython f64 oracle speed at synthetic geometry —
they validate the harness/methodology and relative variant costs,
never engine tok/s. The analytic half projects bytes/token and a
bandwidth roofline for the four Jon quants on an A3B-class model;
assumptions are labelled inline and in the output.

Run: python3 -I qwen4-synth-s115/bench.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Model

TOKENS = [(i * 37 + 11) % 128 for i in range(64)]


def timed(fn, rounds=3):
    best = None
    for _ in range(rounds):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best


def main():
    loadavg = os.getloadavg()[0]
    print(f"loadavg1={loadavg:.2f} [VM t1] CPython f64 oracle, synthetic geometry")

    m = Model()
    pp_t = timed(lambda: m.run(TOKENS))
    print(f"prefill 64 tok sequential: {pp_t:.3f}s = {64 / pp_t:.1f} tok/s")

    def decode():
        _, st = m.run(TOKENS[:8])
        tok = TOKENS[8]
        for _ in range(32):
            lg = m.step(tok, st)
            tok = max(range(len(lg)), key=lambda i: lg[i])
    tg_t = timed(decode)
    # subtract the 8-token prompt cost measured via prefill rate
    tg_only = tg_t - 8 / (64 / pp_t)
    print(f"decode 32 tok (prompt cost subtracted): {tg_only:.3f}s "
          f"= {32 / tg_only:.1f} tok/s; tg/pp ratio {64 / pp_t / (32 / tg_only):.2f}")

    m_dense = Model({"dense_moe": True})
    routed_t = timed(lambda: m.run(TOKENS[:32]))
    dense_t = timed(lambda: m_dense.run(TOKENS[:32]))
    print(f"MoE routed k=2/E=8: {32 / routed_t:.1f} tok/s; "
          f"dense-all-experts: {32 / dense_t:.1f} tok/s; "
          f"routed speedup {dense_t / routed_t:.2f}x")

    # analytic quant bench model (assumptions labelled)
    print("\nanalytic bytes/token + bandwidth roofline (projection, not measured)")
    print("assumption: 3.0e9 active params/token (A3B name), effective bpw "
          "incl. block scales: Q4_K_M 4.5, Q5_K_M 5.5, Q6_K 6.5, Q8_0 8.5; "
          "ignores KV/state traffic, router, non-expert residency, kernel efficiency")
    active = 3.0e9
    quants = [("Q4_K_M", 4.5), ("Q5_K_M", 5.5), ("Q6_K", 6.5), ("Q8_0", 8.5)]
    for name, bpw in quants:
        bpt = active * bpw / 8
        roofs = "  ".join(f"{bw}GB/s:{bw * 1e9 / bpt:.1f} tok/s"
                          for bw in (20, 50, 100))
        print(f"{name}: {bpt / 1e9:.3f} GB/token  roofline {roofs}")
    ratio = (4.5 / 8.5)
    print(f"Q8_0/Q4_K_M roofline ratio (any BW): {ratio:.3f}")

    # synthetic state bytes at ctx 4096 from config formula
    c = m.c
    lin = sum(1 for i in range(c["n_layer"]) if (i + 1) % c["full_interval"])
    full = c["n_layer"] - lin
    conv_dim = 2 * c["ssm_nk"] * c["ssm_d"] + c["ssm_nv"] * c["ssm_d"]
    per_lin = (c["conv_k"] - 1) * conv_dim + c["ssm_nv"] * c["ssm_d"] ** 2
    per_full_tok = 2 * c["n_head_kv"] * c["head_dim"] + c["indexer_dim"]
    ple = (c["ple_conv_k"] - 1) * c["ple_ngram"] * c["hc"] * c["hidden"]
    for ctx in (128, 4096):
        floats = lin * per_lin + full * ctx * per_full_tok + ple
        print(f"synthetic state ctx={ctx}: {floats} f32 = {floats * 4} B "
              f"(linear O(1) part {lin * per_lin + ple} floats, "
              f"full KV+indexer {full * per_full_tok} floats/token)")


if __name__ == "__main__":
    main()
