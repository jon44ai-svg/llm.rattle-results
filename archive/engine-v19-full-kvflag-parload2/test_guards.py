#!/usr/bin/env python3
"""Extreme-guard tests (s246, full stack + parload2): extract the actual guard code from
the generated engine.rt (fail/Q8K/nearest_int/guard_*/quantize_
block), wrap in a case-dispatch main, compile via build.sh, then
run each case as its own process (fail() exits). Pass cases must
exit 0; extreme cases must exit nonzero with the guard message.
Also CLI: --temp nan must reject loudly. Normal-path identity is
bench.py's gen_sha gate, not this file.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("OUT", "/tmp/s246")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")


def extract(src, marker):
    i = src.index(marker)
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i:k + 1]
    raise AssertionError(marker)


def emit():
    src = open(os.path.join(HERE, "engine.rt")).read()
    parts = [extract(src, m) for m in (
        "fn fail(", "struct Q8K", "fn nearest_int(",
        "fn guard_finite(", "fn guard_denom(", "fn quantize_block(")]
    main = r'''
fn block(v: f32) -> [f32; 256] { [v; 256] }

fn main() {
    let mut argv: Vec<String> = Vec::new();
    let mut it = std::env::args();
    loop {
        match it.next() {
            Some(a) => argv.push(a),
            None => break,
        }
    }
    let case = &argv[1];
    let mut out = Q8K { d: 0.0, qs: [0i8; 256], bsums: [0i16; 16] };
    if case == "quant_normal" {
        let mut x = block(0.5);
        x[0] = -2.0;
        quantize_block(&x, &mut out);
        assert!(out.qs[0] == -127 && out.qs[1] == 32);
    } else if case == "quant_zero" {
        quantize_block(&block(0.0), &mut out);
        assert!(out.d == 0.0);
    } else if case == "quant_amax_edge" {
        // amax exactly 2^-121: H boundary, must pass.
        quantize_block(&block(f32::from_bits(0x0380_0000)), &mut out);
    } else if case == "quant_nan" {
        let mut x = block(0.5);
        x[200] = f32::from_bits(0x7fc0_0000);
        quantize_block(&x, &mut out);
    } else if case == "quant_inf" {
        let mut x = block(0.5);
        x[3] = f32::from_bits(0x7f80_0000);
        quantize_block(&x, &mut out);
    } else if case == "quant_tiny" {
        quantize_block(&block(1.0e-38), &mut out);
    } else if case == "denom_ok" {
        guard_denom(1.0);
        guard_denom(4096.0);
    } else if case == "denom_zero" {
        guard_denom(0.0);
    } else if case == "denom_nan" {
        guard_denom(f32::from_bits(0x7fc0_0000));
    } else if case == "denom_inf" {
        guard_denom(f32::from_bits(0x7f80_0000));
    } else if case == "ss_ok" {
        guard_finite(0.0, "ss");
        guard_finite(1.0e30, "ss");
    } else if case == "ss_inf" {
        guard_finite(f32::from_bits(0x7f80_0000), "ss");
    } else if case == "ss_nan" {
        guard_finite(f32::from_bits(0x7fc0_0000), "ss");
    } else {
        fail(format!("unknown case"));
    }
    println!("ok {} d={}", case, out.d);
}
'''
    with open(os.path.join(HERE, "test_guards.rt"), "w") as f:
        # SIMD quantize_block (simdquant) needs the simd prelude
        # the engine imports at its top (s246).
        f.write("use std::simd::prelude::*;\n\n" + "\n\n".join(parts).replace("struct Q8K", "#[derive(Clone, Copy)]\nstruct Q8K", 1) + "\n" + main)
    print("test_guards.rt written from engine.rt extraction")


PASS = ["quant_normal", "quant_zero", "quant_amax_edge",
        "denom_ok", "ss_ok"]
FAIL = ["quant_nan", "quant_inf", "quant_tiny", "denom_zero",
        "denom_nan", "denom_inf", "ss_inf", "ss_nan"]


def run():
    for case in PASS:
        r = subprocess.run([f"{OUT}/test_guards", case],
                           capture_output=True, text=True)
        assert r.returncode == 0, (case, r.stdout, r.stderr)
        print(f"PASS {case} (exit 0)")
    for case in FAIL:
        r = subprocess.run([f"{OUT}/test_guards", case],
                           capture_output=True, text=True)
        assert r.returncode != 0 and "guard:" in r.stderr, \
            (case, r.returncode, r.stdout, r.stderr)
        print(f"PASS {case} rejects: {r.stderr.strip()}")
    # CLI extreme: NaN temp must reject loudly, not sample NaN.
    r = subprocess.run(
        ["taskset", "-c", "3", f"{OUT}/engine_v19fullkvflagparload2", MODEL,
         "--prompt", "The capital of France is", "--gen", "1",
         "--temp", "nan"], capture_output=True, text=True)
    # Rattle f32 parse already rejects "nan"/"inf" at the CLI;
    # the sample_token guard is defense for non-CLI callers.
    assert r.returncode != 0 and ("guard: sampler temp is NaN" in r.stderr
                                  or 'bad --temp' in r.stderr), \
        (r.returncode, r.stdout[-300:], r.stderr[-300:])
    print("PASS cli --temp nan rejects loudly:", r.stderr.strip())
    print("ALL GUARD TESTS PASS")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "emit":
        emit()
    else:
        run()
