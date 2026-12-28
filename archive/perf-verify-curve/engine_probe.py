#!/usr/bin/env python3
"""s425 H4/H5: engine surfaces of engine-v19-kvauto (candidate copy
build in /tmp/s425/engine, shipped engine.rt read-only).
[VM t1] taskset -c 3, Qwen3-0.6B Q4_K_M, --chunk 32, kv f32 default.
A: greedy gen32 from pp128[:32]. B: --score over prompt+gen stream,
top1 vs target on generated positions (serial-path identity).
C: prefill-as-verify c(N)=prefill_s*decode_tok_s same run, N=2..8,
2 reps (s169 method). Loadavg recorded per run."""
import re, subprocess, statistics

ENG = "/tmp/s425/engine"
MODEL = "/home/hatch/workspace/llm-test-vm/models/Qwen3-0.6B-Q4_K_M.gguf"
ids = open("../engine-v19-kvauto/ids_pp128.txt").read().split()
ids = [int(x) for x in ids]

def run(args):
    load = open("/proc/loadavg").read().split()[0]
    p = subprocess.run(["taskset", "-c", "3", ENG, MODEL] + args,
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return load, p.stdout

def timing(out):
    m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) "
                  r"prefill_tok_s=([\d.]+) decode_steps=(\d+) "
                  r"decode_s=([\d.]+) decode_tok_s=([\d.]+)", out)
    return dict(prefill_s=float(m[2]), decode_tok_s=float(m[6]),
                decode_steps=int(m[4]))

prompt = ids[:32]
load, out = run(["--ids", ",".join(map(str, prompt)), "--gen", "32",
                 "--chunk", "32"])
gen = [int(t) for _, t in re.findall(r"^gen (\d+) (\d+)$", out, re.M)]
tA = timing(out)
print(f"A gen32 load={load} gen={gen}")
print(f"A timing {tA} decode_step_ms={1000/tA['decode_tok_s']:.1f}")

stream = prompt + gen
load, out = run(["--score", "--ids", ",".join(map(str, stream)),
                 "--gen", "1", "--chunk", "32"])
rows = [(int(a), int(b), int(c)) for a, b, c in
        re.findall(r"score pos=(\d+) tok=\d+ target=(\d+) nll=[\d.]+ top1=(\d+)", out)]
gen_rows = [r for r in rows if r[0] >= len(prompt) - 1]
miss = [r for r in gen_rows if r[1] != r[2]]
tB = timing(out)
print(f"B score load={load} scored={len(rows)} gen_positions={len(gen_rows)} "
      f"top1_miss={len(miss)} {miss}")
print(f"B timing {tB} serial_step_ms={1000*tB['prefill_s']/len(stream):.1f} "
      f"(prefill_s here = {len(stream)} serial score steps)")

for n in range(2, 9):
    cs = []
    for rep in range(2):
        load, out = run(["--ids", ",".join(map(str, ids[:n])),
                         "--gen", "16", "--chunk", "32"])
        t = timing(out)
        c = t["prefill_s"] * t["decode_tok_s"]
        cs.append(c)
        print(f"C N={n} rep{rep} load={load} prefill_s={t['prefill_s']:.3f} "
              f"decode_tok_s={t['decode_tok_s']:.2f} c_engine={c:.2f}")
    print(f"C N={n} c_engine_med={statistics.median(cs):.2f} reps={[round(c,2) for c in cs]}")
