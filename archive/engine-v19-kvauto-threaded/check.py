#!/usr/bin/env python3
"""s447 exactness gate [VM t1/t2]: pp128/gen128 gen ids identical
t1 == t2 and == pins, for --kv f32 (6f9867799d6f), --kv f16
(4a9dee8c4031), and --prefill orig-drop --chunk 64 (f32 pin;
exercises kinds 3/5; kind 9 argmax on greedy decode in all).
Also --threads 4 f32 (quota artifact for speed, exactness only).
Logs run_check_<tag>.txt in this dir. Bin in /tmp/s447.
"""
import hashlib
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("BIN", "/tmp/s447/engine_v19kvautothreaded")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(HERE, "ids_pp128.txt")).read().split())

CASES = [
    ("f32_t1", ["--threads", "1"], "6f9867799d6f"),
    ("f32_t2", ["--threads", "2"], "6f9867799d6f"),
    ("f32_t4", ["--threads", "4"], "6f9867799d6f"),
    ("f16_t1", ["--threads", "1", "--kv", "f16"], "4a9dee8c4031"),
    ("f16_t2", ["--threads", "2", "--kv", "f16"], "4a9dee8c4031"),
    ("orig_t1", ["--threads", "1", "--prefill", "orig-drop",
                 "--chunk", "64"], "6f9867799d6f"),
    ("orig_t2", ["--threads", "2", "--prefill", "orig-drop",
                 "--chunk", "64"], "6f9867799d6f"),
]

fails = []
for tag, extra, pin in CASES:
    cmd = ["taskset", "-c", "0-3", BIN, MODEL, "--ids", IDS,
           "--gen", "128", "--load-threads", "1"] + extra
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    wall = time.time() - t0
    open(os.path.join(HERE, f"run_check_{tag}.txt"), "w").write(
        r.stdout + r.stderr)
    gen = [ln.split()[2] for ln in r.stdout.splitlines()
           if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
    timing = [ln for ln in r.stdout.splitlines()
              if ln.startswith("timing ")]
    pool = [ln for ln in r.stdout.splitlines()
            if ln.startswith("pool ")]
    ok = r.returncode == 0 and sha == pin and len(gen) == 128
    print(f"{'PASS' if ok else 'FAIL'} {tag} rc={r.returncode} "
          f"gen={len(gen)} gen_sha={sha} pin={pin} wall_s={wall:.1f}",
          flush=True)
    for ln in timing + pool:
        print(f"  {ln}", flush=True)
    if not ok:
        fails.append(tag)
print("FAILURES:", fails if fails else "none")
sys.exit(1 if fails else 0)
