#!/usr/bin/env python3
"""s424 gates [VM t1]: identical continuation ids + second-turn
prefill skip, paired alternating rounds, taskset -c 3,
--load-threads 1, loadavg recorded per run. Hypotheses in
README.md (committed before any run). Bin /tmp/s424 (build.sh).
"""
import os, re, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BIN = os.environ.get("BIN", "/tmp/s424/engine_s424")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
PP128 = [int(x) for x in open(os.path.join(
    ROOT, "engine-v19-kvauto", "ids_pp128.txt")).read().split()]
assert len(PP128) == 128
fails = []

def gate(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {label} {detail}", flush=True)
    if not cond:
        fails.append(f"{label} {detail}")

def run(label, args, timeout=900):
    load0 = os.getloadavg()
    t0 = time.time()
    r = subprocess.run(["taskset", "-c", "3", BIN, MODEL,
                        "--load-threads", "1"] + args,
                       capture_output=True, text=True, timeout=timeout)
    wall = time.time() - t0
    print(f"[{label}] rc={r.returncode} wall_s={wall:.1f} "
          f"loadavg={load0[0]:.2f}/{load0[1]:.2f}/{load0[2]:.2f} "
          f"-> {os.getloadavg()[0]:.2f}", flush=True)
    for ln in r.stdout.splitlines():
        if ln.startswith(("turn ", "session ", "timing ")):
            print(f"    {ln}", flush=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:], flush=True)
    return r

def csv(ids):
    return ",".join(str(i) for i in ids)

def gen_ids(r):
    return [int(ln.split()[2]) for ln in r.stdout.splitlines()
            if ln.startswith("gen ")]

def turn(r, n):
    for ln in r.stdout.splitlines():
        if ln.startswith(f"turn {n} "):
            d = dict(kv.split("=", 1) for kv in ln.split()[2:]
                     if "=" in kv)
            return d
    return None

def session_line(r):
    for ln in r.stdout.splitlines():
        if ln.startswith("session "):
            return dict(kv.split("=", 1) for kv in ln.split()[1:])
    return None

# Guards first (H4): score+turn2 and bad turn2-gen fail before
# model load; malformed turn2 ids fail at prompt assembly.
r = run("guard score+turn2", ["--ids", "97", "--score",
                              "--turn2-ids", "97,98"])
gate("H4 score+turn2 rejects", r.returncode != 0)
r = run("guard turn2-gen 0", ["--ids", "97", "--turn2-ids", "97",
                              "--turn2-gen", "0"])
gate("H4 turn2-gen 0 rejects", r.returncode != 0)
r = run("guard bad turn2 ids", ["--ids", "97",
                                "--turn2-ids", "97,x"])
gate("H4 bad turn2 ids rejects", r.returncode != 0)

# Probe: turn 1 alone, to construct turn 2 deterministically.
r = run("probe turn1", ["--ids", csv(PP128), "--gen", "32"])
gate("probe rc", r.returncode == 0)
gen1 = gen_ids(r)
gate("probe gen32 no early stop", len(gen1) == 32, f"n={len(gen1)}")
t2 = PP128 + gen1 + PP128[64:80]  # 176 tokens
print(f"turn2_len={len(t2)} gen1={gen1}", flush=True)

# Paired alternating rounds: session vs full-prefill control.
ratios, sess_ms, ctrl_ms = [], [], []
for rnd in range(3):
    order = ["session", "control"] if rnd % 2 == 0 \
        else ["control", "session"]
    got = {}
    for kind in order:
        if kind == "session":
            got[kind] = run(f"r{rnd} session",
                            ["--ids", csv(PP128), "--gen", "32",
                             "--turn2-ids", csv(t2),
                             "--turn2-gen", "32"])
        else:
            got[kind] = run(f"r{rnd} control",
                            ["--ids", csv(t2), "--gen", "32"])
    s, c = got["session"], got["control"]
    gate(f"r{rnd} rc", s.returncode == 0 and c.returncode == 0)
    t0, t1, sl = turn(s, 0), turn(s, 1), session_line(s)
    gate(f"r{rnd} H1 turn1 ids == probe",
         t0 is not None and
         [int(x) for x in t0["gen_ids"].split(",")] == gen1)
    gate(f"r{rnd} H1 turn2 ids == control",
         t1 is not None and
         [int(x) for x in t1["gen_ids"].split(",")] == gen_ids(c),
         f"sess={t1['gen_ids'] if t1 else None} "
         f"ctrl={csv(gen_ids(c))}")
    gate(f"r{rnd} H2 fed/lcp/reuse/suffix",
         sl == {"fed": "159", "lcp": "159", "reuse_next": "159"}
         and t1 is not None and t1["reuse"] == "159"
         and t1["suffix"] == "17",
         f"session={sl} turn1={t1}")
    ct = turn(c, 0)
    sm, cm = float(t1["prefill_ms"]), float(ct["prefill_ms"])
    sess_ms.append(sm); ctrl_ms.append(cm); ratios.append(cm / sm)
    print(f"  r{rnd} prefill_ms session_turn2={sm:.1f} "
          f"control={cm:.1f} ratio={cm/sm:.2f}", flush=True)

med = statistics.median(ratios)
print(f"H3 paired ratios={[f'{x:.2f}' for x in ratios]} "
      f"median={med:.2f} sess_ms={sess_ms} ctrl_ms={ctrl_ms}",
      flush=True)
gate("H3 median prefill ratio >= 3 (gate >=2)", med >= 3,
     f"median={med:.2f}")

# Divergence probe: token 100 changed -> reuse truncates there.
t2d = list(t2)
t2d[100] = 9707 if t2d[100] != 9707 else 9708
s = run("diverge session", ["--ids", csv(PP128), "--gen", "32",
                            "--turn2-ids", csv(t2d),
                            "--turn2-gen", "16"])
c = run("diverge control", ["--ids", csv(t2d), "--gen", "16"])
t1, sl = turn(s, 1), session_line(s)
gate("H2 divergence reuse=100",
     sl is not None and sl["lcp"] == "100"
     and t1 is not None and t1["reuse"] == "100",
     f"session={sl}")
gate("H1 divergence ids == control",
     t1 is not None and
     [int(x) for x in t1["gen_ids"].split(",")] == gen_ids(c))

print("FAILS:", fails if fails else "none", flush=True)
sys.exit(1 if fails else 0)
