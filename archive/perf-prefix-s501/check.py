#!/usr/bin/env python3
"""s501 gates [VM t1]: 3-turn KV prefix reuse identity (f32+f16),
accounting, paired T3 prefill ratio, exact-prefix edge, guards.
Hypotheses in README.md (committed before any run).
Bin /tmp/s501/engine_s501 (build.sh)."""
import os, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BIN = os.environ.get("BIN", "/tmp/s501/engine_s501")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
PP128 = [int(x) for x in open(os.path.join(
    ROOT, "engine-v19-kvauto", "ids_pp128.txt")).read().split()]
assert len(PP128) == 128
PIN_T1 = [198, 32313, 11, 279, 1196, 374, 10161, 911]  # s424 probe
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
    print(f"[{label}] rc={r.returncode} wall_s={time.time()-t0:.1f} "
          f"loadavg={load0[0]:.2f}/{load0[1]:.2f}/{load0[2]:.2f} "
          f"-> {os.getloadavg()[0]:.2f}", flush=True)
    for ln in r.stdout.splitlines():
        if ln.startswith(("turn ", "session ", "timing ")):
            print(f"    {ln}", flush=True)
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
    return r

def csv(ids):
    return ",".join(str(i) for i in ids)

def turns(r):
    out = []
    for ln in r.stdout.splitlines():
        if ln.startswith("turn "):
            d = dict(kv.split("=", 1) for kv in ln.split()[2:]
                     if "=" in kv)
            d["gen"] = [int(x) for x in d["gen_ids"].split(",")] \
                if d.get("gen_ids") else []
            out.append(d)
    return out

def switches(r):
    return [dict(kv.split("=", 1) for kv in ln.split()[1:])
            for ln in r.stdout.splitlines()
            if ln.startswith("session ")]

def acct_ok(r, gen2_len, t3_len):
    # Stop-aware (README amendment): fed2 = 144+len(gen2)-1,
    # suffix always 9 (8 suffix ids + unfed final token).
    fed2 = 144 + gen2_len - 1
    sw, tn = switches(r), turns(r)
    return (sw == [{"fed": "135", "lcp": "135", "reuse_next": "135"},
                   {"fed": str(fed2), "lcp": str(fed2),
                    "reuse_next": str(fed2)}]
            and [(t["reuse"], t["suffix"], t["prompt_len"]) for t in tn]
            == [("0", "128", "128"), ("135", "9", "144"),
                (str(fed2), "9", str(t3_len))]
            and len(tn) == 3 and len(tn[0]["gen"]) == 8
            and len(tn[1]["gen"]) == gen2_len
            and 1 <= len(tn[2]["gen"]) <= 8)

def build_prompts(kv_args, label):
    """Probe T1, then T2 session, to construct T2/T3 prompts."""
    r = run(f"{label} probe T1", kv_args +
            ["--ids", csv(PP128), "--gen", "8"])
    gate(f"{label} probe rc+gen8", r.returncode == 0
         and len(turns(r)) == 1 and len(turns(r)[0]["gen"]) == 8)
    gen1 = turns(r)[0]["gen"]
    t2 = PP128 + gen1 + PP128[64:72]
    r = run(f"{label} probe T1+T2", kv_args +
            ["--ids", csv(PP128), "--gen", "8",
             "--session-ids", csv(t2), "--session-gens", "8"])
    gate(f"{label} probe2 rc+gen lens", r.returncode == 0
         and len(turns(r)) == 2 and len(turns(r)[0]["gen"]) == 8
         and 1 <= len(turns(r)[1]["gen"]) <= 8)
    gen2 = turns(r)[1]["gen"]
    t3 = t2 + gen2 + PP128[80:88]
    print(f"{label} gen1={gen1} gen2={gen2} "
          f"t2_len={len(t2)} t3_len={len(t3)}", flush=True)
    return gen1, gen2, t2, t3

# H6 guards first.
for label, args in [
        ("score+session", ["--ids", "97", "--score",
                           "--session-ids", "97,98"]),
        ("gens mismatch", ["--ids", "97", "--session-ids", "97;98",
                           "--session-gens", "8"]),
        ("gens zero", ["--ids", "97", "--session-ids", "97",
                       "--session-gens", "0"]),
        ("bad ids", ["--ids", "97", "--session-ids", "97,x"])]:
    r = run(f"guard {label}", args)
    gate(f"H6 {label} rejects", r.returncode != 0)

# f32 arm: probes, controls, 3 paired rounds (session3 vs T3 ctrl).
gen1, gen2, t2, t3 = build_prompts([], "f32")
gate("H1 f32 T1 == s424 pin", gen1 == PIN_T1, f"gen1={gen1}")
c2 = run("f32 control T2", ["--ids", csv(t2), "--gen", "8"])
gate("H1 f32 probe T2 gen == control T2",
     turns(c2)[0]["gen"] == gen2,
     f"ctrl={turns(c2)[0]['gen']} sess={gen2}")

ratios = []
for rnd in range(3):
    order = ["session", "control"] if rnd % 2 == 0 \
        else ["control", "session"]
    got = {}
    for kind in order:
        if kind == "session":
            got[kind] = run(f"f32 r{rnd} session3",
                            ["--ids", csv(PP128), "--gen", "8",
                             "--session-ids", csv(t2) + ";" + csv(t3),
                             "--session-gens", "8,8"])
        else:
            got[kind] = run(f"f32 r{rnd} control T3",
                            ["--ids", csv(t3), "--gen", "8"])
    s, c = got["session"], got["control"]
    tn = turns(s)
    gate(f"f32 r{rnd} rc", s.returncode == 0 and c.returncode == 0)
    gate(f"f32 r{rnd} H1 T1/T2/T3 identity",
         len(tn) == 3 and tn[0]["gen"] == PIN_T1
         and tn[1]["gen"] == gen2
         and tn[2]["gen"] == turns(c)[0]["gen"],
         f"sess={[t['gen'] for t in tn]} ctrlT3={turns(c)[0]['gen']}")
    gate(f"f32 r{rnd} H2 accounting", acct_ok(s, len(gen2), len(t3)),
         f"switches={switches(s)}")
    sm = float(tn[2]["prefill_ms"])
    cm = float(turns(c)[0]["prefill_ms"])
    ratios.append(cm / sm)
    print(f"  f32 r{rnd} T3 prefill_ms session={sm:.1f} "
          f"control={cm:.1f} ratio={cm/sm:.2f}", flush=True)

med = statistics.median(ratios)
print(f"H3 paired ratios={[f'{x:.2f}' for x in ratios]} median={med:.2f}",
      flush=True)
gate("H3 median T3 prefill ratio >= 3 (gate >=2)", med >= 3,
     f"median={med:.2f}")

# H5 exact-prefix: T2 == fed tokens (135 ids), gen 4.
fed = PP128 + gen1[:7]
assert len(fed) == 135
s = run("f32 exact-prefix session",
        ["--ids", csv(PP128), "--gen", "8",
         "--session-ids", csv(fed), "--session-gens", "4"])
c = run("f32 exact-prefix control", ["--ids", csv(fed), "--gen", "4"])
tn, sw = turns(s), switches(s)
gate("H5 lcp=135 reuse=134 suffix=1",
     sw == [{"fed": "135", "lcp": "135", "reuse_next": "134"}]
     and len(tn) == 2 and tn[1]["reuse"] == "134"
     and tn[1]["suffix"] == "1", f"switches={sw} turns={tn}")
gate("H5 gen4 == control",
     len(tn) == 2 and tn[1]["gen"] == turns(c)[0]["gen"]
     and len(tn[1]["gen"]) == 4,
     f"sess={tn[1]['gen'] if len(tn) > 1 else None} "
     f"ctrl={turns(c)[0]['gen']}")

# H4 f16 arm: own probes/prompts, session3 vs f16 controls.
g1, g2, ft2, ft3 = build_prompts(["--kv", "f16"], "f16")
fc2 = run("f16 control T2", ["--kv", "f16", "--ids", csv(ft2),
                             "--gen", "8"])
fc3 = run("f16 control T3", ["--kv", "f16", "--ids", csv(ft3),
                             "--gen", "8"])
s = run("f16 session3", ["--kv", "f16", "--ids", csv(PP128),
                         "--gen", "8",
                         "--session-ids", csv(ft2) + ";" + csv(ft3),
                         "--session-gens", "8,8"])
tn = turns(s)
gate("H4 f16 rc", s.returncode == 0 and fc2.returncode == 0
     and fc3.returncode == 0)
gate("H4 f16 T2/T3 identity vs f16 controls",
     len(tn) == 3 and tn[0]["gen"] == g1 and tn[1]["gen"] == g2
     and tn[1]["gen"] == turns(fc2)[0]["gen"]
     and tn[2]["gen"] == turns(fc3)[0]["gen"],
     f"sess={[t['gen'] for t in tn]} "
     f"ctrlT2={turns(fc2)[0]['gen']} ctrlT3={turns(fc3)[0]['gen']}")
gate("H4 f16 accounting == H2", acct_ok(s, len(g2), len(ft3)), f"switches={switches(s)}")
if len(tn) == 3:
    print(f"  f16 T3 prefill_ms session={tn[2]['prefill_ms']} "
          f"control={turns(fc3)[0]['prefill_ms']} "
          f"ratio={float(turns(fc3)[0]['prefill_ms'])/float(tn[2]['prefill_ms']):.2f} "
          f"(single pair, informational)", flush=True)

print("FAILS:", fails if fails else "none", flush=True)
sys.exit(1 if fails else 0)
