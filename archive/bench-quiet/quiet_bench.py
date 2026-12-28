#!/usr/bin/env python3
"""Quiet-VM paired re-bench: engine-v17 vs v18/v19 candidates [VM t1].

The v18 candidates were benched under sibling contention (loadavg
4-10 on 4 vCPU); paired ratios swung more than their sub-1%
ceilings. This harness re-runs them only on a quiet machine:

  * loadavg gate: refuses (exit 3) while 1-min loadavg > --max-load
    (default 1.5); --wait SECONDS polls instead of refusing.
    Admission (start + before every round) requires loadavg1
    <= --max-load sustained for --sustain SECONDS (default 60,
    sampled every 5 s; any breach resets the window) — a
    transient dip admitted a whole contended round in s227.
    Within a round the gate is re-checked instantly before and
    after every run; a breach aborts (exit 3, no summary) rather
    than waiting mid-round or producing quotable numbers.
  * sequential, pinned: one contender at a time, taskset -c $CPU.
  * interleaved rounds with rotating order; claim = paired
    same-round, same-mode ratio vs v17 (median [min, max]).
  * gen_sha gate: each candidate's gen ids must be single-valued
    across its runs and, at pp128/gen128, exactly its expected sha
    (6f9867799d6f bit-identical candidates; v19-kvf16 numerics
    changed, 4a9dee8c4031).
  * builds: generic unproved build of each dir's committed
    engine.rt with the pinned compiler into bench-quiet/bin/
    (gitignored); zero `simplify` notes required, except a
    candidate's known-note allowance (v19-kvf16: 1, from s149).
    --build forces
    rebuild; default builds only missing/stale binaries.
    Note: per-dir build.sh also runs transform.py first; the
    committed engine.rt is its output, so building it directly
    is equivalent and avoids stale hardcoded paths (engine-v17).

Usage:
  python3 quiet_bench.py [--candidates a,b] [--rounds 7] [--gen 128]
      [--modes rep|orig|both] [--cpu 3] [--max-load 1.5]
      [--wait 3600] [--sustain 60] [--build] [--dry-run]
      [--force] [--selftest]
Exit: 0 ok, 2 usage/build/run error, 3 load gate, 4 gen_sha gate.
"""
import argparse
import contextlib
import hashlib
import io
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BIN = os.path.join(HERE, "bin")
RUNS = os.path.join(HERE, "runs")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
RATTLE_ROOT = os.environ.get(
    "OPENRATTLE_ROOT",
    os.path.expanduser("~/workspace/openrattle-01736db1/rattle"))
EXPECTED_GEN_SHA = "6f9867799d6f"  # pp128/gen128 greedy, all v18 gates

# name -> spec. v17 is the paired baseline. sha = expected
# pp128/gen128 gen_sha; simplify_max = known simplify-note
# allowance; cpus/args override pinning/flags (parload load
# threads need >1 CPU; its pp/dec are context, load is claim).
def _spec(dir_, note, sha=EXPECTED_GEN_SHA, simplify_max=0,
          cpus=None, args=()):
    return {"dir": dir_, "note": note, "sha": sha,
            "simplify_max": simplify_max, "cpus": cpus,
            "args": list(args)}


CANDIDATES = {
    "v17": _spec("engine-v17", "baseline"),
    "fusedrope": _spec("engine-v18-fusedrope",
                       "ceil 1.62% pp / 1.01% dec, expect ~0.3-0.6%"),
    "argmax": _spec("engine-v18-argmax", "ceil ~0.2% dec"),
    "simdquant": _spec("engine-v18-simdquant",
                       "micro 1.11x quantizer; engine expect <=0.4%"),
    "i16fix": _spec("engine-v18-i16fix",
                    "correctness fix, expect ~0%"),
    "fusedgateup": _spec("engine-v18-fusedgateup",
                         "traffic ceil ~0.03%, expect ~0%"),
    "fusedswiglu": _spec("engine-v18-fusedswiglu",
                         "do-not-ship control, expect negative pp"),
    "v19topk": _spec("engine-v19-topk",
                     "stack i16fix+fusedrope+argmax+simdquant+topk; "
                     "greedy ceil ~sum of parts, temp gain not "
                     "measured by this greedy harness"),
    "v19kvf16": _spec("engine-v19-kvf16",
                      "v19topk + KV f16, numerics changed; KV "
                      "114688 B/tok, short-ctx dec neutrality is "
                      "the claim",
                      sha="4a9dee8c4031", simplify_max=1),
    "parload": _spec("engine-v18-parload",
                     "parallel load t4, load_s ratio is claim "
                     "[VM t4 load]; pp/dec context only",
                     cpus="3,1,2,0", args=["--load-threads", "4"]),
    # s250: promotion-shaped candidate, both --kv modes.
    # --load-threads 1 keeps pp/dec a clean [VM t1] claim and
    # prices the parload t1 concat path in load_s.
    "fullkvf32": _spec("engine-v19-full-kvflag",
                       "v19-full + --kv f32 (default numerics, "
                       "bit-identical); guards+parload-t1 cost "
                       "is the claim",
                       simplify_max=1,
                       args=["--kv", "f32",
                             "--load-threads", "1"]),
    "fullkvf16": _spec("engine-v19-full-kvflag",
                       "v19-full + --kv f16, numerics changed; "
                       "short-ctx dec neutrality + half KV "
                       "bytes (114688 B/tok) is the claim",
                       sha="4a9dee8c4031", simplify_max=1,
                       args=["--kv", "f16",
                             "--load-threads", "1"]),
    # s266: final combine-strict candidate, both --kv modes.
    "combinef32": _spec("engine-v19-full-combine-strict",
                       "full-combine+strict --kv f32 (default "
                       "numerics, bit-identical); final-candidate "
                       "guards+parload2-t1 cost is the claim",
                       simplify_max=1,
                       args=["--kv", "f32",
                             "--load-threads", "1"]),
    "combinef16": _spec("engine-v19-full-combine-strict",
                       "full-combine+strict --kv f16, numerics "
                       "changed; short-ctx dec neutrality + half "
                       "KV bytes (114688 B/tok) is the claim",
                       sha="4a9dee8c4031", simplify_max=1,
                       args=["--kv", "f16",
                             "--load-threads", "1"]),
    # s296: optstrict-kvguard candidate, both --kv modes.
    "optstrictf32": _spec("engine-v19-optstrict-kvguard",
                       "combine-strict+opt-strict+kv16-guard "
                       "--kv f32, bit-identical; guard cost "
                       "is the claim",
                       simplify_max=1,
                       args=["--kv", "f32",
                             "--load-threads", "1"]),
    "optstrictf16": _spec("engine-v19-optstrict-kvguard",
                       "same dir --kv f16, numerics changed; "
                       "kv16 mask+select cost / short-ctx "
                       "neutrality is the claim",
                       sha="4a9dee8c4031", simplify_max=1,
                       args=["--kv", "f16",
                             "--load-threads", "1"]),
    # s298: parload2 disjoint-slice load, t1/t2/t4; paired
    # load_s ratio is claim, pp/dec context (t2/t4 pinned wider).
    "parload2t1": _spec("engine-v18-parload2",
                     "parload2 --load-threads 1, serial fill; "
                     "t1 no-concat load cost is claim [VM t1]",
                     args=["--load-threads", "1"]),
    "parload2t2": _spec("engine-v18-parload2",
                     "parload2 --load-threads 2 [VM t2 load]",
                     cpus="3,1", args=["--load-threads", "2"]),
    "parload2": _spec("engine-v18-parload2",
                     "parload2 --load-threads 4 [VM t4 load]",
                     cpus="3,1,2,0", args=["--load-threads", "4"]),
    # s320/s322: kvauto candidate (shapepolicy + --kv auto
    # T=4096); auto resolves f32 at this cap, f16 explicit,
    # t2/t4 load claim.
    "kvauto": _spec("engine-v19-kvauto",
                       "shapepolicy+--kv auto (cap<T4096 -> f32), "
                       "bit-identical; decode neutrality is claim",
                       simplify_max=1,
                       args=["--kv", "auto",
                             "--load-threads", "1"]),
    "kvautof16": _spec("engine-v19-kvauto",
                       "same dir --kv f16, numerics changed; "
                       "short-ctx f16 cost is claim",
                       sha="4a9dee8c4031", simplify_max=1,
                       args=["--kv", "f16",
                             "--load-threads", "1"]),
    "kvautot2": _spec("engine-v19-kvauto",
                     "kvauto --kv auto --load-threads 2 "
                     "[VM t2 load]",
                     simplify_max=1, cpus="3,1",
                     args=["--kv", "auto",
                           "--load-threads", "2"]),
    "kvautot4": _spec("engine-v19-kvauto",
                     "kvauto --kv auto --load-threads 4 "
                     "[VM t4 load]",
                     simplify_max=1, cpus="3,1,2,0",
                     args=["--kv", "auto",
                           "--load-threads", "4"]),
}
MODES = {"rep": ["--chunk", "128"],
         "orig": ["--prefill", "orig-drop", "--chunk", "64"]}


def build(name):
    src_dir = CANDIDATES[name]["dir"]
    src = os.path.join(ROOT, src_dir, "engine.rt")
    out = os.path.join(BIN, f"engine_{name}")
    os.makedirs(BIN, exist_ok=True)
    if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(src):
        return out
    crate = f"engine_{name}"
    libs = ("core,os,access,heap,global,alloc,std,mapped")
    args = [os.path.join(RATTLE_ROOT, "build/rattle"), "build",
            "--unproved", "-O3", "--threads", "2",
            "--crate-name", crate, "--output", out,
            "--library-crates", libs,
            "core=library/core/src/lib.rt",
            "os=library/os/src/lib.rt,core",
            "access=library/access/src/lib.rt,core,os",
            "heap=library/heap/src/lib.rt,core,access,os",
            "global=library/global/src/lib.rt,core",
            "alloc=library/alloc/src/lib.rt,core,global",
            "std=library/std/src/lib.rt,core,access,alloc,global,heap,os",
            "mapped=library/mapped/src/lib.rt,core",
            f"{crate}={src},core,std,mapped"]
    print(f"build {name} ...", flush=True)
    r = subprocess.run(args, cwd=RATTLE_ROOT,
                       capture_output=True, text=True)
    log = os.path.join(BIN, f"build_{name}.log")
    open(log, "w").write(r.stdout + r.stderr)
    if r.returncode != 0:
        sys.exit(f"build {name} failed rc={r.returncode}, see {log}")
    notes = (r.stdout + r.stderr).count("simplify")
    if notes > CANDIDATES[name]["simplify_max"]:
        sys.exit(f"build {name}: {notes} simplify notes > allowance "
                 f"{CANDIDATES[name]['simplify_max']}, see {log}")
    return out


def gate(max_load, wait_s, force, sustain_s=60.0, poll_s=5.0,
         load_fn=None, now_fn=None, sleep_fn=None):
    """Admission gate: loadavg1 <= max_load sustained sustain_s.

    wait_s bounds time to first become quiet; the sustain window
    is added on top (deadline = start + wait_s + sustain_s), so
    --wait 0 still observes a full quiet window. Any sample above
    max_load resets the window. Exits 3 on timeout. The *_fn
    hooks exist for --selftest's fake clock/load sequences.
    """
    load_fn = load_fn or (lambda: os.getloadavg()[0])
    now_fn = now_fn or time.time
    sleep_fn = sleep_fn or time.sleep
    if force:
        print(f"load gate: loadavg1={load_fn():.2f} "
              f"(FORCED, numbers not quotable)")
        return
    deadline = now_fn() + wait_s + sustain_s
    quiet_since = None
    while True:
        load, now = load_fn(), now_fn()
        if load <= max_load:
            if quiet_since is None:
                quiet_since = now
            if now - quiet_since >= sustain_s:
                print(f"load gate: loadavg1={load:.2f} <= {max_load} "
                      f"sustained {sustain_s:.0f}s")
                return
        else:
            if quiet_since is not None:
                print(f"load gate: loadavg1={load:.2f} > {max_load}; "
                      f"sustain window reset")
            quiet_since = None
        if now >= deadline:
            print(f"load gate: loadavg1={load:.2f}, no {sustain_s:.0f}s "
                  f"window <= {max_load}; refusing to bench "
                  f"(use --wait to defer)")
            sys.exit(3)
        sleep_fn(min(poll_s, max(0.1, deadline - now)))


def gate_check(max_load, force, where, load_fn=None):
    """Instant intra-round re-check: breach aborts, never waits.

    Waiting mid-round would break same-round pairing, so a busy
    spell discards the whole run (exit 3, no summary) instead.
    """
    if force:
        return
    load = (load_fn or (lambda: os.getloadavg()[0]))()
    if load > max_load:
        print(f"load gate: loadavg1={load:.2f} > {max_load} {where}; "
              f"aborting, numbers discarded (rerun when quiet)")
        sys.exit(3)


def parse_run(text):
    gen, pp, dec, load = [], None, None, None
    for ln in text.splitlines():
        if ln.startswith("gen "):
            gen.append(ln.split()[2])
        elif ln.startswith("timing "):
            kv = dict(p.split("=", 1) for p in ln.split()[1:] if "=" in p)
            pp, dec = float(kv["prefill_tok_s"]), float(kv["decode_tok_s"])
        elif ln.startswith("weights "):
            kv = dict(p.split("=", 1) for p in ln.split()[1:] if "=" in p)
            load = float(kv["load_s"])
    sha = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
    return sha, pp, dec, load


def summarize(results, names, modes):
    """results[(name,mode,round)] = (pp, dec, load_s). Table lines."""
    lines = ["| candidate | mode | pp tok/s med | dec tok/s med | "
             "load_s med | paired pp vs v17 med [min,max] | "
             "paired dec vs v17 med [min,max] | "
             "paired load vs v17 med [min,max] |",
             "|---|---|---|---|---|---|---|---|"]
    for mode in modes:
        rounds = sorted({r for (_, m, r) in results if m == mode})
        for name in names:
            pp = [results[(name, mode, r)][0] for r in rounds]
            dec = [results[(name, mode, r)][1] for r in rounds]
            load = [results[(name, mode, r)][2] for r in rounds]
            if name == "v17":
                pr = dr = lr = "1.000 (base)"
            else:
                def paired(i):
                    rs = [results[(name, mode, r)][i]
                          / results[("v17", mode, r)][i] for r in rounds]
                    return (f"{statistics.median(rs):.3f} "
                            f"[{min(rs):.3f},{max(rs):.3f}]")
                pr, dr, lr = paired(0), paired(1), paired(2)
            lines.append(f"| {name} | {mode} | {statistics.median(pp):.2f} | "
                         f"{statistics.median(dec):.2f} | "
                         f"{statistics.median(load):.3f} | {pr} | {dr} | {lr} |")
    return lines


def selftest():
    sha, pp, dec, load = parse_run(
        "weights mode=repack load_s=1.25\n"
        "gen 0 198\ngen 1 32313\n"
        "timing prefill_tok_s=64.0 decode_tok_s=28.0\n")
    assert (pp, dec, load) == (64.0, 28.0, 1.25) and len(sha) == 12
    # every candidate dir exists; kvf16 sha/simplify allowance pinned
    for n, spec in CANDIDATES.items():
        assert os.path.exists(os.path.join(ROOT, spec["dir"],
                                           "engine.rt")), n
    assert CANDIDATES["v19kvf16"]["sha"] == "4a9dee8c4031"
    assert CANDIDATES["v19kvf16"]["simplify_max"] == 1
    assert CANDIDATES["parload"]["args"] == ["--load-threads", "4"]
    assert CANDIDATES["fullkvf32"]["sha"] == EXPECTED_GEN_SHA
    assert CANDIDATES["fullkvf16"]["sha"] == "4a9dee8c4031"
    assert CANDIDATES["fullkvf32"]["simplify_max"] == 1
    assert CANDIDATES["fullkvf16"]["simplify_max"] == 1
    assert CANDIDATES["combinef32"]["sha"] == EXPECTED_GEN_SHA
    assert CANDIDATES["combinef16"]["sha"] == "4a9dee8c4031"
    assert CANDIDATES["combinef32"]["simplify_max"] == 1
    assert CANDIDATES["combinef16"]["simplify_max"] == 1
    assert CANDIDATES["combinef32"]["dir"] == \
        "engine-v19-full-combine-strict"
    assert CANDIDATES["optstrictf32"]["sha"] == EXPECTED_GEN_SHA
    assert CANDIDATES["optstrictf16"]["sha"] == "4a9dee8c4031"
    assert CANDIDATES["optstrictf32"]["simplify_max"] == 1
    assert CANDIDATES["optstrictf16"]["simplify_max"] == 1
    assert CANDIDATES["optstrictf32"]["dir"] == \
        "engine-v19-optstrict-kvguard"
    assert CANDIDATES["parload2"]["args"] == ["--load-threads", "4"]
    assert CANDIDATES["parload2t1"]["args"] == ["--load-threads", "1"]
    assert CANDIDATES["kvauto"]["sha"] == EXPECTED_GEN_SHA
    assert CANDIDATES["kvautof16"]["sha"] == "4a9dee8c4031"
    assert CANDIDATES["kvauto"]["simplify_max"] == 1
    assert CANDIDATES["kvauto"]["dir"] == "engine-v19-kvauto"
    assert CANDIDATES["kvauto"]["args"] == ["--kv", "auto",
                                            "--load-threads", "1"]
    assert CANDIDATES["kvautot2"]["args"][-1] == "2"
    assert CANDIDATES["kvautot4"]["args"][-1] == "4"
    res = {("v17", "rep", 1): (60.0, 30.0, 2.0),
           ("v17", "rep", 2): (62.0, 29.0, 2.0),
           ("x", "rep", 1): (66.0, 30.0, 1.0),
           ("x", "rep", 2): (62.0, 31.9, 1.0)}
    lines = summarize(res, ["v17", "x"], ["rep"])
    assert "1.050 [1.000,1.100]" in lines[3], lines
    assert "1.050 [1.000,1.100]" in lines[3]  # dec: 1.0, 1.1 -> med 1.05
    assert "0.500 [0.500,0.500]" in lines[3]  # paired load halved
    # sustained gate (prints suppressed): transient dip then
    # breach resets window; admit only after full quiet span
    def fake_gate(loads, wait_s, sustain_s):
        clock, seq = [0.0], iter(loads)
        with contextlib.redirect_stdout(io.StringIO()):
            gate(1.5, wait_s, False, sustain_s=sustain_s, poll_s=5.0,
                 load_fn=lambda: next(seq), now_fn=lambda: clock[0],
                 sleep_fn=lambda s: clock.__setitem__(0, clock[0] + s))
        return clock[0]
    # quiet 0..55, breach at 60, quiet 65..125 -> admit at 125
    assert fake_gate([1.0] * 12 + [9.0] + [1.0] * 13, 600, 60) == 125.0
    # busy then quiet: wait covers becoming quiet, sustain on top
    assert fake_gate([9.0, 9.0] + [1.0] * 3, 100, 10) == 20.0
    # sustain 0 = old instant admission
    assert fake_gate([1.0], 0, 0) == 0.0
    # never sustained within wait+sustain -> exit 3
    try:
        fake_gate([1.0, 9.0] * 20, 0, 60)
        raise AssertionError("gate admitted without sustained quiet")
    except SystemExit as e:
        assert e.code == 3
    # per-run re-check: quiet passes, breach aborts exit 3, force ok
    with contextlib.redirect_stdout(io.StringIO()):
        gate_check(1.5, False, "test", load_fn=lambda: 1.5)
        gate_check(1.5, True, "test", load_fn=lambda: 99.0)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            gate_check(1.5, False, "test", load_fn=lambda: 1.51)
        raise AssertionError("gate_check admitted breach")
    except SystemExit as e:
        assert e.code == 3
    print("selftest PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=",".join(CANDIDATES))
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--modes", choices=["rep", "orig", "both"], default="rep")
    ap.add_argument("--cpu", default="3")
    ap.add_argument("--max-load", type=float, default=1.5)
    ap.add_argument("--wait", type=float, default=0)
    ap.add_argument("--sustain", type=float, default=60.0,
                    help="seconds loadavg1 must stay <= --max-load "
                         "for admission (0 = instant, pre-s242)")
    ap.add_argument("--build", action="store_true", help="force rebuild")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="bypass load gate (numbers not quotable)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    names = a.candidates.split(",")
    unknown = [n for n in names if n not in CANDIDATES]
    if unknown or "v17" not in names:
        sys.exit(f"candidates must include v17 and be in {list(CANDIDATES)}; "
                 f"unknown={unknown}")
    modes = ["rep", "orig"] if a.modes == "both" else [a.modes]
    print(f"plan: candidates={names} modes={modes} rounds={a.rounds} "
          f"pp128 gen={a.gen} cpu={a.cpu} [VM t1]")
    for n in names:
        print(f"  {n}: {CANDIDATES[n]['dir']} ({CANDIDATES[n]['note']})")
    gate(a.max_load, a.wait, a.force, sustain_s=a.sustain)
    if a.dry_run:
        print("dry-run: gate passed, not building/running")
        return
    if a.build:
        for n in names:
            p = os.path.join(BIN, f"engine_{n}")
            if os.path.exists(p):
                os.remove(p)
    exes = {n: build(n) for n in names}
    ids = ",".join(open(os.path.join(
        ROOT, "engine-v17", "ids_pp128.txt")).read().split())
    assert len(ids.split(",")) == 128
    os.makedirs(RUNS, exist_ok=True)
    results, shas = {}, {}
    for rnd in range(1, a.rounds + 1):
        # sustained re-admission each round (builds/prior round
        # pollute loadavg); intra-round breach aborts below
        gate(a.max_load, a.wait, a.force, sustain_s=a.sustain)
        order = names[rnd - 1:] + names[:rnd - 1]
        for name in order:
            for mode in modes:
                gate_check(a.max_load, a.force,
                           f"before r{rnd} {name} {mode}")
                out = os.path.join(RUNS, f"{name}_{mode}_r{rnd}.txt")
                spec = CANDIDATES[name]
                cmd = ["taskset", "-c", spec["cpus"] or a.cpu,
                       exes[name], MODEL, "--ids", ids,
                       "--gen", str(a.gen)] + MODES[mode] + spec["args"]
                with open(out, "w") as f:
                    rc = subprocess.run(cmd, stdout=f,
                                        stderr=subprocess.STDOUT).returncode
                if rc != 0:
                    sys.exit(f"run {name} {mode} r{rnd} rc={rc}, see {out}")
                # contention arriving during the run shows up in
                # loadavg1 by its end; discard rather than quote
                gate_check(a.max_load, a.force,
                           f"after r{rnd} {name} {mode}")
                sha, pp, dec, load = parse_run(open(out).read())
                if load is None:
                    sys.exit(f"run {name} {mode} r{rnd}: no load_s, see {out}")
                shas.setdefault(name, set()).add(sha)
                results[(name, mode, rnd)] = (pp, dec, load)
                print(f"r{rnd} {name} {mode}: pp={pp:.2f} dec={dec:.2f} "
                      f"load_s={load:.3f} gen_sha={sha} "
                      f"loadavg1={os.getloadavg()[0]:.2f}")
    for name in names:
        if len(shas[name]) != 1:
            print(f"GEN_SHA GATE FAIL: {name} divergent {sorted(shas[name])}")
            sys.exit(4)
        sha = next(iter(shas[name]))
        if a.gen == 128 and sha != CANDIDATES[name]["sha"]:
            print(f"GEN_SHA GATE FAIL: {name} {sha} != expected "
                  f"{CANDIDATES[name]['sha']}")
            sys.exit(4)
    print("\ngen_sha per-candidate single-valued PASS [VM t1]: "
          + ", ".join(f"{n}={next(iter(shas[n]))}" for n in names))
    print("\n".join(summarize(results, names, modes)))


if __name__ == "__main__":
    main()
