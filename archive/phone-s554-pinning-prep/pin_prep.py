#!/usr/bin/env python3
"""s554 phone pinning prep: ggml-only big/little pinning bench.

Design + hypotheses: README.md. Disjoint from s180 (engine arms):
this needs no engine binary and no ids file, because the shipped
engine cannot build on aarch64 yet (s553) while ggml llama-bench
already runs on Jon's realme. Imports s180 topology/probe/parse
helpers read-only from ../bench-s180-phone-pinning/pin_bench.py.

Affinity is belt-and-braces: probed preexec sched_setaffinity
(clipped mask aborts, s180 gate) plus ggml native
-C/--cpu-mask <hex> --cpu-strict 1 when --help advertises it.
Resume is keyed by fingerprint (model/binary sha, mask, threads,
pp/tg), not just (arm, round).

Phone:  python3 pin_prep.py --llama-bench BIN --model MODEL [--rounds 1]
VM:     python3 pin_prep.py --dry-run   (plan only, spawns nothing)
"""
import argparse, hashlib, importlib.util, json, os, platform, re
import shlex, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))

def load_s180(path=None):
    path = path or os.path.join(HERE, "..", "bench-s180-phone-pinning",
                                "pin_bench.py")
    spec = importlib.util.spec_from_file_location("s180_pin_bench", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

S180 = load_s180()

# ---------------------------------------------------------------- arms
def ggml_arms(big, little):
    """All 9 s180 masks as ggml arms (s180 only made 4 ggml arms;
    big1/lit1/lit4/mix6/unp2 are needed for r + straggler today)."""
    base = S180.build_arms(big, little, with_ggml=False)
    return [{"name": "G_" + a["name"], "threads": a["threads"],
             "mask": a["mask"], "kind": "ggml"} for a in base]

def mask_hex(mask):
    v = 0
    for c in mask:
        v |= 1 << c
    return hex(v)

def ggml_cmd(args, arm, native_mask):
    cmd = (shlex.split(args.llama_bench) +
           ["-m", args.model, "-p", str(args.pp), "-n", str(args.tg),
            "-r", "1", "-t", str(arm["threads"]), "-ngl", "0"])
    if native_mask and arm["mask"]:
        cmd += ["-C", mask_hex(arm["mask"]), "--cpu-strict", "1"]
    return cmd

def parse_ggml(txt, pp, tg):
    p = re.search(r"\|\s*pp%d\s*\|\s*([\d.]+)\s*±" % pp, txt)
    t = re.search(r"\|\s*tg%d\s*\|\s*([\d.]+)\s*±" % tg, txt)
    return {"pp": float(p.group(1)) if p else None,
            "tg": float(t.group(1)) if t else None}

# ---------------------------------------------------------------- preflight
ELF_MACHINE = {62: "x86-64", 183: "aarch64", 40: "arm", 243: "riscv64"}

def elf_machine(path):
    try:
        with open(path, "rb") as f:
            head = f.read(20)
    except OSError:
        return None
    if len(head) < 20 or head[:4] != b"\x7fELF":
        return None
    endian = "<" if head[5] == 1 else ">"
    import struct
    code = struct.unpack(endian + "H", head[18:20])[0]
    return ELF_MACHINE.get(code, "machine-%d" % code)

def host_arch():
    m = platform.machine().lower()
    return {"x86_64": "x86-64", "amd64": "x86-64",
            "aarch64": "aarch64", "arm64": "aarch64"}.get(m, m)

def case_candidates(path):
    d, base = os.path.dirname(path) or ".", os.path.basename(path)
    try:
        return sorted(os.path.join(d, n) for n in os.listdir(d)
                      if n.lower() == base.lower() and n != base)
    except OSError:
        return []

def mem_available():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None

def preflight(args):
    """Return (errors, warnings). Errors refuse before any bench."""
    errors, warnings = [], []
    for label, path in (("model", args.model),
                        ("llama-bench", args.llama_bench)):
        if not path:
            errors.append("%s path not given" % label)
            continue
        if path.startswith(("/sdcard", "/storage")):
            warnings.append("%s under %s: noexec storage, move to "
                            "Termux home" % (label, path))
        if not os.path.isfile(path):
            cand = case_candidates(path)
            errors.append("%s not found (exact case): %s%s" %
                          (label, path,
                           ("; case-insensitive candidates: %s" % cand)
                           if cand else ""))
    if errors:
        return errors, warnings
    with open(args.model, "rb") as f:
        if f.read(4) != b"GGUF":
            errors.append("model is not GGUF (bad magic): %s" % args.model)
    mach = elf_machine(shlex.split(args.llama_bench)[0])
    if mach and mach != host_arch():
        errors.append("llama-bench is %s, host is %s: foreign binary, "
                      "refusing to exec-probe it" % (mach, host_arch()))
    elif not mach:
        warnings.append("llama-bench ELF machine unreadable (script?); "
                        "arch unverified")
    avail, msize = mem_available(), os.path.getsize(args.model)
    if avail is not None and avail < max(2 << 30, 3 * msize):
        warnings.append("MemAvailable %.1f GiB < budget %.1f GiB "
                        "(repack copies; Android kills Termux on OOM)"
                        % (avail / 2**30, max(2 << 30, 3 * msize) / 2**30))
    return errors, warnings

def detect_native_mask(llama_bench):
    try:
        out = subprocess.run(shlex.split(llama_bench) + ["--help"],
                             capture_output=True, text=True, timeout=30)
        return "--cpu-mask" in (out.stdout + out.stderr)
    except (OSError, subprocess.TimeoutExpired):
        return False

# ---------------------------------------------------------------- summary
PAIRS = [("G_big1", "G_lit1"), ("G_big2", "G_unp2"), ("G_mix4", "G_unp4"),
         ("G_mix4", "G_big2"), ("G_lit4", "G_mix4"), ("G_mix6", "G_mix4"),
         ("G_all8", "G_mix6"), ("G_all8", "G_mix4")]

def paired_median(by, num, den, metric):
    vals = [by[num][k][metric] / by[den][k][metric]
            for k in sorted(set(by.get(num, {})) & set(by.get(den, {})))
            if by[num][k].get(metric) and by[den][k].get(metric)]
    return (statistics.median(vals), vals) if vals else (None, [])

def straggler_model(r):
    """Equal-static-partition throughput in big-core units, and the
    ratios it predicts. r = little/big per-core rate."""
    def units(n_big, n_lit):
        shares = [1.0 / (n_big + n_lit)] * (n_big + n_lit)
        rates = [1.0] * n_big + [r] * n_lit
        return 1.0 / max(s / rate for s, rate in zip(shares, rates))
    u = {"big2": units(2, 0), "mix4": units(2, 2), "lit4": units(0, 4),
         "mix6": units(2, 4), "all8": units(2, 6)}
    return {"units": u, "mix4/big2": u["mix4"] / u["big2"],
            "lit4/mix4": u["lit4"] / u["mix4"],
            "mix6/mix4": u["mix6"] / u["mix4"],
            "all8/mix6": u["all8"] / u["mix6"]}

def summarize(results, label):
    lines, by = [], {}
    for r in results:
        if r.get("pp") is not None and r.get("rc") == 0:
            by.setdefault(r["arm"], {})[r["round"]] = r
    for arm in sorted(by):
        for metric in ("pp", "tg"):
            vals = [by[arm][k][metric] for k in sorted(by[arm])
                    if by[arm][k].get(metric) is not None]
            if vals:
                lines.append("[%s %s] %s: vals=%s median=%.2f" %
                             (label, arm, metric, vals,
                              statistics.median(vals)))
    med = {}
    for num, den in PAIRS:
        for metric in ("pp", "tg"):
            m, vals = paired_median(by, num, den, metric)
            if m is not None:
                med[(num, den, metric)] = m
                lines.append("[%s paired] %s/%s %s: paired=%s "
                             "paired_median=%.4f" %
                             (label, num, den, metric,
                              [round(v, 4) for v in vals], m))
    # Decision block (s180 rules, ggml arms).
    lines.append("== decision ==")
    r_pp = med.get(("G_lit1", "G_big1", "pp"))
    inv, _ = paired_median(by, "G_lit1", "G_big1", "pp")
    if inv:
        model = straggler_model(inv)
        lines.append("r = lit1/big1 pp = %.4f (H1 wants big1/lit1 "
                     "1.45-2.10)" % inv)
        for key, pair in (("mix4/big2", ("G_mix4", "G_big2")),
                          ("lit4/mix4", ("G_lit4", "G_mix4")),
                          ("mix6/mix4", ("G_mix6", "G_mix4")),
                          ("all8/mix6", ("G_all8", "G_mix6"))):
            got = med.get((pair[0], pair[1], "pp"))
            lines.append("straggler %s pp: model(r)=%.4f measured=%s"
                         % (key, model[key],
                            "%.4f" % got if got else "n/a"))
    pp4 = med.get(("G_mix4", "G_unp4", "pp"))
    tg4 = med.get(("G_mix4", "G_unp4", "tg"))
    if pp4 is not None and tg4 is not None:
        passed = (pp4 >= 1.03 or tg4 >= 1.03) and pp4 >= 0.99 \
            and tg4 >= 0.99
        lines.append("H2 pinning t4: mix4/unp4 pp=%.4f tg=%.4f -> %s "
                     "(line >=1.03 either, no regression >1%%); %s"
                     % (pp4, tg4, "PASS" if passed else "FAIL",
                        "ship --pin flag" if passed else
                        "skip pinning, EAS placement is fine"))
    rounds = sorted({r["round"] for r in results if r.get("rc") == 0})
    if len(rounds) >= 2:
        decays = []
        for arm in by:
            a = by[arm].get(rounds[0], {}).get("pp")
            b = by[arm].get(rounds[-1], {}).get("pp")
            if a and b:
                decays.append(b / a)
        if decays:
            lines.append("H6 thermal decay last/first pp median=%.4f "
                         "(want 0.92-1.00; below -> cooldowns)"
                         % statistics.median(decays))
    return "\n".join(lines) + "\n"

# ---------------------------------------------------------------- main
def fingerprint(args, arm, model_sha, bench_sha):
    raw = json.dumps([model_sha, bench_sha, arm["mask"],
                      arm["threads"], args.pp, args.tg], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--llama-bench", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--pp", type=int, default=128)
    ap.add_argument("--tg", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--arms", default="", help="comma subset of arm names")
    ap.add_argument("--outdir", default=os.path.expanduser("~/s554-out"))
    ap.add_argument("--big", default="", help="override, e.g. 6,7")
    ap.add_argument("--little", default="", help="override, e.g. 0-5")
    ap.add_argument("--sysfs-root", default="/sys/devices/system/cpu")
    ap.add_argument("--cooldown-s", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--label", default="phone")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--probe-only", action="store_true")
    args = ap.parse_args(argv)

    big, little, freq = S180.detect_topology(args.sysfs_root)
    if args.big or args.little:
        big = S180.parse_cpu_list(args.big) if args.big else big
        little = S180.parse_cpu_list(args.little) if args.little else little
    print("topology: big=%s little=%s freq_khz=%s" % (big, little, freq),
          flush=True)
    if not big:
        print("WARNING: single-tier topology; on the 7050 this means "
              "cpufreq sysfs unreadable - pass --big 6,7 --little 0-5.",
              flush=True)
    arms = ggml_arms(big, little)
    if args.arms:
        want = [a.strip() for a in args.arms.split(",") if a.strip()]
        arms = [a for a in arms if a["name"] in want]
        missing = set(want) - {a["name"] for a in arms}
        if missing:
            print("ERROR: unknown/unavailable arms %s" % sorted(missing))
            return 2
    plan = []
    for rnd in range(1, args.rounds + 1):
        order = arms[(rnd - 1) % len(arms):] + arms[:(rnd - 1) % len(arms)] \
            if arms else []
        plan += [(rnd, pos, a) for pos, a in enumerate(order, 1)]
    print("plan: %d arms x %d rounds = %d runs (ggml-only, no engine)"
          % (len(arms), args.rounds, len(plan)))
    for rnd, pos, a in plan:
        print("  r%dp%d %s t=%d mask=%s" %
              (rnd, pos, a["name"], a["threads"], S180.fmt_mask(a["mask"])))
    if args.dry_run:
        print("dry-run: no bench process spawned, nothing written")
        return 0

    errors, warnings = preflight(args)
    for w in warnings:
        print("WARNING: " + w, flush=True)
    if errors:
        for e in errors:
            print("ERROR: " + e)
        return 2
    native = detect_native_mask(args.llama_bench)
    print("ggml native --cpu-mask: %s" %
          ("yes (-C + --cpu-strict 1 on pinned arms)" if native else
           "NO - preexec affinity only, threadpool reset unverified"),
          flush=True)
    for mask in sorted({tuple(a["mask"]) for a in arms if a["mask"]}):
        honored = S180.probe_mask(list(mask))
        print("probe mask=%s honored=%s" %
              (S180.fmt_mask(list(mask)),
               S180.fmt_mask(honored) if honored else "FAILED"),
              flush=True)
        if honored != list(mask):
            print("ERROR: affinity not honored (cpuset clipping?). "
                  "Refusing to bench: a silently-unpinned arm would "
                  "poison every ratio. Foreground Termux, disable "
                  "power saver, retry.")
            return 3
    if args.probe_only:
        print("probe-only: preflight + affinity OK, no bench run")
        return 0

    os.makedirs(args.outdir, exist_ok=True)
    lock = os.path.join(args.outdir, ".lock")
    try:
        os.mkdir(lock)
    except FileExistsError:
        holder = ""
        try:
            holder = open(os.path.join(lock, "holder")).read().strip()
        except OSError:
            pass
        print("ERROR: another s554 run holds %s (%s). Wait or remove "
              "it if stale." % (lock, holder or "holder unknown"))
        return 4
    try:
        with open(os.path.join(lock, "holder"), "w") as f:
            f.write("pid=%d started=%s" %
                    (os.getpid(), time.strftime("%Y-%m-%dT%H:%M:%S")))
        return run_bench(args, arms, plan, big, little, freq, native)
    finally:
        try:
            os.remove(os.path.join(lock, "holder"))
            os.rmdir(lock)
        except OSError:
            pass

def run_bench(args, arms, plan, big, little, freq, native):
    results_path = os.path.join(args.outdir, "results.jsonl")
    model_sha = S180.sha256_file(args.model)
    bench_sha = S180.sha256_file(shlex.split(args.llama_bench)[0])
    fps = {a["name"]: fingerprint(args, a, model_sha, bench_sha)
           for a in arms}
    done, prior = {}, []
    if os.path.exists(results_path):
        for line in open(results_path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            prior.append(r)
            if r.get("rc") == 0 and r.get("pp") is not None \
                    and r.get("fingerprint") == fps.get(r.get("arm")):
                done[(r["arm"], r["round"])] = r
    meta = {"label": args.label, "big": big, "little": little,
            "freq_khz": freq, "rounds": args.rounds, "pp": args.pp,
            "tg": args.tg, "model": args.model,
            "model_sha256": model_sha, "llama_bench": args.llama_bench,
            "llama_bench_sha256": bench_sha, "cpu_mask_native": native,
            "loadavg_start": S180.loadavg(),
            "battery_start": S180.battery(),
            "thermal_start_c": S180.thermal_max_c()}
    print(json.dumps({"meta": meta}), flush=True)
    results = list(done.values())
    todo = [(r, p, a) for r, p, a in plan if (a["name"], r) not in done]
    print("resume: %d done (fingerprint match), %d to run"
          % (len(plan) - len(todo), len(todo)), flush=True)
    walls, last_round = [], None
    for i, (rnd, pos, arm) in enumerate(todo, 1):
        if args.cooldown_s and last_round is not None and rnd != last_round:
            print("cooldown %ds between rounds..." % args.cooldown_s,
                  flush=True)
            time.sleep(args.cooldown_s)
        last_round = rnd
        cmd = ggml_cmd(args, arm, native)
        tag = "r%dp%d_%s" % (rnd, pos, arm["name"])
        out_path = os.path.join(args.outdir, "run_%s.txt" % tag)
        rec = {"arm": arm["name"], "kind": "ggml", "round": rnd,
               "pos": pos, "threads": arm["threads"], "mask": arm["mask"],
               "label": args.label, "fingerprint": fps[arm["name"]],
               "cpu_mask_native": native,
               "load_before": S180.loadavg(),
               "thermal_c": S180.thermal_max_c(),
               "battery": S180.battery()}
        t0 = time.time()
        with open(out_path, "w") as f:
            f.write("$ mask=%s %s\n" % (S180.fmt_mask(arm["mask"]),
                                        " ".join(cmd)))
            f.flush()
            try:
                rc = subprocess.run(
                    cmd, stdout=f, stderr=subprocess.STDOUT,
                    timeout=args.timeout,
                    preexec_fn=S180._setaffinity(arm["mask"])
                    if arm["mask"] else None).returncode
            except subprocess.TimeoutExpired:
                rc = -9
                f.write("\nTIMEOUT\n")
        rec["wall_s"] = round(time.time() - t0, 2)
        rec["rc"] = rc
        rec["load_after"] = S180.loadavg()
        rec.update(parse_ggml(open(out_path).read(), args.pp, args.tg))
        walls.append(rec["wall_s"])
        eta = round(statistics.median(walls) * (len(todo) - i))
        print(json.dumps(rec) + "  [%d/%d eta~%ds]" % (i, len(todo), eta),
              flush=True)
        with open(results_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        results.append(rec)
        if rc != 0 or rec["pp"] is None:
            print("ERROR: %s rc=%d pp=%s - see %s. Stopping; fix and "
                  "re-run (finished arms resume)." % (tag, rc, rec["pp"],
                                                      out_path))
            return 4
    summary = summarize(results, args.label)
    with open(os.path.join(args.outdir, "summary.txt"), "w") as f:
        f.write(summary)
    print(summary)
    return 0

if __name__ == "__main__":
    sys.exit(main())
