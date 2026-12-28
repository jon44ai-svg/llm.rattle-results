#!/usr/bin/env python3
"""s180 phone big/little pinning bench (design + hypotheses: README.md).

Stdlib only, no taskset dependency: affinity via os.sched_setaffinity
in preexec_fn (inherited by engine worker threads). Every mask is
probed before use; if the OS honors a different mask than requested
(Android cpuset clipping), the arm aborts instead of silently
benching unpinned. Results append to results.jsonl and completed
(arm, round) pairs are skipped on re-run (resume).

Phone:  python3 pin_bench.py --engine-bin BIN --model MODEL \
            --ids-file ids_pp128.txt --outdir ~/s180-out [--rounds 1]
VM:     python3 pin_bench.py --dry-run   (plan + probes only)
"""
import argparse, hashlib, json, os, re, shlex, shutil, statistics
import subprocess, sys, time

# ---------------------------------------------------------------- topology
def parse_cpu_list(s):
    out = []
    for part in s.strip().split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))

def fmt_mask(mask):
    return ",".join(str(c) for c in mask) if mask else "-"

def detect_topology(sysfs="/sys/devices/system/cpu"):
    """Return (big, little, freq_khz_by_cpu). Big = highest max_freq
    tier; single tier (or no cpufreq data) -> big=[], little=all."""
    freq = {}
    try:
        names = sorted(os.listdir(sysfs))
    except OSError:
        names = []
    for name in names:
        m = re.fullmatch(r"cpu(\d+)", name)
        if not m:
            continue
        cpu = int(m.group(1))
        for rel in ("cpufreq/cpuinfo_max_freq", "cpufreq/scaling_max_freq"):
            try:
                with open(os.path.join(sysfs, name, rel)) as f:
                    freq[cpu] = int(f.read().strip())
                break
            except (OSError, ValueError):
                continue
    if not freq:
        n = os.cpu_count() or 1
        return [], list(range(n)), {}
    tiers = sorted(set(freq.values()))
    if len(tiers) == 1:
        return [], sorted(freq), freq
    big = sorted(c for c, f in freq.items() if f == tiers[-1])
    little = sorted(c for c, f in freq.items() if f != tiers[-1])
    return big, little, freq

def build_arms(big, little, with_ggml=False):
    """Engine arms from topology; arms whose mask duplicates an
    earlier arm (or that the topology cannot form) are dropped."""
    allc = sorted(big + little)
    cand = []
    if big and little:
        cand += [("big1", 1, big[:1]), ("lit1", 1, little[:1])]
        if len(big) >= 2:
            cand.append(("big2", 2, big[:2]))
        cand.append(("unp2", 2, None))
        if len(big) >= 2 and len(little) >= 2:
            cand.append(("mix4", 4, sorted(little[:2] + big[:2])))
        cand.append(("unp4", 4, None))
        if len(little) >= 4:
            cand.append(("lit4", 4, little[:4]))
        if len(big) >= 2 and len(little) >= 4:
            cand.append(("mix6", 6, sorted(little[:4] + big[:2])))
        cand.append(("all8", len(allc), allc))
    else:  # homogeneous: pinning question is moot, scheduler arms only
        cand = [("unp1", 1, None), ("unp2", 2, None), ("unp4", 4, None)]
    arms, seen = [], set()
    for name, threads, mask in cand:
        key = (threads, tuple(mask) if mask else None)
        if key in seen:
            continue
        seen.add(key)
        arms.append({"name": name, "threads": threads, "mask": mask,
                     "kind": "engine"})
    if with_ggml:
        for src in ("big2", "unp4", "mix4", "all8"):
            base = next((a for a in arms if a["name"] == src), None)
            if base:
                arms.append({"name": "G_" + src, "threads": base["threads"],
                             "mask": base["mask"], "kind": "ggml"})
    return arms

# ---------------------------------------------------------------- affinity
def _setaffinity(mask):
    def preexec():
        os.sched_setaffinity(0, set(mask))
    return preexec

def probe_mask(mask):
    """Spawn a child under mask, read back its Cpus_allowed_list.
    Returns honored mask list, or None if probing failed."""
    code = ("import re;"
            "print(re.search(r'Cpus_allowed_list:\\s*(\\S+)',"
            "open('/proc/self/status').read()).group(1))")
    try:
        out = subprocess.run([sys.executable, "-c", code],
                             capture_output=True, text=True, timeout=30,
                             preexec_fn=_setaffinity(mask) if mask else None)
        if out.returncode != 0:
            return None
        return parse_cpu_list(out.stdout.strip())
    except (OSError, subprocess.TimeoutExpired, subprocess.SubprocessError):
        return None  # incl. preexec affinity failure (invalid/clipped mask)

# ---------------------------------------------------------------- parsing
def parse_engine(txt):
    m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) "
                  r"prefill_tok_s=([\d.]+) decode_steps=(\d+) "
                  r"decode_s=([\d.]+) decode_tok_s=([\d.]+)", txt)
    gen = [l.split()[2] for l in txt.splitlines()
           if l.startswith("gen ") and len(l.split()) >= 3]
    return {"pp": float(m.group(3)) if m else None,
            "tg": float(m.group(6)) if m else None,
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
                       if gen else None,
            "gen_n": len(gen)}

def parse_ggml(txt):
    pp = re.search(r"\|\s*pp128\s*\|\s*([\d.]+)\s*±", txt)
    tg = re.search(r"\|\s*tg128\s*\|\s*([\d.]+)\s*±", txt)
    return {"pp": float(pp.group(1)) if pp else None,
            "tg": float(tg.group(1)) if tg else None,
            "gen_sha": None, "gen_n": None}

# ---------------------------------------------------------------- helpers
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()

def loadavg():
    try:
        return open("/proc/loadavg").read().split()[:3]
    except OSError:
        return None

def thermal_max_c():
    best = None
    base = "/sys/class/thermal"
    try:
        zones = os.listdir(base)
    except OSError:
        return None
    for z in zones:
        try:
            v = int(open(os.path.join(base, z, "temp")).read().strip())
        except (OSError, ValueError):
            continue
        c = v / 1000.0 if v > 1000 else float(v)
        if 0 < c < 150:
            best = c if best is None else max(best, c)
    return best

def battery():
    exe = shutil.which("termux-battery-status")
    if not exe:
        return None
    try:
        out = subprocess.run([exe], capture_output=True, text=True, timeout=10)
        d = json.loads(out.stdout)
        return {"percentage": d.get("percentage"),
                "temperature": d.get("temperature"),
                "status": d.get("status")}
    except Exception:
        return None

def engine_cmd(args, arm):
    return (shlex.split(args.engine_bin) +
            [args.model, "--ids", args.ids, "--gen", str(args.gen),
             "--prefill", "orig-drop", "--chunk", "64",
             "--load-threads", "1", "--threads", str(arm["threads"])] +
            shlex.split(args.extra_engine_args))

def ggml_cmd(args, arm):
    return (shlex.split(args.llama_bench) +
            ["-m", args.model, "-p", "128", "-n", "128", "-r", "1",
             "-t", str(arm["threads"]), "-ngl", "0"])

PAIRS = [("big1", "lit1"), ("big2", "unp2"), ("mix4", "unp4"),
         ("mix4", "big2"), ("lit4", "mix4"), ("mix6", "mix4"),
         ("all8", "mix6"), ("all8", "mix4"),
         ("G_mix4", "G_unp4"), ("G_all8", "G_mix4")]

def summarize(results, label):
    lines = []
    by = {}
    for r in results:
        if r.get("pp") is not None and r.get("rc") == 0:
            by.setdefault(r["arm"], {})[r["round"]] = r
    for arm in sorted(by):
        for metric in ("pp", "tg"):
            vals = [by[arm][k][metric] for k in sorted(by[arm])
                    if by[arm][k].get(metric) is not None]
            if vals:
                lines.append(f"[{label} {arm}] {metric}: vals={vals} "
                             f"median={statistics.median(vals):.2f}")
    for num, den in PAIRS:
        if num not in by or den not in by:
            continue
        for metric in ("pp", "tg"):
            paired = [round(by[num][k][metric] / by[den][k][metric], 4)
                      for k in sorted(set(by[num]) & set(by[den]))
                      if by[num][k].get(metric) and by[den][k].get(metric)]
            if paired:
                lines.append(f"[{label} paired] {num}/{den} {metric}: "
                             f"paired={paired} "
                             f"paired_median={statistics.median(paired):.4f}")
    shas = sorted({r["gen_sha"] for r in results if r.get("gen_sha")})
    lines.append(f"gen_sha set: {shas}  (H1 wants exactly one)")
    return "\n".join(lines) + "\n"

# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine-bin", default="")
    ap.add_argument("--llama-bench", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--ids-file", default="")
    ap.add_argument("--ids", default="")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--arms", default="", help="comma subset of arm names")
    ap.add_argument("--outdir", default=os.path.expanduser("~/s180-out"))
    ap.add_argument("--big", default="", help="override, e.g. 6,7")
    ap.add_argument("--little", default="", help="override, e.g. 0-5")
    ap.add_argument("--sysfs-root", default="/sys/devices/system/cpu")
    ap.add_argument("--extra-engine-args", default="")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--no-hash", action="store_true")
    ap.add_argument("--label", default="phone")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--probe-only", action="store_true")
    args = ap.parse_args(argv)

    big, little, freq = detect_topology(args.sysfs_root)
    if args.big or args.little:
        big = parse_cpu_list(args.big) if args.big else big
        little = parse_cpu_list(args.little) if args.little else little
    print(f"topology: big={big} little={little} freq_khz={freq}", flush=True)
    if not big:
        print("WARNING: single-tier topology; big/little arms unavailable, "
              "scheduler arms only. On the 7050 this means cpufreq sysfs "
              "was unreadable - pass --big 6,7 --little 0-5 explicitly.",
              flush=True)
    arms = build_arms(big, little, with_ggml=bool(args.llama_bench))
    if args.arms:
        want = [a.strip() for a in args.arms.split(",") if a.strip()]
        arms = [a for a in arms if a["name"] in want]
        missing = set(want) - {a["name"] for a in arms}
        if missing:
            print(f"ERROR: unknown/unavailable arms {sorted(missing)}")
            return 2
    plan = []
    for rnd in range(1, args.rounds + 1):
        order = arms[(rnd - 1) % len(arms):] + arms[:(rnd - 1) % len(arms)] \
            if arms else []
        plan += [(rnd, pos, a) for pos, a in enumerate(order, 1)]
    print(f"plan: {len(arms)} arms x {args.rounds} rounds = {len(plan)} runs")
    for rnd, pos, a in plan:
        print(f"  r{rnd}p{pos} {a['name']} kind={a['kind']} "
              f"t={a['threads']} mask={fmt_mask(a['mask'])}")
    if args.dry_run:
        print("dry-run: no bench process spawned")
        return 0

    # Probe every distinct mask before benching anything.
    for mask in sorted({tuple(a["mask"]) for a in arms if a["mask"]}):
        honored = probe_mask(list(mask))
        print(f"probe mask={fmt_mask(list(mask))} honored="
              f"{fmt_mask(honored) if honored else 'FAILED'}", flush=True)
        if honored != list(mask):
            print("ERROR: affinity not honored (cpuset clipping?). "
                  "Refusing to bench: a silently-unpinned arm would "
                  "poison every ratio. Foreground Termux, disable "
                  "power saver, retry.")
            return 3
    if args.probe_only:
        return 0
    if not args.engine_bin or not args.model:
        print("ERROR: --engine-bin and --model required to bench")
        return 2
    if args.ids_file and not args.ids:
        args.ids = ",".join(re.split(r"[\s,]+",
                                     open(args.ids_file).read().strip()))
    if not args.ids:
        print("ERROR: --ids or --ids-file required")
        return 2

    os.makedirs(args.outdir, exist_ok=True)
    results_path = os.path.join(args.outdir, "results.jsonl")
    done = {}
    if os.path.exists(results_path):
        for line in open(results_path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("rc") == 0 and r.get("pp") is not None:
                done[(r["arm"], r["round"])] = r
    meta = {"label": args.label, "big": big, "little": little,
            "freq_khz": freq, "rounds": args.rounds,
            "model": args.model, "engine_bin": args.engine_bin,
            "llama_bench": args.llama_bench or None,
            "model_sha256": None if args.no_hash else sha256_file(args.model),
            "loadavg_start": loadavg(), "battery_start": battery(),
            "thermal_start_c": thermal_max_c()}
    print(json.dumps({"meta": meta}), flush=True)
    results = list(done.values())
    walls = []
    todo = [(r, p, a) for r, p, a in plan if (a["name"], r) not in done]
    print(f"resume: {len(plan) - len(todo)} done, {len(todo)} to run",
          flush=True)
    for i, (rnd, pos, arm) in enumerate(todo, 1):
        cmd = ggml_cmd(args, arm) if arm["kind"] == "ggml" \
            else engine_cmd(args, arm)
        tag = f"r{rnd}p{pos}_{arm['name']}"
        out_path = os.path.join(args.outdir, f"run_{tag}.txt")
        rec = {"arm": arm["name"], "kind": arm["kind"], "round": rnd,
               "pos": pos, "threads": arm["threads"], "mask": arm["mask"],
               "label": args.label, "load_before": loadavg(),
               "thermal_c": thermal_max_c(), "battery": battery()}
        t0 = time.time()
        with open(out_path, "w") as f:
            f.write(f"$ mask={fmt_mask(arm['mask'])} " +
                    " ".join("<ids>" if c == args.ids else c for c in cmd) +
                    "\n")
            f.flush()
            try:
                rc = subprocess.run(
                    cmd, stdout=f, stderr=subprocess.STDOUT,
                    timeout=args.timeout,
                    preexec_fn=_setaffinity(arm["mask"])
                    if arm["mask"] else None).returncode
            except subprocess.TimeoutExpired:
                rc = -9
                f.write("\nTIMEOUT\n")
        rec["wall_s"] = round(time.time() - t0, 2)
        rec["rc"] = rc
        rec["load_after"] = loadavg()
        rec.update((parse_ggml if arm["kind"] == "ggml" else parse_engine)(
            open(out_path).read()))
        walls.append(rec["wall_s"])
        eta = round(statistics.median(walls) * (len(todo) - i))
        print(json.dumps(rec) +
              f"  [{i}/{len(todo)} eta~{eta}s]", flush=True)
        with open(results_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        results.append(rec)
        if rc != 0 or rec["pp"] is None:
            print(f"ERROR: {tag} rc={rc} pp={rec['pp']} - see {out_path}. "
                  "Stopping; fix and re-run (finished arms resume).")
            return 4
    summary = summarize(results, args.label)
    with open(os.path.join(args.outdir, "summary.txt"), "w") as f:
        f.write(summary)
    print(summary)
    return 0

if __name__ == "__main__":
    sys.exit(main())
