#!/usr/bin/env python3
"""s555 phone bench harness prep (design + hypotheses: README.md).

Fair paired engine-vs-ggml bench for Jon's realme 7050 in Termux,
ready for the day s179 provides an aarch64 engine binary. Unpinned
(pinning is s554/s180), ggml CPU-only (-ngl 0 mandatory), identity
gate before any speed number, A/A noise floor in-session, resume,
lock, heartbeat/ETA. Stdlib only; never /tmp, never shebang exec
(run via `python3 bench_harness.py ...` / run.zsh).

Modes: plan (spawn/write nothing) | verify (Paris+gen_sha gate) |
go (paired bench, resumes) | summary (re-summarize results.jsonl).
Exit codes: 0 ok, 2 missing/usage, 3 foreign-arch ELF refused,
4 lock held, 5 noexec-storage path, 6 low MemAvailable,
7 identity/resume mismatch, 8 arm failed (stopped, resumable).
"""
import argparse, hashlib, json, os, platform, re, shlex, shutil
import statistics, subprocess, sys, time

RC_MISSING, RC_ELF, RC_LOCK, RC_NOEXEC = 2, 3, 4, 5
RC_LOWMEM, RC_IDENTITY, RC_ARM = 6, 7, 8
ELF_MACHINES = {62: "x86-64", 183: "aarch64", 40: "arm", 243: "riscv64"}


class GuardError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code, self.msg = code, msg


# ------------------------------------------------------------------ parsing
def parse_engine(txt):
    m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) "
                  r"prefill_tok_s=([\d.]+) decode_steps=(\d+) "
                  r"decode_s=([\d.]+) decode_tok_s=([\d.]+)", txt)
    gen = [l.split()[2] for l in txt.splitlines()
           if l.startswith("gen ") and len(l.split()) >= 3
           and l.split()[2].lstrip("-").isdigit()]
    rss = re.findall(r"hwm_kb=(\d+)", txt)
    return {"pp": float(m.group(3)) if m else None,
            "tg": float(m.group(6)) if m else None,
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
                       if gen else None,
            "gen_n": len(gen),
            "peak_hwm_kb": max(map(int, rss)) if rss else None,
            "paris": "Paris" in txt}


def parse_ggml(txt, pp_n=128, gen_n=128):
    pp = re.search(r"\|\s*pp%d\s*\|\s*([\d.]+)\s*±" % pp_n, txt)
    tg = re.search(r"\|\s*tg%d\s*\|\s*([\d.]+)\s*±" % gen_n, txt)
    be = re.search(r"loaded CPU backend from (\S+)", txt)
    bd = re.search(r"build: (\S+ \(\d+\))", txt)
    return {"pp": float(pp.group(1)) if pp else None,
            "tg": float(tg.group(1)) if tg else None,
            "gen_sha": None, "gen_n": None, "peak_hwm_kb": None,
            "paris": None,
            "backend": os.path.basename(be.group(1)) if be else None,
            "build": bd.group(1) if bd else None}


# ------------------------------------------------------------------- guards
def norm_arch(a):
    return {"x86_64": "x86-64", "amd64": "x86-64", "arm64": "aarch64"}.get(a, a)


def elf_machine(path):
    """'x86-64'/'aarch64'/... from ELF e_machine bytes (never exec-probe),
    'script' for #! wrappers, 'unknown' for other/truncated, None missing."""
    try:
        with open(path, "rb") as f:
            head = f.read(20)
    except OSError:
        return None
    if head.startswith(b"#!"):
        return "script"
    if len(head) < 20 or head[:4] != b"\x7fELF":
        return "unknown"
    endian = "<" if head[5] == 1 else ">"
    import struct
    machine = struct.unpack(endian + "H", head[18:20])[0]
    return ELF_MACHINES.get(machine, "elf-%d" % machine)


def mem_available_kb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def is_noexec_path(p):
    ap = os.path.abspath(os.path.expanduser(p))
    return ap.startswith(("/sdcard/", "/storage/", "/mnt/sdcard/"))


def check_guards(args, ids):
    """Raise GuardError before any spawn. Returns warning list."""
    warns = []
    host = norm_arch(args.host_arch or platform.machine())
    for what, path in (("engine", args.engine),
                       ("llama-bench", args.llama_bench),
                       ("model", args.model), ("ids file", args.ids_file)):
        if not path:
            if what == "llama-bench":
                continue
            raise GuardError(RC_MISSING, "%s path not given" % what)
        if is_noexec_path(path):
            raise GuardError(RC_NOEXEC,
                             "%s under noexec storage: %s (move to Termux "
                             "home, not /sdcard)" % (what, path))
        if not os.path.isfile(path):
            raise GuardError(RC_MISSING, "%s not found: %s" % (what, path))
    if len(ids) != 128:
        raise GuardError(RC_MISSING,
                         "ids file must hold exactly 128 ids, got %d" % len(ids))
    with open(args.model, "rb") as f:
        if f.read(4) != b"GGUF":
            raise GuardError(RC_MISSING,
                             "model lacks GGUF magic (LFS pointer?): %s"
                             % args.model)
    for what, path in (("engine", args.engine), ("llama-bench", args.llama_bench)):
        if not path:
            continue
        mach = elf_machine(path)
        if mach == "script":
            warns.append("%s is a script wrapper; arch unverified" % what)
        elif mach == "unknown":
            warns.append("%s is not a recognisable ELF; arch unverified" % what)
        elif mach != host:
            raise GuardError(
                RC_ELF,
                "%s is %s ELF but host is %s; refusing to exec-probe it. "
                "Engine aarch64 codegen is gated upstream (s553/s179)."
                % (what, mach, host))
    avail = args.mem_available_kb if args.mem_available_kb is not None \
        else mem_available_kb()
    budget_kb = max(2 * 1024 * 1024, 3 * os.path.getsize(args.model) // 1024)
    if avail is not None and avail < budget_kb:
        raise GuardError(
            RC_LOWMEM,
            "MemAvailable %d KiB < budget %d KiB (max(2 GiB, 3x model); "
            "repack copies, Android OOM-kills Termux whole). Close apps "
            "or re-run when idle." % (avail, budget_kb))
    if avail is None:
        warns.append("MemAvailable unreadable; memory guard skipped")
    return warns


# --------------------------------------------------------------------- arms
def build_arms(threads, with_ggml=True):
    arms = [{"name": "E_t%d" % t, "kind": "engine", "threads": t}
            for t in threads]
    arms.append({"name": "E_t%db" % threads[-1], "kind": "engine",
                 "threads": threads[-1]})  # A/A twin of fastest engine arm
    if with_ggml:
        arms += [{"name": "G_t%d" % t, "kind": "ggml", "threads": t}
                 for t in threads]
    return arms


def rotated(arms, rnd):
    k = (rnd - 1) % len(arms)
    return arms[k:] + arms[:k]


def engine_cmd(args, arm, ids_csv):
    return (shlex.split(args.engine) +
            [args.model, "--ids", ids_csv, "--gen", str(args.gen),
             "--prefill", "orig-drop", "--chunk", "64",
             "--load-threads", "1", "--threads", str(arm["threads"])] +
            shlex.split(args.extra_engine_args))


def ggml_cmd(args, arm):
    return (shlex.split(args.llama_bench) +
            ["-m", args.model, "-p", "128", "-n", str(args.gen),
             "-r", "1", "-t", str(arm["threads"]), "-ngl", "0"])


def verify_cmd(args):
    return (shlex.split(args.engine) +
            [args.model, "--prompt", "What is the capital of France?",
             "--gen", "32", "--prefill", "orig-drop"] +
            shlex.split(args.extra_engine_args))


# ------------------------------------------------------------------ helpers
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
    try:
        zones = os.listdir("/sys/class/thermal")
    except OSError:
        return None
    for z in zones:
        try:
            v = int(open(os.path.join("/sys/class/thermal", z, "temp"))
                    .read().strip())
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


def read_ids(path):
    try:
        return open(path).read().split()
    except OSError:
        return []


def load_results(outdir):
    path = os.path.join(outdir, "results.jsonl")
    rows = []
    if os.path.isfile(path):
        for line in open(path):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class Lock:
    def __init__(self, outdir):
        self.dir = os.path.join(outdir, ".lock")
        self.outdir = outdir

    def acquire(self):
        os.makedirs(self.outdir, exist_ok=True)
        try:
            os.mkdir(self.dir)
        except FileExistsError:
            holder = ""
            try:
                holder = open(os.path.join(self.dir, "holder.json")).read()
            except OSError:
                pass
            raise GuardError(RC_LOCK, "another s555 run holds the lock %s "
                             "holder=%s (delete the lock dir only if that "
                             "run is dead)" % (self.dir, holder.strip()))
        with open(os.path.join(self.dir, "holder.json"), "w") as f:
            json.dump({"pid": os.getpid(),
                       "start": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f)

    def release(self):
        try:
            os.remove(os.path.join(self.dir, "holder.json"))
            os.rmdir(self.dir)
        except OSError:
            pass


# ------------------------------------------------------------------ summary
def summarize(results, label):
    lines, by = [], {}
    for r in results:
        if r.get("pp") is not None and r.get("rc") == 0 and r.get("arm"):
            by.setdefault(r["arm"], {})[r["round"]] = r
    for arm in sorted(by):
        for metric in ("pp", "tg"):
            vals = [by[arm][k][metric] for k in sorted(by[arm])
                    if by[arm][k].get(metric) is not None]
            if vals:
                lines.append("[%s %s] %s: vals=%s median=%.2f"
                             % (label, arm, metric, vals,
                                statistics.median(vals)))

    def paired(num, den, metric):
        if num not in by or den not in by:
            return None
        vals = [round(by[num][k][metric] / by[den][k][metric], 4)
                for k in sorted(set(by[num]) & set(by[den]))
                if by[num][k].get(metric) and by[den][k].get(metric)]
        return vals or None

    aa = {}
    engine_arms = sorted(a for a in by if a.startswith("E_t")
                         and not a.endswith("b"))
    for arm in engine_arms:
        twin = arm + "b"
        for metric in ("pp", "tg"):
            vals = paired(arm, twin, metric)
            if vals:
                aa[metric] = max(abs(v - 1.0) for v in vals)
                lines.append("[%s paired] %s/%s %s (A/A): ratios=%s "
                             "median=%.4f spread=%.4f"
                             % (label, arm, twin, metric, vals,
                                statistics.median(vals), aa[metric]))
    for arm in engine_arms:
        g = "G_" + arm[2:]
        for metric in ("pp", "tg"):
            vals = paired(arm, g, metric)
            if vals:
                med = statistics.median(vals)
                noise = aa.get(metric)
                verdict = ("within-noise" if noise is not None
                           and abs(med - 1.0) <= noise else
                           "outside A/A noise" if noise is not None
                           else "no A/A floor measured")
                lines.append("[%s paired] %s/%s %s: ratios=%s median=%.4f "
                             "verdict=%s" % (label, arm, g, metric, vals,
                                             med, verdict))
    rounds = sorted({r["round"] for r in results if r.get("arm")})
    if len(rounds) >= 2:
        first, last = rounds[0], rounds[-1]
        for metric in ("pp", "tg"):
            vals = [by[a][last][metric] / by[a][first][metric]
                    for a in by if first in by[a] and last in by[a]
                    and by[a][first].get(metric) and by[a][last].get(metric)]
            if vals:
                lines.append("[%s thermal] round%d/round%d %s median=%.4f "
                             "n=%d" % (label, last, first, metric,
                                       statistics.median(vals), len(vals)))
    shas = sorted({r["gen_sha"] for r in results if r.get("gen_sha")})
    lines.append("gen_sha set: %s (H1 wants exactly one bench sha; "
                 "verify sha differs by prompt)" % shas)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------- run
def run_one(args, tag, cmd, parser, outdir):
    out_path = os.path.join(outdir, "run_%s.txt" % tag)
    shown = " ".join("<ids>" if len(c) > 200 else c for c in cmd)
    l0, t0 = loadavg(), time.time()
    with open(out_path, "w") as f:
        f.write("$ %s\n" % shown)
        f.flush()
        try:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                                timeout=args.timeout).returncode
        except subprocess.TimeoutExpired:
            rc = -9
            f.write("\nTIMEOUT after %ss\n" % args.timeout)
    rec = parser(open(out_path).read())
    rec.update(rc=rc, wall_s=round(time.time() - t0, 2),
               load_before=l0, load_after=loadavg(),
               battery=battery(), thermal_c=thermal_max_c(),
               start=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    return rec, out_path


def identity_meta(args):
    meta = {"engine": args.engine, "llama_bench": args.llama_bench or None,
            "model": args.model, "threads": args.threads_list,
            "gen": args.gen, "label": args.label,
            "host_arch": norm_arch(args.host_arch or platform.machine()),
            "engine_sha256": sha256_file(shlex.split(args.engine)[0]),
            "model_sha256": sha256_file(args.model),
            "ids_sha256": sha256_file(args.ids_file)}
    if args.llama_bench:
        meta["llama_bench_sha256"] = sha256_file(
            shlex.split(args.llama_bench)[0])
    return meta


def do_verify(args, outdir):
    rec, out_path = run_one(args, "verify_paris", verify_cmd(args),
                            parse_engine, outdir)
    print("verify: rc=%s paris=%s gen_sha=%s gen_n=%s wall=%.1fs (%s)"
          % (rec["rc"], rec["paris"], rec["gen_sha"], rec["gen_n"],
             rec["wall_s"], out_path), flush=True)
    if rec["rc"] != 0 or not rec["paris"]:
        raise GuardError(RC_IDENTITY,
                         "identity gate failed (Paris/rc); no speed number "
                         "from a wrong-numerics binary. See %s" % out_path)
    return rec


def do_go(args, ids):
    warns = check_guards(args, ids)
    for w in warns:
        print("WARN:", w, flush=True)
    lock = Lock(args.outdir)
    lock.acquire()
    try:
        meta = identity_meta(args)
        meta_path = os.path.join(args.outdir, "meta.json")
        results = load_results(args.outdir)
        if os.path.isfile(meta_path):
            old = json.load(open(meta_path))
            keys = ("engine_sha256", "model_sha256", "ids_sha256",
                    "llama_bench_sha256", "threads", "gen")
            diff = [k for k in keys if old.get(k) != meta.get(k)]
            if diff:
                raise GuardError(
                    RC_IDENTITY,
                    "resume refused: %s changed since results in %s were "
                    "recorded; use a fresh --outdir (never mix binaries "
                    "in one results file)" % (diff, args.outdir))
        else:
            meta["battery_start"], meta["thermal_start_c"] = \
                battery(), thermal_max_c()
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=1)
        if not any(r.get("arm") == "verify" for r in results):
            v = do_verify(args, args.outdir)
            v.update(arm="verify", round=0, kind="engine", threads=1)
            results.append(v)
            with open(os.path.join(args.outdir, "results.jsonl"), "a") as f:
                f.write(json.dumps(v) + "\n")
        arms = build_arms(args.threads_list, with_ggml=bool(args.llama_bench))
        done = {(r["arm"], r["round"]) for r in results if r.get("arm")}
        plan = [(rnd, pos, arm) for rnd in range(1, args.rounds + 1)
                for pos, arm in enumerate(rotated(arms, rnd), 1)
                if (arm["name"], rnd) not in done]
        total = len(arms) * args.rounds
        print("go: %d/%d runs to do (%d already done), label=[%s]"
              % (len(plan), total, total - len(plan), args.label), flush=True)
        ids_csv = ",".join(ids)
        t_start, walls = time.time(), []
        for i, (rnd, pos, arm) in enumerate(plan, 1):
            if arm["kind"] == "engine":
                cmd, parser = engine_cmd(args, arm, ids_csv), parse_engine
            else:
                cmd, parser = ggml_cmd(args, arm), \
                    lambda t: parse_ggml(t, 128, args.gen)
            eta = (sum(walls) / len(walls) * (len(plan) - i + 1)) if walls else 0
            print("[%d/%d] r%d %s t%d elapsed=%.0fs eta=%.0fs battery=%s "
                  "thermal=%s" % (i, len(plan), rnd, arm["name"],
                                  arm["threads"], time.time() - t_start, eta,
                                  battery(), thermal_max_c()), flush=True)
            rec, out_path = run_one(args, "%s_r%d" % (arm["name"], rnd),
                                    cmd, parser, args.outdir)
            walls.append(rec["wall_s"])
            if rec["rc"] != 0 or rec["pp"] is None or rec["tg"] is None or \
                    (arm["kind"] == "engine" and rec["gen_n"] != args.gen):
                raise GuardError(
                    RC_ARM,
                    "arm %s round %d failed rc=%s pp=%s tg=%s gen_n=%s; "
                    "stopping, not recorded as done. Fix and re-run to "
                    "resume here. See %s"
                    % (arm["name"], rnd, rec["rc"], rec["pp"], rec["tg"],
                       rec["gen_n"], out_path))
            rec.update(arm=arm["name"], kind=arm["kind"],
                       threads=arm["threads"], round=rnd, pos=pos,
                       label=args.label)
            results.append(rec)
            with open(os.path.join(args.outdir, "results.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
            print("    pp=%.2f tg=%.2f gen_sha=%s wall=%.1fs"
                  % (rec["pp"], rec["tg"], rec["gen_sha"], rec["wall_s"]),
                  flush=True)
            if args.cooldown and i < len(plan) and \
                    plan[i][0] != rnd:  # next run starts a new round
                print("    cooldown %ss" % args.cooldown, flush=True)
                time.sleep(args.cooldown)
        bench = [r for r in results if r.get("arm") not in (None, "verify")]
        shas = {r["gen_sha"] for r in bench if r.get("gen_sha")}
        summary = summarize(bench, args.label)
        with open(os.path.join(args.outdir, "summary.txt"), "w") as f:
            f.write(summary)
        print(summary, flush=True)
        if len(shas) != 1:
            raise GuardError(RC_IDENTITY,
                             "gen_sha split across arms: %s (H1 failed; "
                             "speed numbers void)" % sorted(shas))
        print("done: send back %s/results.jsonl summary.txt meta.json"
              % args.outdir, flush=True)
        return 0
    finally:
        lock.release()


def do_plan(args, ids):
    arms = build_arms(args.threads_list, with_ggml=bool(args.llama_bench))
    print("plan: label=[%s] rounds=%d arms=%d runs=%d (+1 verify)"
          % (args.label, args.rounds, len(arms),
             len(arms) * args.rounds))
    for rnd in range(1, args.rounds + 1):
        print(" round %d order: %s" % (rnd, " ".join(
            a["name"] for a in rotated(arms, rnd))))
    for arm in arms:
        cmd = engine_cmd(args, arm, "<ids128>") if arm["kind"] == "engine" \
            else ggml_cmd(args, arm)
        print(" %s: %s" % (arm["name"], " ".join(cmd)))
    print(" verify: %s" % " ".join(verify_cmd(args)))
    print(" outdir: %s (results.jsonl summary.txt meta.json run_*.txt)"
          % args.outdir)
    print(" guards checked at go/verify: foreign-arch ELF, /sdcard, "
          "MemAvailable >= max(2 GiB, 3x model), GGUF magic, 128 ids")
    try:
        for w in check_guards(args, ids):
            print(" WARN:", w)
    except GuardError as e:
        print(" WOULD REFUSE (rc=%d): %s" % (e.code, e.msg))
    print("plan only: nothing spawned, nothing written.")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("plan", "verify", "go", "summary"))
    ap.add_argument("--engine", default="")
    ap.add_argument("--llama-bench", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--ids-file", default="")
    ap.add_argument("--outdir", default=os.path.expanduser("~/s555-out"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--threads", default="1,2,4")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--cooldown", type=float, default=0)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--label", default="phone")
    ap.add_argument("--host-arch", default="",
                    help="override detected host arch (tests)")
    ap.add_argument("--mem-available-kb", type=int, default=None,
                    help="override MemAvailable (tests)")
    ap.add_argument("--extra-engine-args", default="")
    args = ap.parse_args(argv)
    args.threads_list = [int(t) for t in args.threads.split(",") if t]
    args.outdir = os.path.expanduser(args.outdir)
    for attr in ("engine", "llama_bench", "model", "ids_file"):
        v = getattr(args, attr)
        if v.startswith("~"):
            setattr(args, attr, os.path.expanduser(v))
    try:
        if args.mode == "summary":
            bench = [r for r in load_results(args.outdir)
                     if r.get("arm") not in (None, "verify")]
            if not bench:
                print("no bench results in %s" % args.outdir)
                return RC_MISSING
            print(summarize(bench, args.label), end="")
            return 0
        ids = read_ids(args.ids_file) if args.ids_file else []
        if args.mode == "plan":
            return do_plan(args, ids)
        warns = check_guards(args, ids)
        for w in warns:
            print("WARN:", w, flush=True)
        if args.mode == "verify":
            lock = Lock(args.outdir)
            lock.acquire()
            try:
                do_verify(args, args.outdir)
            finally:
                lock.release()
            return 0
        return do_go(args, ids)
    except GuardError as e:
        print("REFUSED rc=%d: %s" % (e.code, e.msg), flush=True)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
