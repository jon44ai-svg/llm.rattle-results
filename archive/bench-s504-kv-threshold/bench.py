#!/usr/bin/env python3
"""s504: paired --kv f32 vs f16 at caps 512/1024/2048 [VM t1].
Same shipped binary both arms; AB/BA rounds; memguard per arm.
See README.md hypotheses (committed before run)."""
import hashlib, os, resource, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("BIN", "/tmp/bench6/engine_v19kvauto")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
CPU = os.environ.get("CPU", "3")
GEN = 64
CAPS = [int(x) for x in os.environ.get("CAPS", "512,1024,2048").split(",")]
ROUNDS = int(os.environ.get("ROUNDS", "2"))


def memavail_kb():
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1])
    return 0


def wait_mem(kv, cap):
    kv_b = 229376 if kv == "f32" else 114688
    need = 490_000 + kv_b * cap // 1024 + 250_000
    t0 = time.time()
    while memavail_kb() < need:
        if time.time() - t0 > 600:
            print(f"MEMGUARD timeout kv={kv} cap={cap} "
                  f"avail={memavail_kb()} need={need}", flush=True)
            return False
        print(f"memguard wait kv={kv} cap={cap} avail_kb={memavail_kb()} "
              f"need_kb={need} loadavg={os.getloadavg()}", flush=True)
        time.sleep(15)
    return True


def one(argv):
    out, cmd = argv[0], argv[1:]
    with open(out, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"rc={rc} rss_kb={rss}")
    return rc


def main():
    base = open(os.path.join(HERE, "..", "engine-v19-kvauto",
                             "ids_pp128.txt")).read().split()
    print(f"start loadavg={os.getloadavg()} memavail_kb={memavail_kb()} "
          f"caps={CAPS} gen={GEN} rounds={ROUNDS} [VM t1] cpu={CPU}",
          flush=True)
    results = {}  # (cap, kv) -> list of (rnd, pp, dec, rss, sha, gen_n)
    for cap in CAPS:
        pp_n = cap - GEN
        csv = ",".join((base * (pp_n // len(base) + 1))[:pp_n])
        for rnd in range(1, ROUNDS + 1):
            order = ["f32", "f16"] if rnd % 2 == 1 else ["f16", "f32"]
            for kv in order:
                if not wait_mem(kv, cap):
                    print(f"SKIP cap={cap} kv={kv} rnd={rnd} memguard",
                          flush=True)
                    continue
                out = os.path.join(HERE, f"run_cap{cap}_{kv}_{rnd}.txt")
                cmd = [sys.executable, os.path.abspath(__file__), "--one",
                       out, "taskset", "-c", CPU, BIN, MODEL,
                       "--ids", csv, "--gen", str(GEN), "--chunk", "128",
                       "--kv", kv]
                print(f"[cap{cap} r{rnd} {kv}] start loadavg="
                      f"{os.getloadavg()} memavail_kb={memavail_kb()}",
                      flush=True)
                t0 = time.time()
                r = subprocess.run(cmd, capture_output=True, text=True)
                wall = time.time() - t0
                lines = open(out).read().splitlines()
                gen = [ln.split()[2] for ln in lines if ln.startswith("gen ")]
                gh = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
                banner = next((ln for ln in lines
                               if ln.startswith("v19-kvauto ")), "?")
                pp = dec = None
                for ln in lines:
                    if ln.startswith("timing "):
                        d = dict(p.split("=", 1) for p in ln.split()[1:]
                                 if "=" in p)
                        pp = float(d["prefill_tok_s"])
                        dec = float(d["decode_tok_s"])
                rss = int(r.stdout.strip().split("rss_kb=")[1])
                results.setdefault((cap, kv), []).append(
                    (rnd, pp, dec, rss, gh, len(gen)))
                print(f"[cap{cap} r{rnd} {kv}] {r.stdout.strip()} "
                      f"wall_s={wall:.1f} gen_n={len(gen)} gen_sha={gh} "
                      f"pp={pp} dec={dec} banner_kv="
                      f"{[t for t in banner.split() if t.startswith('kv=')]} "
                      f"loadavg_end={os.getloadavg()}", flush=True)
    print(f"end loadavg={os.getloadavg()}")
    print("\n== summary [VM t1]: paired f16/f32 per round")
    for cap in CAPS:
        f32 = {v[0]: v for v in results.get((cap, "f32"), [])}
        f16 = {v[0]: v for v in results.get((cap, "f16"), [])}
        rounds = sorted(set(f32) & set(f16))
        if not rounds:
            print(f"  cap{cap}: NO PAIRED ROUNDS")
            continue
        pp_r = [f16[r][1] / f32[r][1] for r in rounds]
        dec_r = [f16[r][2] / f32[r][2] for r in rounds]
        rss_d = [f16[r][3] - f32[r][3] for r in rounds]
        print(f"  cap{cap}: paired_pp={[round(x,3) for x in pp_r]} "
              f"median={statistics.median(pp_r):.3f} "
              f"paired_dec={[round(x,3) for x in dec_r]} "
              f"median={statistics.median(dec_r):.3f} "
              f"rss_delta_kb={rss_d} "
              f"gen_n f32={[f32[r][5] for r in rounds]} "
              f"f16={[f16[r][5] for r in rounds]} "
              f"sha f32={sorted({f32[r][4] for r in rounds})} "
              f"f16={sorted({f16[r][4] for r in rounds})}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        sys.exit(one(sys.argv[2:]))
    main()
