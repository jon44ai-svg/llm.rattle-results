#!/usr/bin/env python3
"""s538 MoE expert cache simulator (expands s443 shelf arithmetic).

Synthetic routing traces only -- no model, no download, no disk measured.
Scenario A geometry from s443: L=48, E=128, k=8, routed 1.02 GB/token Q4.
Simulates LSIM=16 layers x N=4000 decode tokens; hit rate is layer-count
invariant under iid layers, miss GB/token scales with L=48.
Policies: lru, lfu (aging), lfu-admit2 (2nd-touch admission), static
(true-popularity top-C), opt (Belady). Plus global-pool variants,
prefill-pollution and warm-start side experiments.
Exactness gates asserted; any failure exits nonzero.
"""
import hashlib, heapq, sys
from collections import OrderedDict
import numpy as np

E, K, LSIM, N, WARM = 128, 8, 16, 4000, 1000
L_FULL, ROUTED_GB = 48, 1.02          # s443 scenario A, Q4_K
FS = [0.10, 0.20, 0.31, 0.55, 0.75]
INF = 10 ** 9

# ---------- trace generation ----------
def popularity(s, rng):
    """Per-layer Zipf popularity over experts, rank permuted per layer."""
    ranks = np.arange(1, E + 1, dtype=np.float64)
    w = ranks ** (-s); w /= w.sum()
    pop = np.empty((LSIM, E))
    for l in range(LSIM):
        pop[l, rng.permutation(E)] = w
    return pop

def sample_sets(pop, rng, n=N):
    """Gumbel-top-k: sets[l,t] = k experts sampled w/o replacement ~ pop."""
    logp = np.log(pop)[:, None, :]
    g = -np.log(-np.log(rng.random((LSIM, n, E))))
    return np.argpartition(-(logp + g), K, axis=2)[:, :, :K].astype(np.int64)

def make_trace(name, seed):
    rng = np.random.default_rng(seed)
    if name == "uniform":
        pop = popularity(0.0, rng); sets = sample_sets(pop, rng)
    elif name in ("zipf0.5", "zipf1.0"):
        pop = popularity(float(name[4:]), rng); sets = sample_sets(pop, rng)
    elif name == "temporal":
        pop = popularity(0.5, rng); fresh = sample_sets(pop, rng)
        sets = fresh.copy()
        for t in range(1, N):
            copy = rng.random((LSIM, K)) < 0.5
            cand = np.where(copy, sets[:, t - 1], fresh[:, t])
            for l in range(LSIM):            # dedupe within set
                seen = set(); row = cand[l]
                for i in range(K):
                    if row[i] in seen: row[i] = fresh[l, t, i]
                    seen.add(int(row[i]))
                cand[l] = row
            sets[:, t] = cand
    elif name == "hetero":
        pop = np.empty((LSIM, E))
        for l in range(LSIM):
            s = 1.0 if l % 2 == 0 else 0.0
            ranks = np.arange(1, E + 1, dtype=np.float64)
            w = ranks ** (-s); w /= w.sum()
            pop[l, rng.permutation(E)] = w
        sets = sample_sets(pop, rng)
    else:
        raise ValueError(name)
    return pop, sets

# ---------- policies (per layer; seq = flat access list, token = idx//K) ----------
def run_lru(seq, C, eval_from):
    cache = OrderedDict(); hits = tot = 0
    for i, e in enumerate(seq):
        if e in cache:
            cache.move_to_end(e); h = 1
        else:
            h = 0; cache[e] = 1
            if len(cache) > C: cache.popitem(last=False)
        assert len(cache) <= C
        if i >= eval_from: hits += h; tot += 1
    return hits, tot

class LFU:
    """LFU + aging (halve counters every 512 tokens), optional admit2."""
    def __init__(self, C, admit2=False):
        self.C, self.admit2 = C, admit2
        self.resident = set(); self.count = [0] * E
        self.last = [-1] * E; self.touches = [0] * E
        self.heap = []; self.tick = 0
    def _push(self, e):
        heapq.heappush(self.heap, (self.count[e], self.last[e], e))
    def _evict(self):
        while self.heap:
            c, la, e = heapq.heappop(self.heap)
            if e in self.resident and c == self.count[e] and la == self.last[e]:
                self.resident.discard(e); return
        raise AssertionError("evict from empty heap")
    def access(self, e, admit=True):
        self.tick += 1; self.touches[e] += 1; self.count[e] += 1
        self.last[e] = self.tick
        if e in self.resident:
            self._push(e); return 1
        if admit and (not self.admit2 or self.touches[e] >= 2):
            if len(self.resident) >= self.C: self._evict()
            self.resident.add(e); self._push(e)
            assert len(self.resident) <= self.C
        return 0
    def age(self):
        self.count = [c // 2 for c in self.count]
        self.heap = [(self.count[e], self.last[e], e) for e in self.resident]
        heapq.heapify(self.heap)

def run_lfu(seq, C, eval_from, admit2=False, cache=None, t0=0, t1=None):
    cache = cache or LFU(C, admit2)
    hits = tot = 0
    end = len(seq) if t1 is None else t1 * K
    for i in range(t0 * K, end):
        if i % K == 0 and i > t0 * K and (i // K) % 512 == 0: cache.age()
        h = cache.access(seq[i])
        if i >= eval_from: hits += h; tot += 1
    return hits, tot, cache

def run_opt(seq, C, eval_from):
    nxt = [INF] * len(seq); lastpos = {}
    for i in range(len(seq) - 1, -1, -1):
        nxt[i] = lastpos.get(seq[i], INF); lastpos[seq[i]] = i
    resident = set(); cur_next = {}; heap = []   # max-heap via negative
    hits = tot = 0
    for i, e in enumerate(seq):
        cur_next[e] = nxt[i]
        if e in resident:
            h = 1
        else:
            h = 0
            if len(resident) >= C:
                while True:
                    negn, v = heapq.heappop(heap)
                    if v in resident and cur_next[v] == -negn:
                        resident.discard(v); break
            resident.add(e); assert len(resident) <= C
        heapq.heappush(heap, (-nxt[i], e))
        if i >= eval_from: hits += h; tot += 1
    return hits, tot

def run_static(pop_l, seq_arr, C, eval_from_tok):
    top = set(np.argsort(-pop_l)[:C].tolist())
    ev = seq_arr[eval_from_tok:]
    hits = int(sum(1 for e in ev.ravel().tolist() if e in top))
    return hits, ev.size

# ---------- global pool (token-major order, key = layer*E+expert) ----------
def global_seq(sets):
    # sets[l,t,i] -> token-major flat list
    return sets.transpose(1, 0, 2).ravel().tolist(), \
           (np.arange(LSIM)[None, :, None] * E +
            np.zeros((1, LSIM, K), dtype=np.int64)).ravel().tolist()

def run_global(sets, Ctot, policy):
    base, offs = global_seq(sets)
    seq = [b + offs[i % len(offs)] for i, b in enumerate(base)]
    eval_from = WARM * LSIM * K
    if policy == "lru":
        return run_lru(seq, Ctot, eval_from)
    # lfu-global: reuse LFU with key space remapped via dict counts
    resident = set(); count = {}; last = {}; heap = []; tick = 0
    hits = tot = 0
    for i, e in enumerate(seq):
        if i % (LSIM * K) == 0 and i > 0 and (i // (LSIM * K)) % 512 == 0:
            count = {k2: v // 2 for k2, v in count.items()}
            heap = [(count.get(x, 0), last.get(x, -1), x) for x in resident]
            heapq.heapify(heap)
        tick += 1; count[e] = count.get(e, 0) + 1; last[e] = tick
        if e in resident:
            h = 1; heapq.heappush(heap, (count[e], last[e], e))
        else:
            h = 0
            if len(resident) >= Ctot:
                while True:
                    c, la, v = heapq.heappop(heap)
                    if v in resident and c == count.get(v) and la == last.get(v):
                        resident.discard(v); break
            resident.add(e); heapq.heappush(heap, (count[e], last[e], e))
            assert len(resident) <= Ctot
        if i >= eval_from: hits += h; tot += 1
    return hits, tot

# ---------- main ----------
def main():
    traces = {}
    for j, name in enumerate(["uniform", "zipf0.5", "zipf1.0",
                              "temporal", "hetero"]):
        traces[name] = make_trace(name, seed=5380 + j)
    # determinism gate: regenerate one trace, identical hash
    _, again = make_trace("zipf1.0", seed=5382)
    assert hashlib.sha256(again.tobytes()).hexdigest() == \
           hashlib.sha256(traces["zipf1.0"][1].tobytes()).hexdigest()
    print("determinism gate: trace regen hash identical  OK")
    print(f"sim: LSIM={LSIM} layers x N={N} tok, warmup {WARM}, "
          f"E={E} k={K}; eval accesses/trace={(N-WARM)*LSIM*K}")

    results = {}   # (trace, policy, f) -> hit rate
    for name, (pop, sets) in traces.items():
        seqs = [sets[l].ravel().tolist() for l in range(LSIM)]
        for f in FS:
            C = round(f * E)
            agg = {}
            for pol in ["lru", "lfu", "lfu-admit2", "static", "opt"]:
                H = T = 0
                for l in range(LSIM):
                    if pol == "lru":
                        h, t = run_lru(seqs[l], C, WARM * K)
                    elif pol == "lfu":
                        h, t, _ = run_lfu(seqs[l], C, WARM * K)
                    elif pol == "lfu-admit2":
                        h, t, _ = run_lfu(seqs[l], C, WARM * K, admit2=True)
                    elif pol == "static":
                        h, t = run_static(pop[l], sets[l], C, WARM)
                    else:
                        h, t = run_opt(seqs[l], C, WARM * K)
                    H += h; T += t
                assert T == (N - WARM) * LSIM * K
                agg[pol] = H / T; results[(name, pol, f)] = H / T
            # Belady optimality gate
            for pol in ["lru", "lfu", "lfu-admit2", "static"]:
                assert agg["opt"] >= agg[pol] - 1e-12, (name, f, pol, agg)
        # static-on-uniform analytic gate
        if name == "uniform":
            for f in FS:
                assert abs(results[(name, "static", f)] - round(f * E) / E) < 0.02
    print("gates: hits+misses=accesses, capacity, OPT>=online, "
          "static-uniform~=f  OK\n")

    for name in traces:
        print(f"== {name}: steady-state hit rate ==")
        print("f     C   " + "  ".join(f"{p:>10}" for p in
              ["lru", "lfu", "lfu-admit2", "static", "opt"]))
        for f in FS:
            print(f"{f:.2f} {round(f*E):4d} " + "  ".join(
                f"{results[(name,p,f)]:10.4f}" for p in
                ["lru", "lfu", "lfu-admit2", "static", "opt"]))
        print()

    # analytic static zipf expectation
    for s in (0.5, 1.0):
        w = np.arange(1, E + 1, dtype=np.float64) ** (-s); w /= w.sum()
        print(f"analytic static zipf{s}: " + "  ".join(
            f"f={f}: {w[:round(f*E)].sum():.4f}" for f in FS))
    print()

    # global vs quota
    print("== global pool vs per-layer quota (same total slots) ==")
    for name in ["zipf1.0", "hetero"]:
        pop, sets = traces[name]
        for f in [0.31, 0.55]:
            C = round(f * E)
            for pol in ["lru", "lfu"]:
                h, t = run_global(sets, C * LSIM, pol)
                g = h / t; q = results[(name, pol, f)]
                print(f"{name:8s} f={f:.2f} {pol:3s} quota={q:.4f} "
                      f"global={g:.4f} gain={g-q:+.4f}")
    print()

    # prefill pollution + warm start (zipf1.0, f=0.31)
    pop, sets = traces["zipf1.0"]; C = round(0.31 * E)
    rng = np.random.default_rng(999)
    prefill = sample_sets(pop, rng, n=512)
    touched = np.mean([len(set(prefill[l].ravel().tolist()))
                       for l in range(LSIM)])
    print(f"== prefill pollution (zipf1.0 f=0.31 C={C}) ==")
    print(f"prefill B=512 touches {touched:.1f}/{E} experts/layer")
    for mode in ["admit-all", "count-not-admit", "no-prefill"]:
        H = T = 0
        for l in range(LSIM):
            seq = sets[l].ravel().tolist()
            _, _, cache = run_lfu(seq, C, INF, t1=2000)
            if mode != "no-prefill":
                for e in prefill[l].ravel().tolist():
                    cache.access(e, admit=(mode == "admit-all"))
            h, t, _ = run_lfu(seq, C, 2000 * K, cache=cache,
                              t0=2000, t1=2500)
            H += h; T += t
        print(f"{mode:16s} decode hit tok2000-2499 = {H/T:.4f}")
    print()
    print(f"== warm start (zipf1.0 f=0.31 C={C}) ==")
    for mode in ["cold", "profile-preload"]:
        H = T = 0
        for l in range(LSIM):
            seq = sets[l].ravel().tolist()
            cache = LFU(C)
            if mode == "profile-preload":
                prof = np.bincount(sets[l, :2000].ravel(), minlength=E)
                cache.count = prof.tolist(); cache.touches = prof.tolist()
                for e in np.argsort(-prof)[:C].tolist():
                    cache.resident.add(int(e)); cache._push(int(e))
            h, t, _ = run_lfu(seq, C, 2000 * K, cache=cache,
                              t0=2000, t1=2500)
            H += h; T += t
        print(f"{mode:16s} hit tok2000-2499 = {H/T:.4f}")
    print(f"steady-state lfu f=0.31 = {results[('zipf1.0','lfu',0.31)]:.4f}")
    print()

    # tok/s translation
    print("== disk-bound ceiling translation (miss=(1-hit)*1.02 GB/tok) ==")
    print("case                         hit    missGB  @1.0GB/s  @2.5GB/s")
    cases = [("PC f=0.55 uniform lfu", "uniform", "lfu", 0.55),
             ("PC f=0.55 zipf1.0 lfu", "zipf1.0", "lfu", 0.55),
             ("PC f=0.55 zipf1.0 lru", "zipf1.0", "lru", 0.55),
             ("phone f=0.31 uniform lfu", "uniform", "lfu", 0.31),
             ("phone f=0.31 zipf1.0 lfu", "zipf1.0", "lfu", 0.31),
             ("phone f=0.31 zipf1.0 lru", "zipf1.0", "lru", 0.31),
             ("phone f=0.31 temporal lru", "temporal", "lru", 0.31)]
    for label, tr, pol, f in cases:
        hit = results[(tr, pol, f)]; miss = (1 - hit) * ROUTED_GB
        print(f"{label:28s} {hit:.4f}  {miss:.3f}   {1.0/miss:7.1f}   "
              f"{2.5/miss:7.1f}   (DRAM caps: PC 14.8, phone 7.1)")
    print("\nALL GATES PASS")

if __name__ == "__main__":
    main()
