#!/usr/bin/env python3
"""s538 probe2: LRU prefill pollution, LFU aging sweep, TinyLFU admission.
Hypotheses P1-P3 in README, stated before this ran. Reuses sim.py traces
(same seeds) so numbers are directly comparable to results.txt."""
from collections import OrderedDict
import numpy as np
from sim import E, K, LSIM, N, WARM, make_trace, sample_sets, LFU

def lru_run(seq, C, t0, t1, cache=None, admit=True):
    cache = cache if cache is not None else OrderedDict()
    hits = tot = 0
    for i in range(t0 * K, t1 * K):
        e = seq[i]
        if e in cache:
            cache.move_to_end(e); h = 1
        else:
            h = 0
            if admit:
                cache[e] = 1
                if len(cache) > C: cache.popitem(last=False)
        hits += h; tot += 1
    return hits, tot, cache

def lfu_aging(seq, C, period):
    cache = LFU(C); hits = tot = 0
    for i, e in enumerate(seq):
        if i % K == 0 and i > 0 and (i // K) % period == 0: cache.age()
        h = cache.access(e)
        if i >= WARM * K: hits += h; tot += 1
    return hits / tot

def tinylfu(seq, C, age_every_tok=512):
    """LRU eviction + frequency admission: admit miss only if its aged
    count exceeds the LRU victim's count (else bypass, victim stays)."""
    cache = OrderedDict(); count = [0] * E; hits = tot = 0
    for i, e in enumerate(seq):
        if i % K == 0 and i > 0 and (i // K) % age_every_tok == 0:
            count = [c // 2 for c in count]
        count[e] += 1
        if e in cache:
            cache.move_to_end(e); h = 1
        else:
            h = 0
            if len(cache) < C:
                cache[e] = 1
            else:
                victim = next(iter(cache))
                if count[e] > count[victim]:
                    del cache[victim]; cache[e] = 1
            assert len(cache) <= C
        if i >= WARM * K: hits += h; tot += 1
    return hits / tot

def main():
    traces = {name: make_trace(name, seed=5380 + j) for j, name in
              enumerate(["uniform", "zipf0.5", "zipf1.0", "temporal",
                         "hetero"])}
    C = round(0.31 * E)

    print("== P1 LRU prefill pollution (zipf1.0 f=0.31) ==")
    pop, sets = traces["zipf1.0"]
    prefill = sample_sets(pop, np.random.default_rng(999), n=512)
    for mode in ["admit-all", "count-not-admit", "no-prefill"]:
        H = T = 0
        for l in range(LSIM):
            seq = sets[l].ravel().tolist()
            _, _, cache = lru_run(seq, C, 0, 2000)
            if mode != "no-prefill":
                pseq = prefill[l].ravel().tolist()
                lru_run(pseq, C, 0, 512, cache=cache,
                        admit=(mode == "admit-all"))
            h, t, _ = lru_run(seq, C, 2000, 2500, cache=cache)
            H += h; T += t
        print(f"lru {mode:16s} decode hit tok2000-2499 = {H/T:.4f}")

    print("\n== P2 LFU aging sweep f=0.31 (512 = sim.py default) ==")
    for name in ["zipf1.0", "temporal", "uniform"]:
        seqs = [traces[name][1][l].ravel().tolist() for l in range(LSIM)]
        row = []
        for period in [16, 32, 64, 128, 512, 4096]:
            hit = np.mean([lfu_aging(s, C, period) for s in seqs])
            row.append(f"age{period}={hit:.4f}")
        print(f"{name:9s} " + "  ".join(row))

    print("\n== P3 TinyLFU admission + LRU eviction ==")
    for name in ["uniform", "zipf0.5", "zipf1.0", "temporal", "hetero"]:
        seqs = [traces[name][1][l].ravel().tolist() for l in range(LSIM)]
        for f in [0.31, 0.55]:
            Cf = round(f * E)
            hit = np.mean([tinylfu(s, Cf) for s in seqs])
            print(f"{name:9s} f={f:.2f} tinylfu={hit:.4f}")
    print("\nprobe2 done (compare lru/lfu in results.txt)")

if __name__ == "__main__":
    main()
