"""s518 seeded sampler expand: property tests vs brute force.

Run: python3 -m unittest discover -s correctness-sampler-s518 -v
"""
import math
import random
import unittest
from collections import Counter

from engine_sampler import GOLDEN, Rng, f32, sample_token, select_topk_masked

SEEDS = [0, 1, 2, 42, 12345, 2**63, 2**64 - 1, GOLDEN]


def shapes(rng):
    """(logits, mask) shapes: ties, masked maxima, tiny/huge vocab."""
    out = []
    for vocab in (1, 2, 3, 5, 17, 256, 257, 1000, 5000):
        logits = [f32(rng.gauss(0, 4)) for _ in range(vocab)]
        mask = [0 if rng.random() < 0.1 else 1 for _ in range(vocab)]
        if not any(mask):
            mask[0] = 1
        out.append((logits, mask))
    # tie-heavy: few distinct values, masked global max
    logits = [f32(v) for v in ([5.0] * 50 + [3.0] * 50 + [5.0] * 50
                               + [-1.0] * 50)]
    mask = [1] * 200
    mask[0] = mask[100] = 0
    out.append((logits, mask))
    out.append(([f32(1.0)] * 300, [1] * 300))          # all tied
    out.append(([f32(-2e6), f32(-3e6)], [1, 1]))       # below top5 floor
    return out


class TestSeededExpand(unittest.TestCase):
    def test_h1_topk_vs_brute_force(self):
        rng = random.Random(518)
        checked = 0
        for logits, mask in shapes(rng):
            brute = sorted((i for i in range(len(logits)) if mask[i]),
                           key=lambda i: (-logits[i], i))
            for k in (1, 2, 5, 20, 256, 257, 100000):
                ids, vals = select_topk_masked(logits, mask, k)
                self.assertEqual(ids, brute[:k])
                self.assertEqual(vals, [logits[i] for i in brute[:k]])
                checked += 1
        print(f"H1 topk shapes*k checked={checked}")

    def test_h2_path_equivalence_and_top5_invariance(self):
        rng = random.Random(519)
        draws = 0
        for logits, mask in shapes(rng):
            if len(logits) < 3:
                continue
            for temp in (0.1, 0.7, 1.0, 2.0, 10.0):
                for k in (1, 2, 3, 5, 20, 40, 256):
                    for seed in SEEDS:
                        # 4 successive draws on one stream per config
                        streams = []
                        for kw in ({}, {"force_full_sort": True},
                                   {"want_top5": True}):
                            r = Rng(seed)
                            streams.append([sample_token(
                                logits, mask, temp, k, r, **kw)[0]
                                for _ in range(4)])
                            draws += 4
                        self.assertEqual(streams[0], streams[1],
                                         (temp, k, seed))
                        self.assertEqual(streams[0], streams[2],
                                         (temp, k, seed))
        print(f"H2 equivalence draws={draws}")
        self.assertGreaterEqual(draws, 10000)

    def test_h3_rng_consumption_and_seed0(self):
        logits = [f32(v) for v in (3.0, 1.0, 2.0)]
        mask = [1, 1, 0]
        for temp in (0.0, -1.0):  # greedy incl. negative: 0 draws
            r = Rng(42)
            self.assertEqual(sample_token(logits, mask, temp, 20, r,
                                          want_top5=True)[0], 0)
            self.assertEqual((r.draws, r.state), (0, 42))
        for k in (1, 2, 0, 300):  # temp>0: exactly 1 draw, even m=1
            r = Rng(42)
            sample_token(logits, mask, 0.7, k, r)
            self.assertEqual(r.draws, 1)
        r = Rng(7)  # single generatable still draws (oracle differs)
        self.assertEqual(sample_token(logits, [0, 1, 0], 0.7, 0, r)[0], 1)
        self.assertEqual(r.draws, 1)
        a, b = Rng(0), Rng(GOLDEN)  # seed0 == seed golden stream
        self.assertEqual([a.next() for _ in range(1000)],
                         [b.next() for _ in range(1000)])
        r = Rng(42)  # r granularity/range
        for _ in range(10000):
            v = (r.next() >> 40) / 16777216.0
            self.assertTrue(0.0 <= v < 1.0)
            self.assertEqual(v * 16777216, int(v * 16777216))
        # distinct seeds diverge quickly
        firsts = {Rng(s).next() for s in SEEDS}
        self.assertEqual(len(firsts), len(SEEDS) - 1)  # 0 == GOLDEN only

    def test_h4_distribution(self):
        logits = [f32(v) for v in (2.0, 1.0, 0.0, -1.0, 0.5, 10.0)]
        mask = [1, 1, 1, 1, 1, 0]  # masked max never drawn
        n = 200_000
        for temp, k in ((0.7, 0), (1.0, 0), (2.0, 0), (0.7, 3)):
            cand = sorted((i for i in range(6) if mask[i]),
                          key=lambda i: (-logits[i], i))
            if k:
                cand = cand[:k]
            w = {i: math.exp((logits[i] - logits[cand[0]]) / temp)
                 for i in cand}
            tot = sum(w.values())
            r = Rng(20261228)
            counts = Counter(sample_token(logits, mask, temp, k, r)[0]
                             for _ in range(n))
            self.assertNotIn(5, counts)
            for i in cand:
                p = w[i] / tot
                sigma = math.sqrt(n * p * (1 - p))
                self.assertLessEqual(abs(counts[i] - n * p), 5 * sigma,
                                     (temp, k, i, counts[i], n * p))
            print(f"H4 temp={temp} k={k} counts={dict(sorted(counts.items()))}")
        # k=1 always lowest-id argmax, any seed/temp
        for seed in SEEDS:
            for temp in (0.01, 0.7, 100.0):
                self.assertEqual(sample_token(
                    [f32(5), f32(5), f32(1)], [1, 1, 1], temp, 1,
                    Rng(seed))[0], 0)

    def test_characterized_edges(self):
        # greedy below -1e6 floor: top5 scan never fires, returns id 0
        # even though id1 is argmax -- engine characterization, real
        # logits are >> -1e6 so unreachable in practice; pinned here.
        logits = [f32(-3e6), f32(-2e6)]
        self.assertEqual(sample_token(logits, [1, 1], 0.0, 0, Rng(1),
                                      want_top5=True)[0], 0)
        # temp path has no floor: argmax reachable at tiny temp
        self.assertEqual(sample_token(logits, [1, 1], 0.001, 0,
                                      Rng(1))[0], 1)
        # no generatable: temp raises (engine cand_val[0] panic)
        with self.assertRaises(IndexError):
            sample_token(logits, [0, 0], 0.7, 20, Rng(1))
        # NaN temp guard; greedy without want_top5 asserts (caller
        # uses argmax_masked_simd instead)
        with self.assertRaises(ValueError):
            sample_token(logits, [1, 1], float("nan"), 20, Rng(1))
        with self.assertRaises(AssertionError):
            sample_token(logits, [1, 1], 0.0, 20, Rng(1))
        # determinism: same seed+logits -> same 64-draw sequence
        lg = [f32(v) for v in (0.3, 2.1, -0.7, 1.4, 0.9)]
        seqs = []
        for _ in range(2):
            r = Rng(999)
            seqs.append([sample_token(lg, [1] * 5, 0.7, 3, r)[0]
                         for _ in range(64)])
        self.assertEqual(seqs[0], seqs[1])
        self.assertGreater(len(set(seqs[0])), 1)


if __name__ == "__main__":
    unittest.main()
