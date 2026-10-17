"""Tests for the HNSW index. Run: python -m unittest discover tests"""

import math
import random
import unittest

from vecsmith.hnsw import HNSWIndex


def clustered_vectors(n=300, dim=16, clusters=4, seed=1):
    rng = random.Random(seed)
    centers = [[rng.gauss(0, 5) for _ in range(dim)] for _ in range(clusters)]
    vecs = []
    for i in range(n):
        c = centers[i % clusters]
        v = [x + rng.gauss(0, 1) for x in c]
        norm = math.sqrt(sum(x * x for x in v))
        vecs.append([x / norm for x in v])
    return vecs


def recall_at(index, vecs, k=10, ef=64):
    hits = 0
    total = 0
    for i, v in enumerate(vecs):
        approx = {idx for _, idx in index.query(v, k=k, ef=ef)}
        exact = {idx for _, idx in index.brute_force(v, k=k)}
        hits += len(approx & exact)
        total += k
    return hits / total


class TestHNSW(unittest.TestCase):
    def setUp(self):
        self.vecs = clustered_vectors()
        self.index = HNSWIndex(dim=16, M=12, ef_construction=64, seed=42)
        for v in self.vecs:
            self.index.add(v)

    def test_recall_on_clustered_data(self):
        r = recall_at(self.index, self.vecs[:40])
        self.assertGreaterEqual(r, 0.95, f"recall too low: {r}")

    def test_query_returns_k_sorted(self):
        hits = self.index.query(self.vecs[0], k=10)
        self.assertEqual(len(hits), 10)
        dists = [d for d, _ in hits]
        self.assertEqual(dists, sorted(dists))

    def test_self_is_nearest(self):
        hits = self.index.query(self.vecs[5], k=3)
        self.assertEqual(hits[0][1], 5)
        self.assertAlmostEqual(hits[0][0], 0.0, places=9)

    def test_deterministic_with_seed(self):
        a = HNSWIndex(dim=16, M=12, ef_construction=64, seed=9)
        b = HNSWIndex(dim=16, M=12, ef_construction=64, seed=9)
        for v in self.vecs[:50]:
            a.add(v)
            b.add(v)
        qa = a.query(self.vecs[0], k=5)
        qb = b.query(self.vecs[0], k=5)
        self.assertEqual([i for _, i in qa], [i for _, i in qb])

    def test_save_load_roundtrip(self):
        d = self.index.to_dict()
        restored = HNSWIndex.from_dict(d)
        self.assertEqual(len(restored), len(self.index))
        qa = self.index.query(self.vecs[3], k=5)
        qb = restored.query(self.vecs[3], k=5)
        self.assertEqual([i for _, i in qa], [i for _, i in qb])

    def test_empty_index(self):
        index = HNSWIndex(dim=16)
        self.assertEqual(index.query([0.25] * 16), [])

    def test_single_vector(self):
        index = HNSWIndex(dim=4, seed=3)
        index.add([1.0, 0.0, 0.0, 0.0])
        hits = index.query([1.0, 0.0, 0.0, 0.0], k=5)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][1], 0)

    def test_dim_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            self.index.add([0.1] * 8)


if __name__ == "__main__":
    unittest.main()
