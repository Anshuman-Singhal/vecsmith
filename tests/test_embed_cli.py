"""Tests for the embedder and the CLI end to end."""

import json
import math
import os
import tempfile
import unittest

from vecsmith.cli import main as cli_main
from vecsmith.embed import HashedTfidfEmbedder


class TestEmbedder(unittest.TestCase):
    def setUp(self):
        self.texts = [
            "the write-ahead log flushes dirty pages before commit",
            "the raft leader elects a new coordinator after timeouts",
            "the gradient estimate clips exploding updates during training",
        ]
        self.emb = HashedTfidfEmbedder(dim=128).fit(self.texts)

    def test_vectors_are_normalized(self):
        for t in self.texts:
            v = self.emb.embed(t)
            self.assertEqual(len(v), 128)
            norm = math.sqrt(sum(x * x for x in v))
            self.assertAlmostEqual(norm, 1.0, places=9)

    def test_deterministic(self):
        a = self.emb.embed(self.texts[0])
        b = self.emb.embed(self.texts[0])
        self.assertEqual(a, b)

    def test_similar_texts_closer(self):
        v0 = self.emb.embed(self.texts[0])
        v0b = self.emb.embed("dirty pages flush from the write-ahead log")
        v1 = self.emb.embed(self.texts[1])

        def dist(a, b):
            return 1.0 - sum(x * y for x, y in zip(a, b))

        self.assertLess(dist(v0, v0b), dist(v0, v1))

    def test_embed_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            HashedTfidfEmbedder(dim=32).embed("hello")

    def test_save_load_roundtrip(self):
        restored = HashedTfidfEmbedder.from_dict(self.emb.to_dict())
        self.assertEqual(restored.embed(self.texts[2]),
                         self.emb.embed(self.texts[2]))


class TestCLIEndToEnd(unittest.TestCase):
    def test_index_query_bench_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = os.path.join(tmp, "corpus.jsonl")
            docs = []
            topics = ["databases", "networking"]
            for t_i, topic in enumerate(topics):
                for d in range(20):
                    docs.append({"id": f"{topic}-{d}",
                                 "text": f"{topic} concepts {topic} systems "
                                         f"design patterns example {d}",
                                 "topic": topic})
                docs.append({"id": f"q-{topic}",
                             "text": f"how do {topic} systems work",
                             "topic": topic, "is_query": True})
            with open(corpus, "w") as f:
                for doc in docs:
                    f.write(json.dumps(doc) + "\n")
            index_dir = os.path.join(tmp, "index")
            rc = cli_main(["index", "--input", corpus, "--index", index_dir,
                           "--dim", "64", "--m", "8", "--ef-construction",
                           "32"])
            self.assertEqual(rc, 0)
            rc = cli_main(["stats", "--index", index_dir])
            self.assertEqual(rc, 0)
            rc = cli_main(["query", "--index", index_dir,
                           "--q", "how do databases systems work", "--k", "3"])
            self.assertEqual(rc, 0)
            rc = cli_main(["bench", "--index", index_dir, "--k", "5",
                           "--queries", "2"])
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
