"""Deterministic text embeddings with no model and no network.

HashedTfidfEmbedder turns text into L2-normalized vectors using feature
hashing over word unigrams and bigrams, weighted by TF-IDF statistics fit on
the indexed corpus. Hashing is MD5-based (stable across runs, unlike the
salted builtin hash), and collisions are softened with signed hashing.

This is a baseline embedder, not a neural one: it captures lexical overlap,
not deep semantics. The Embedder interface is deliberately tiny so a real
embedding model can be dropped in later without touching the index or CLI.
"""

import hashlib
import math
import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text):
    words = _TOKEN_RE.findall(text.lower())
    grams = list(words)
    grams.extend(a + " " + b for a, b in zip(words, words[1:]))
    return grams


def _hash_token(token):
    h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
    return h


class Embedder:
    """Minimal interface. fit() is optional; embed() must return a
    normalized list of floats of length dim."""
    dim = 0

    def fit(self, texts):
        pass

    def embed(self, text):
        raise NotImplementedError


class HashedTfidfEmbedder(Embedder):
    def __init__(self, dim=384):
        self.dim = dim
        self._idf = None

    def fit(self, texts):
        """Two-pass setup: count document frequency per hash bucket, then
        derive smoothed IDF weights."""
        dim = self.dim
        texts = list(texts)
        df = [0] * dim
        for text in texts:
            seen = set()
            for tok in _tokens(text):
                seen.add(_hash_token(tok) % dim)
            for b in seen:
                df[b] += 1
        n = max(len(texts), 1)
        self._idf = [math.log((1.0 + n) / (1.0 + d)) + 1.0 for d in df]
        return self

    def embed(self, text):
        if self._idf is None:
            raise RuntimeError("embedder not fit: call fit(texts) first")
        dim = self.dim
        acc = [0.0] * dim
        for tok in _tokens(text):
            h = _hash_token(tok)
            b = h % dim
            sign = 1.0 if (h >> 32) & 1 else -1.0  # signed hashing
            acc[b] += sign
        vec = [0.0] * dim
        idf = self._idf
        for b, tf in enumerate(acc):
            if tf:
                # sublinear TF keeps one repeated word from dominating
                vec[b] = math.copysign(1.0 + math.log(abs(tf)), tf) * idf[b]
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            return vec
        return [x / norm for x in vec]

    def to_dict(self):
        return {"dim": self.dim, "idf": self._idf}

    @classmethod
    def from_dict(cls, d):
        emb = cls(dim=d["dim"])
        emb._idf = list(d["idf"])
        return emb
