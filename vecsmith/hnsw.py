"""HNSW approximate nearest neighbor index, implemented from scratch.

Reference: Malkov and Yashunin, "Efficient and robust approximate nearest
neighbor search using Hierarchical Navigable Small World graphs" (2018).

The index stores one undirected graph per layer. Layer 0 holds every vector;
higher layers hold exponentially fewer nodes and act as express lanes for the
greedy descent. All vectors are expected to be L2-normalized, so distance is
1 - cosine similarity. Pure Python, no dependencies.
"""

import heapq
import math
import random


def cosine_distance(a, b):
    """1 - cosine similarity. Assumes a and b are L2-normalized."""
    s = 0.0
    for x, y in zip(a, b):
        s += x * y
    return 1.0 - s


class HNSWIndex:
    def __init__(self, dim, M=16, ef_construction=128, seed=42,
                 distance=cosine_distance):
        self.dim = dim
        self.M = M
        self.Mmax0 = M * 2
        self.ef_construction = ef_construction
        self.m_l = 1.0 / math.log(M)
        self.distance = distance
        self._rng = random.Random(seed)
        self._data = []        # idx -> vector (list of floats)
        self._levels = []      # idx -> top layer of the node
        self._links = []       # layer -> {idx -> [neighbor idx]}
        self._entry = None     # entry point node id
        self._max_level = -1

    # ------------------------------------------------------------------
    # core operations
    # ------------------------------------------------------------------

    def __len__(self):
        return len(self._data)

    def _random_level(self):
        # Exponentially decaying level: P(level >= l) drops fast, so the
        # hierarchy stays shallow while still giving long-range links.
        r = self._rng.random()
        while r <= 0.0:  # guard against log(0)
            r = self._rng.random()
        return int(-math.log(r) * self.m_l)

    def _search_layer(self, q, entry, ef, layer):
        """Beam search on one layer. Returns [(dist, idx)] sorted ascending."""
        dist = self.distance
        data = self._data
        links = self._links[layer]
        visited = {entry}
        d0 = dist(q, data[entry])
        candidates = [(d0, entry)]   # min-heap: expand nearest first
        results = [(-d0, entry)]     # max-heap: keep the ef nearest
        while candidates:
            d, node = heapq.heappop(candidates)
            furthest = -results[0][0]
            if d > furthest:
                break
            for nb in links.get(node, ()):
                if nb in visited:
                    continue
                visited.add(nb)
                dn = dist(q, data[nb])
                if len(results) < ef or dn < furthest:
                    heapq.heappush(candidates, (dn, nb))
                    heapq.heappush(results, (-dn, nb))
                    if len(results) > ef:
                        heapq.heappop(results)
                    furthest = -results[0][0]
        return sorted((-neg_d, idx) for neg_d, idx in results)

    def _greedy(self, q, entry, layer):
        """Walk downhill on one layer until no neighbor is closer."""
        dist = self.distance
        data = self._data
        links = self._links[layer]
        best = entry
        best_d = dist(q, data[entry])
        improved = True
        while improved:
            improved = False
            for nb in links.get(best, ()):
                d = dist(q, data[nb])
                if d < best_d:
                    best_d = d
                    best = nb
                    improved = True
        return best

    def _select_neighbors(self, q, candidates, M):
        """HNSW neighbor-selection heuristic: prefer candidates that are
        closer to q than to any already-selected neighbor. This keeps the
        graph diverse instead of clustering every edge around one dense spot."""
        selected = []
        rejected = []
        for d, node in sorted(candidates):
            if len(selected) >= M:
                break
            keep = True
            vec = self._data[node]
            for _, other in selected:
                if self.distance(vec, self._data[other]) < d:
                    keep = False
                    break
            if keep:
                selected.append((d, node))
            else:
                rejected.append((d, node))
        for d, node in rejected:  # fill up from the rejected pool if short
            if len(selected) >= M:
                break
            selected.append((d, node))
        return [node for _, node in selected]

    def add(self, vec):
        """Insert a vector. Returns its integer id."""
        if len(vec) != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {len(vec)}")
        idx = len(self._data)
        self._data.append(list(vec))
        level = self._random_level()
        self._levels.append(level)
        while len(self._links) <= level:
            self._links.append({})
        for layer in range(level + 1):
            self._links[layer][idx] = []

        if self._entry is None:
            self._entry = idx
            self._max_level = level
            return idx

        # 1. greedy descent from the top layer to just above the new level
        entry = self._entry
        for layer in range(self._max_level, level, -1):
            entry = self._greedy(vec, entry, layer)

        # 2. connect on each layer at or below the new level
        for layer in range(min(level, self._max_level), -1, -1):
            M = self.M if layer > 0 else self.Mmax0
            found = self._search_layer(vec, entry, self.ef_construction, layer)
            neighbors = self._select_neighbors(vec, found, M)
            self._links[layer][idx].extend(neighbors)
            for nb in neighbors:
                self._links[layer][nb].append(idx)
                if len(self._links[layer][nb]) > M:
                    pruned = [
                        (self.distance(self._data[nb], self._data[x]), x)
                        for x in self._links[layer][nb]
                    ]
                    self._links[layer][nb] = self._select_neighbors(
                        self._data[nb], pruned, M)
            entry = found[0][1]

        if level > self._max_level:
            self._entry = idx
            self._max_level = level
        return idx

    def query(self, vec, k=10, ef=None):
        """Return [(dist, idx)] of the k approximate nearest neighbors."""
        if self._entry is None:
            return []
        ef = max(ef or self.ef_construction // 2, k)
        entry = self._entry
        for layer in range(self._max_level, 0, -1):
            entry = self._greedy(vec, entry, layer)
        found = self._search_layer(vec, entry, ef, 0)
        return found[:k]

    def brute_force(self, vec, k=10):
        """Exact top-k by linear scan. Used to measure recall in benchmarks."""
        scored = [(self.distance(vec, v), i) for i, v in enumerate(self._data)]
        scored.sort(key=lambda t: t[0])
        return scored[:k]

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------

    def to_dict(self):
        return {
            "dim": self.dim,
            "M": self.M,
            "ef_construction": self.ef_construction,
            "data": self._data,
            "levels": self._levels,
            "links": [
                {str(node): nbrs for node, nbrs in layer.items()}
                for layer in self._links
            ],
            "entry": self._entry,
            "max_level": self._max_level,
        }

    @classmethod
    def from_dict(cls, d):
        index = cls(dim=d["dim"], M=d["M"],
                    ef_construction=d["ef_construction"])
        index._data = [list(v) for v in d["data"]]
        index._levels = list(d["levels"])
        index._links = [
            {int(node): list(nbrs) for node, nbrs in layer.items()}
            for layer in d["links"]
        ]
        index._entry = d["entry"]
        index._max_level = d["max_level"]
        return index
