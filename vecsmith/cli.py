"""Command line interface: index, query, bench, stats."""

import argparse
import json
import os
import sys
import time

from .embed import HashedTfidfEmbedder
from .hnsw import HNSWIndex
from .store import DocStore, read_corpus

INDEX_FILES = ("docs.json", "embedder.json", "hnsw.json")


def _paths(index_dir):
    return [os.path.join(index_dir, name) for name in INDEX_FILES]


def cmd_index(args):
    store = read_corpus(args.input)
    if len(store) == 0:
        print("no documents found", file=sys.stderr)
        return 1
    print(f"read {len(store)} documents from {args.input}")
    t0 = time.perf_counter()
    embedder = HashedTfidfEmbedder(dim=args.dim).fit(
        d["text"] for d in store.docs)
    t1 = time.perf_counter()
    print(f"fit embedder (dim={args.dim}) in {t1 - t0:.2f}s")

    index = HNSWIndex(dim=args.dim, M=args.m,
                      ef_construction=args.ef_construction, seed=args.seed)
    t0 = time.perf_counter()
    for i, doc in enumerate(store.docs):
        index.add(embedder.embed(doc["text"]))
        if (i + 1) % 500 == 0:
            print(f"  indexed {i + 1}/{len(store)} ...")
    t1 = time.perf_counter()
    print(f"built HNSW index in {t1 - t0:.2f}s "
          f"({(t1 - t0) / max(len(store), 1) * 1000:.1f} ms/doc)")

    os.makedirs(args.index, exist_ok=True)
    docs_path, emb_path, hnsw_path = _paths(args.index)
    store.save(docs_path)
    with open(emb_path, "w", encoding="utf-8") as f:
        json.dump(embedder.to_dict(), f)
    with open(hnsw_path, "w", encoding="utf-8") as f:
        json.dump(index.to_dict(), f)
    print(f"saved index to {args.index}/")
    return 0


def _load(index_dir):
    docs_path, emb_path, hnsw_path = _paths(index_dir)
    for p in (docs_path, emb_path, hnsw_path):
        if not os.path.exists(p):
            print(f"missing {p}: run `index` first", file=sys.stderr)
            sys.exit(1)
    store = DocStore.load(docs_path)
    with open(emb_path, encoding="utf-8") as f:
        embedder = HashedTfidfEmbedder.from_dict(json.load(f))
    with open(hnsw_path, encoding="utf-8") as f:
        index = HNSWIndex.from_dict(json.load(f))
    return store, embedder, index


def cmd_query(args):
    store, embedder, index = _load(args.index)
    q = embedder.embed(args.q)
    t0 = time.perf_counter()
    hits = index.query(q, k=args.k, ef=args.ef)
    dt = (time.perf_counter() - t0) * 1000
    print(f"top {args.k} for: {args.q!r}  ({dt:.2f} ms)")
    for rank, (dist, idx) in enumerate(hits, 1):
        doc = store.get(idx)
        snippet = " ".join(doc["text"].split())[:160]
        print(f"\n[{rank}] id={doc['id']} dist={dist:.4f}")
        print(f"     {snippet}...")
    return 0


def cmd_bench(args):
    """Recall and latency vs brute force, using topic labels in doc meta as
    ground truth (docs sharing the query's topic count as relevant)."""
    store, embedder, index = _load(args.index)
    topics = {}
    for i, doc in enumerate(store.docs):
        topics.setdefault(doc["meta"].get("topic"), []).append(i)
    queries = []
    for i, doc in enumerate(store.docs):
        if doc["meta"].get("is_query"):
            queries.append((doc["meta"]["topic"], doc["text"]))
    if not queries:
        print("no query docs found (need docs with meta.is_query=true)",
              file=sys.stderr)
        return 1
    queries = queries[:args.queries]
    k = args.k

    # HNSW pass
    t0 = time.perf_counter()
    recalls = []
    lat = []
    for topic, text in queries:
        q = embedder.embed(text)
        s = time.perf_counter()
        hits = index.query(q, k=k, ef=args.ef)
        lat.append((time.perf_counter() - s) * 1000)
        got = {idx for _, idx in hits}
        relevant = set(topics[topic])
        recalls.append(len(got & relevant) / min(k, len(relevant)))
    hnsw_time = time.perf_counter() - t0

    # brute force pass
    t0 = time.perf_counter()
    for topic, text in queries:
        q = embedder.embed(text)
        index.brute_force(q, k=k)
    brute_time = time.perf_counter() - t0

    lat.sort()
    p50 = lat[len(lat) // 2]
    p99 = lat[int(len(lat) * 0.99)]
    print(f"queries: {len(queries)}   k={k}   ef={args.ef}   "
          f"docs: {len(store)}")
    print(f"recall@{k}: {sum(recalls) / len(recalls):.3f} "
          f"(min {min(recalls):.3f})")
    print(f"HNSW latency: p50 {p50:.2f} ms, p99 {p99:.2f} ms, "
          f"total {hnsw_time:.2f}s")
    print(f"brute force total: {brute_time:.2f}s "
          f"({brute_time / max(hnsw_time, 1e-9):.1f}x slower)")
    return 0


def cmd_stats(args):
    store, _, index = _load(args.index)
    layers = {}
    for lv in index._levels:
        layers[lv] = layers.get(lv, 0) + 1
    avg_deg = (sum(len(nbrs) for layer in index._links for nbrs in
                   layer.values()) / max(len(index), 1))
    print(f"documents: {len(store)}")
    print(f"dim: {index.dim}   M: {index.M}   "
          f"ef_construction: {index.ef_construction}")
    print(f"layers: {dict(sorted(layers.items()))}")
    print(f"avg degree: {avg_deg:.1f}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="vecsmith",
        description="From-scratch HNSW vector search. No deps, no network.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index", help="build an index from a corpus")
    p.add_argument("--input", required=True,
                   help=".jsonl/.json file or directory of .txt/.md")
    p.add_argument("--index", required=True, help="output directory")
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--m", type=int, default=16)
    p.add_argument("--ef-construction", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("query", help="search the index")
    p.add_argument("--index", required=True)
    p.add_argument("--q", required=True, help="query text")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--ef", type=int, default=64)
    p.set_defaults(func=cmd_query)

    p = sub.add_parser("bench", help="recall/latency vs brute force")
    p.add_argument("--index", required=True)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--ef", type=int, default=64)
    p.add_argument("--queries", type=int, default=60)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("stats", help="index statistics")
    p.add_argument("--index", required=True)
    p.set_defaults(func=cmd_stats)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
