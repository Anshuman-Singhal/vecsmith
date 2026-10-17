# vecsmith

A from-scratch vector search engine: HNSW approximate nearest neighbors, a
deterministic zero-dependency text embedder, and a CLI that indexes a corpus,
answers queries, and benchmarks recall and latency against brute force.

## Why this exists

Vector search is the retrieval half of every RAG pipeline, and most engineers
only ever touch it through an API. vecsmith is the other side: the actual
index, built by hand. The HNSW graph, the beam search, the neighbor-selection
heuristic, the hashed TF-IDF embedder, all of it is readable Python with no
dependencies and no network calls. It exists so you can see exactly what an
ANN index does and measure what it costs.

## How it works

- **Index:** Hierarchical Navigable Small World graphs (Malkov and Yashunin,
  2018). Layer 0 holds every vector; higher layers hold exponentially fewer
  nodes and act as express lanes. Insert descends greedily from the top, then
  beam-searches each layer and connects with the diversity-promoting neighbor
  heuristic from the paper.
- **Embeddings:** `HashedTfidfEmbedder` maps text to L2-normalized vectors
  with MD5 feature hashing over word unigrams and bigrams, signed hashing to
  soften collisions, and corpus-fit IDF weights. Deterministic across runs.
  It is a lexical baseline on purpose; the `Embedder` interface is three
  methods, so a neural model drops in without touching the index or CLI.
- **Benchmark:** `bench` scores recall@k against brute force and reports
  p50/p99 query latency, using topic labels in the demo corpus as ground
  truth.

## Run it

Python 3.9+, no dependencies, no API keys, works offline.

```bash
./demo.sh
```

That generates a 900-document, 6-topic synthetic corpus, builds the index,
runs a sample query, benchmarks recall and latency vs brute force, and runs
the test suite. Under two minutes end to end.

Or drive it yourself:

```bash
# index your own corpus (.jsonl, .json, or a directory of .txt/.md)
python3 -m vecsmith index --input demo/corpus.jsonl --index ./my-index

# search it
python3 -m vecsmith query --index ./my-index \
  --q "how do databases stay consistent during network partitions" --k 5

# measure it
python3 -m vecsmith bench --index ./my-index --k 10 --queries 60

# inspect it
python3 -m vecsmith stats --index ./my-index

# test it
python3 -m unittest discover tests
```

## Tech stack

- **Pure Python 3, zero dependencies.** The whole engine is ~700 lines across
  `hnsw.py`, `embed.py`, `store.py`, and `cli.py`.
- **HNSW from scratch:** multi-layer graph, exponential level assignment,
  greedy descent, ef-sized beam search, and the paper's neighbor-selection
  heuristic with bidirectional link pruning.
- **Deterministic everything:** seeded PRNG for level assignment and corpus
  generation, MD5 feature hashing (stable, unlike salted `hash()`), JSON
  persistence for the index, embedder, and document store.

## Project structure

```
vecsmith/
  vecsmith/
    hnsw.py     HNSW index: insert, query, brute force, save/load
    embed.py    HashedTfidfEmbedder + the 3-method Embedder interface
    store.py    DocStore and corpus readers (.jsonl/.json/txt dirs)
    cli.py      index / query / bench / stats commands
    __main__.py `python -m vecsmith` entry point
  demo/
    gen_corpus.py  deterministic topic-clustered corpus + query docs
  tests/
    test_hnsw.py       recall, determinism, persistence, edge cases
    test_embed_cli.py  embedder properties + CLI end to end
  demo.sh       one-command full demo
```

## What a recruiter should notice

The interesting part is not that it searches, it is that the numbers hold up:
high recall@k against exact brute force with order-of-magnitude lower query
latency, measured live by the benchmark instead of claimed in prose. The
HNSW implementation follows the paper faithfully (including the neighbor
heuristic most tutorials skip), the embedder is honest about being a lexical
baseline with a clean seam for a real model, and the whole thing runs offline
with no dependencies. That combination, correct algorithm plus measured
tradeoffs plus clean seams, is what production retrieval work looks like.

## License

MIT. See LICENSE.
