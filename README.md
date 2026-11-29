# vecsmith

A from-scratch vector search engine: HNSW approximate nearest neighbors, a
deterministic zero-dependency text embedder, and a CLI that indexes a corpus,
answers queries, and benchmarks topic recall and latency, with brute force
timed as the latency baseline.

For the full picture (component map, data flow, algorithm details, storage
format, what the tests and bench do and do not establish, and known
limitations), see [ARCHITECTURE.md](ARCHITECTURE.md).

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
- **Benchmark:** `bench` scores topic recall@k (returned documents sharing
  the query's topic label count as relevant) and reports p50/p99 query
  latency, with brute force timed as the latency baseline. Agreement with
  brute-force results is measured separately, in the test suite. See
  ARCHITECTURE.md for why that distinction matters.

## Run it

Python 3.9+, no dependencies, no API keys, works offline.

```bash
./demo.sh
```

That generates a 900-document, 6-topic synthetic corpus, builds the index,
runs a sample query, benchmarks topic recall and latency (brute force timed
as the baseline), and runs the test suite. Under two minutes end to end.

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
  ARCHITECTURE.md  deep dive: algorithms, storage, correctness, limits
```

## Results

Measured with `bench` (60 queries, k=10, M=12, ef_construction=64, ef=64),
pure Python on a single core:

| Corpus | topic recall@10 | HNSW p50 / p99 | Brute force vs HNSW | Build cost |
|---|---|---|---|---|
| 960 docs (`./demo.sh`) | 1.000 | 2.7 / 3.3 ms | 3.8x slower | 23 ms/doc |
| 4,056 docs | 1.000 | 4.9 / 8.1 ms | 8.3x slower | 31 ms/doc |

Two things to read into this, and two things not to:

- **The gap widens with scale.** Query cost grows roughly logarithmically
  for HNSW and linearly for brute force, so a 4x larger corpus took the
  speedup from 3.8x to 8.3x. At these sizes brute force is still fine;
  the index starts to earn its keep as the corpus grows.
- **You pay at insert time.** Build cost is the tradeoff for fast queries,
  and it grows with corpus size too, because every insert is itself a
  graph search.
- **Perfect recall here is an easy case.** The synthetic corpus has six
  well-separated topics. Real embeddings are messier, so expect to trade
  `ef` (latency) for recall, which is exactly what `bench` is for.
- **The bench queries are not held out.** `gen_corpus.py` writes the query
  documents into the same corpus file as the regular documents, and the
  index step indexes all of it, so every bench query is in the index and
  its nearest hit is itself. That inflates the topic recall above. Read
  the correctness section of ARCHITECTURE.md before quoting the 1.000.

## Design decisions and tradeoffs

- **Lexical embedder, on purpose.** A neural model would retrieve better but
  would add a dependency, a download, and nondeterminism. Hashed TF-IDF keeps
  the index the subject of the project and keeps every run reproducible. The
  `Embedder` interface is three methods, so swapping in a real model touches
  nothing else.
- **MD5 instead of Python's `hash()`.** Python salts `hash()` per process,
  which would make a saved index map text to different features after a
  restart. A stable hash makes persistence correct, not just convenient.
- **The neighbor-selection heuristic, not just "M nearest."** Plain nearest
  neighbors tend to link a node only to its own cluster, which strands
  queries in the wrong region of the graph. The paper's heuristic keeps
  diverse links, and that matters most on clustered data like this corpus.
- **JSON persistence.** Slower and larger than a binary format, but you can
  open the index and see the graph. For a learning tool, inspectability won.

## License

MIT. See LICENSE.
