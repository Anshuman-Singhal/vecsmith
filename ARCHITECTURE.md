# vecsmith, in depth

This document explains how vecsmith actually works: what each file does, how
a document moves through the system, why the algorithms are shaped the way
they are, and where the limits are. It describes the code as it is, not as a
roadmap. Anything promised here can be found in the source.

## What it is, and why it is built this way

vecsmith is a small vector search engine in pure Python. It takes a corpus of
text documents, turns each document into a fixed-length vector, builds an
HNSW (Hierarchical Navigable Small World) graph over those vectors, and then
answers nearest-neighbor queries against the graph instead of scanning every
vector.

It exists as a learning artifact. Production vector databases hide the index
behind an API. Here the index is the project, so the priorities are:

- Readability over speed. The whole engine is four modules in the `vecsmith`
  package, with no third-party dependencies.
- Determinism over cleverness. The same corpus, seed, and settings produce
  the same index and the same answers on every run.
- Measured tradeoffs over claimed ones. The `bench` command and the test
  suite put numbers on recall and latency instead of asserting them.

That ordering explains most design decisions below, including the lexical
embedder and JSON persistence.

## Component map

### `vecsmith/hnsw.py`: the index

`HNSWIndex` is the core. It owns the vectors, the per-layer graphs, and the
four operations everything else uses: `add`, `query`, `brute_force`, and
`to_dict` / `from_dict` for persistence. It also defines `cosine_distance`,
the default distance function: `1 - dot(a, b)`, which equals cosine distance
only because callers are expected to pass L2-normalized vectors. The index
does not check normalization.

### `vecsmith/embed.py`: text to vectors

Two things live here:

- `Embedder`, the interface: a `dim` attribute, an optional `fit(texts)`
  method, and `embed(text)`, which must return a normalized list of floats of
  length `dim`.
- `HashedTfidfEmbedder`, the one implementation. It maps text into `dim`
  buckets (384 by default) using MD5 feature hashing over word unigrams and
  bigrams, then weights buckets by inverse document frequency fit on the
  corpus.

### `vecsmith/store.py`: documents and corpus reading

`DocStore` is an ordered list of documents, each a dict with `id`, `text`,
and `meta`. Order matters: the document at position `i` in the store is the
document whose vector got id `i` in the index. Nothing joins the two later;
the shared position is the join.

`read_corpus(path)` builds a `DocStore` from a `.jsonl` file, a `.json`
array, or a directory of `.txt` / `.md` files. Extra keys in JSON input
(anything other than `id` and `text`) become `meta`.

### `vecsmith/cli.py`: the four commands

`index`, `query`, `bench`, and `stats`, wired up with `argparse` in `main()`.
This module is the only place that knows about the on-disk index format
(three JSON files, see Storage below). It hardcodes
`HashedTfidfEmbedder` in both the indexing path and the loading path, which
matters if you want to swap embedders (see Extending it).

### `vecsmith/__main__.py` and `vecsmith/__init__.py`

`__main__.py` makes `python3 -m vecsmith ...` work by calling
`cli.main()`. `pyproject.toml` also registers a `vecsmith` console script
pointing at the same function. `__init__.py` re-exports `HNSWIndex`,
`cosine_distance`, `Embedder`, `HashedTfidfEmbedder`, and `DocStore` so the
package can be used as a library.

### `demo/gen_corpus.py` and `demo.sh`

`gen_corpus.py` writes a synthetic corpus: six topics (databases,
distributed-systems, machine-learning, networking, security,
programming-languages), each with its own nouns, verbs, and sentence
templates, sampled with a fixed seed (7 by default). Documents are 3 to 5
templated sentences. It also writes query documents, flagged with
`is_query: true` in their metadata, which `bench` later uses.

`demo.sh` runs the full path end to end: generate 900 documents, build an
index, run one sample query, benchmark, and run the tests.

### `tests/`

`test_hnsw.py` tests the index in isolation on synthetic clustered vectors.
`test_embed_cli.py` tests embedder properties and runs the CLI end to end on
a small corpus. Details and limits are under Correctness below.

## Data flow through a full run

### Indexing (`vecsmith index --input ... --index DIR`)

1. `read_corpus` loads every document into a `DocStore`, in input order. For
   a directory, files are read in sorted filename order. For JSON input, a
   missing `id` falls back to the document's line or array position.
2. `HashedTfidfEmbedder.fit` makes one pass over all document texts to count
   document frequency per hash bucket, then computes one IDF weight per
   bucket.
3. The CLI creates an `HNSWIndex` and, for each document in store order,
   embeds the text and calls `index.add(vector)`. The vector's id is its
   insertion position, which is what keeps index ids aligned with store
   positions.
4. The CLI writes three files into the index directory: `docs.json`,
   `embedder.json`, and `hnsw.json`.

Indexing an empty corpus is an error: the command prints `no documents
found` and returns 1.

### Querying (`vecsmith query --index DIR --q "..." --k 5`)

1. `_load` reads the three files back. If any is missing it prints which one
   and exits with status 1.
2. The saved embedder embeds the query text with the IDF weights fit at
   index time. The query is never refit.
3. `index.query(vector, k, ef)` descends the graph (see Search below) and
   returns `(distance, id)` pairs, nearest first.
4. The CLI looks each id up in the `DocStore` by position and prints the id,
   the distance, and the first 160 characters of the document text with
   whitespace collapsed.

### Benchmarking (`vecsmith bench --index DIR`)

1. `_load` loads the index as above.
2. The command groups document positions by `meta["topic"]` and collects
   every document whose metadata has a truthy `is_query` as a query, capped
   by `--queries` (60 by default). With no query documents it returns 1.
3. HNSW pass: each query is embedded and searched. Recall for a query is the
   fraction of returned ids that share the query's topic, divided by
   `min(k, number of documents with that topic)`. Per-query latency is
   recorded around the `index.query` call only.
4. Brute-force pass: each query is run through `index.brute_force` and timed
   in total. The brute-force results themselves are discarded; this pass
   exists only to time the linear scan for comparison.
5. Output: mean and minimum topic recall, p50 and p99 HNSW latency, total
   HNSW time, total brute-force time, and the ratio between them.

One point that is easy to misread: `bench` recall is topic recall, not
agreement with brute force. The two measure different things, and the
section on correctness below keeps them separate.

### Stats (`vecsmith stats --index DIR`)

Loads the index and prints document count, `dim`, `M`, `ef_construction`, a
histogram of node counts per layer, and average degree. Average degree here
is the total number of links across all layers divided by the number of
documents, so it mixes layers rather than reporting per-layer degree. This
command reads the index's private fields directly; it is a diagnostic, not
part of the library API.

## The HNSW index in detail

### Layout

State is four parallel structures:

- `_data`: list of vectors, indexed by node id.
- `_levels`: list of each node's top layer.
- `_links`: list of layers; each layer is a dict from node id to a list of
  neighbor ids. Links are stored on both endpoints, so the graph is
  undirected.
- `_entry` and `_max_level`: the entry point node and the highest layer in
  the graph. Search always starts at the entry point.

### Level assignment

Each inserted node gets a random top layer:

```text
level = int(-log(r) * m_l),  where m_l = 1 / log(M), r uniform in (0, 1)
```

The draw comes from a `random.Random` instance seeded at construction
(42 by default). Most nodes land on layer 0, a few reach layer 1, and very
few reach higher. That exponential falloff is what keeps the upper layers
sparse enough to act as shortcuts. Because the generator is only drawn from
inside `_random_level`, one draw per insert, the same seed and the same
insertion order always produce the same levels.

### Insert (`add`)

1. Check the vector length against `dim`; a mismatch raises `ValueError`.
2. Append the vector, draw its level, and create empty neighbor lists for it
   on every layer it occupies.
3. If the graph was empty, the node becomes the entry point and insertion
   ends.
4. Greedy descent: starting at the current entry point, walk from the top
   layer down to just above the new node's level. On each of those layers,
   repeatedly move to whichever neighbor is closest to the new vector until
   no neighbor is closer (`_greedy`).
5. Connection: on each layer from `min(new level, max level)` down to 0,
   run a beam search (`_search_layer`) with width `ef_construction` from the
   current entry point, choose neighbors with `_select_neighbors`, and link
   both ways. The degree cap is `M` on layers above 0 and `Mmax0 = 2 * M` on
   layer 0, since layer 0 carries all of the fine-grained search.
6. Pruning: when a neighbor's list grows past the cap because of the new
   back-link, its list is rebuilt by running `_select_neighbors` again, this
   time from that neighbor's point of view over its current neighbors.
7. The closest node found on this layer becomes the entry point for the next
   layer down. If the new node's level is above the current maximum, it
   becomes the graph entry point.

Insert cost is the reason build time is noticeable: every insert is itself
a search, plus the pruning work on touched neighbors.

### Beam search on one layer (`_search_layer`)

This is the workhorse for both insert and query. It keeps:

- `candidates`, a min-heap of nodes to expand, nearest first.
- `results`, a max-heap (stored as negated distances) holding the `ef`
  nearest nodes seen so far. The top of this heap is the worst node still
  kept, called `furthest` in the code.
- `visited`, a set so each node is scored at most once per search.

A neighbor is only pushed if the result set is not full yet or it is closer
than `furthest`. Expansion stops when the nearest unexpanded candidate is
farther than `furthest`, since nothing reachable through it can improve the
result set. The return value is the result set sorted by distance.

The width `ef` is the main quality knob: larger `ef` visits more nodes,
finds better neighbors, and costs more time.

### Neighbor selection (`_select_neighbors`)

Picking the `M` nearest candidates would link a node mostly to one dense
cluster and leave the graph poorly connected elsewhere. Instead the code
follows the heuristic from the HNSW paper:

- Walk candidates in distance order.
- Keep a candidate only if it is closer to the query point than it is to
  every already-kept neighbor. A candidate that fails this is closer to an
  existing neighbor than to the point itself, so an edge to it adds little
  reach.
- If fewer than `M` candidates survive, fill the remaining slots from the
  rejected pool, still in distance order.

The fill step means the degree cap is still reached on sparse layers, at
the cost of some of the diversity the first pass was protecting.

### Query (`query`)

1. If the index is empty, return an empty list.
2. Effective width is `ef = max(ef or ef_construction // 2, k)`. The CLI
   passes its own `--ef` (64 by default), so the fallback mainly matters for
   library use.
3. Greedy descent from the entry point through every layer above 0, same
   `_greedy` walk as insert.
4. One beam search on layer 0 with width `ef`, then return the first `k`
   results. Fewer than `k` results come back if the index holds fewer
   than `k` vectors.

### Brute force (`brute_force`)

Score every vector, sort by distance, return the top `k`. It exists as the
exact reference for the recall test and as the latency baseline in `bench`.
It shares the index's distance function, so comparisons are apples to
apples.

## The embedder in detail

### Tokenizing

Text is lowercased, then tokens are the maximal runs of `[a-z0-9]`.
Anything else, including punctuation and non-ASCII letters, acts as a
separator or is dropped. Features are all unigrams plus all adjacent
bigrams, with a bigram written as the two words joined by a space.

### Hashing

Each feature string is hashed with MD5, parsed as one large integer `h`.

- Bucket: `h % dim`.
- Sign: bit 32 of `h`, giving `+1` or `-1`.

MD5 is used because it is stable across processes. Python's built-in
`hash()` is salted per process, which would map the same word to different
buckets after a restart and silently corrupt a saved index. MD5 is not
being trusted for security here, only for stability.

The sign is the standard signed-hashing trick: when two features collide in
a bucket, their contributions add with random signs instead of always
adding, so collisions partly cancel instead of systematically inflating one
bucket.

### Fit: IDF weights

`fit` counts, for each bucket, in how many documents that bucket appeared.
Two details follow from the code:

- Counting is per bucket, not per feature. A document contributes 1 to a
  bucket if any of its features landed there, so features that collide are
  counted as one.
- The weight is smoothed: `idf = log((1 + n) / (1 + df)) + 1`, where `n` is
  the number of documents. A bucket present in every document still gets
  weight 1 rather than 0.

### Embed: term weights and normalization

`embed` first accumulates a signed count per bucket: each feature
occurrence adds its sign to its bucket. Then each nonzero bucket becomes

```text
copysign(1 + log(abs(tf)), tf) * idf[bucket]
```

where `tf` is that signed accumulated count. The `1 + log` shape is
sublinear term frequency: repeating a word helps, but with diminishing
returns, so one repeated word cannot dominate the vector. Note that `tf`
here is the signed sum, so two colliding features with opposite signs
partly cancel before the weight is computed.

Finally the vector is divided by its L2 norm. A text with no tokens (or one
whose counts cancel to nothing) produces the all-zero vector, which is
returned as is. Calling `embed` before `fit` raises `RuntimeError`.

### What this embedder can and cannot do

It captures word overlap, weighted toward rare words. It has no notion of
synonyms, word order beyond adjacent bigrams, or meaning. Two texts about
the same thing in different words will look unrelated. That is an accepted
tradeoff: the embedder is a fixed, reproducible baseline so the index can
be studied without a model download in the loop. The cost is retrieval
quality on real language, which the bench numbers on the synthetic corpus
do not predict.

## Storage

An index directory holds three JSON files, all written by `cmd_index` and
read by `_load`:

- `docs.json`: the `DocStore` list, each entry `{"id", "text", "meta"}`.
- `embedder.json`: `{"dim": ..., "idf": [...]}`, one IDF weight per bucket.
- `hnsw.json`: the index dict with `dim`, `M`, `ef_construction`, `data`
  (every vector as a list of floats), `levels`, `links` (one object per
  layer, node ids as string keys because JSON requires it, converted back
  to ints on load), `entry`, and `max_level`.

Everything is loaded fully into memory on every command. There is no
partial loading, no locking, and no incremental update: re-indexing
rewrites the whole directory.

Two things are deliberately not saved:

- The seed and the random generator state. A loaded index is built with
  the default seed and a fresh generator, so adding more vectors to a
  loaded index draws levels from the start of a new sequence. Results stay
  valid, but they are not the levels an uninterrupted run would have
  drawn.
- The distance function. `from_dict` always restores cosine distance, even
  if the index was built with a custom one.

JSON was picked over a binary format because the files stay inspectable:
you can open `hnsw.json` and read the graph. The cost is size and load
time, both of which grow linearly with the corpus and the vector
dimension.

## Correctness: what the tests and bench do and do not establish

### Unit and integration tests

Run with `python3 -m unittest discover tests`. There is no test
dependency; `pyproject.toml` mentions pytest paths, but the suite is
written against `unittest`.

`test_hnsw.py` builds an index over 300 synthetic vectors in 16 dimensions
arranged in 4 Gaussian clusters (M=12, ef_construction=64) and checks:

- Recall against `brute_force` on 40 of the indexed vectors is at least
  0.95 at k=10, ef=64. This is the one place where recall means agreement
  with exact search.
- Query results come back sorted by distance and number exactly k.
- A vector queried against an index containing it returns itself first, at
  distance 0.
- Two indexes built with the same seed over the same insertion order answer
  a query identically.
- A `to_dict` / `from_dict` round trip preserves query results.
- Empty index, single vector, and dimension mismatch on `add` behave as
  specified (empty result, single result, `ValueError`).

`test_embed_cli.py` checks:

- Embedded vectors have length `dim` and unit norm.
- Embedding the same text twice gives the same vector.
- A paraphrase sharing most words is closer than an unrelated text, on one
  hand-picked example.
- `embed` before `fit` raises `RuntimeError`.
- An embedder `to_dict` / `from_dict` round trip reproduces embeddings
  exactly.
- End to end: a 42-document, two-topic corpus is indexed, stated, queried,
  and benched through `cli.main`, asserting only that each command returns
  0.

### Limits of that evidence

- The recall test queries vectors that are themselves in the index, so each
  query has an exact self-match at distance 0 anchoring the results. Recall
  on truly unseen queries is not measured by the suite.
- The test data is small, low-dimensional, and cleanly clustered. Nothing
  in the suite stresses high dimensions, overlapping clusters, or scale.
- The CLI test asserts exit codes, not output content. A query returning
  the wrong documents would still pass, as long as nothing crashed.
- There are no tests for deletion or updates (there is no such API), for
  concurrent use, or for loading a corrupted index file.

### The bench, read carefully

`bench` measures topic recall, as described in the data flow section. Two
properties of the setup push that number up, and a reader should know both:

- Query documents are part of the indexed corpus. `gen_corpus.py` writes
  them into the same file as regular documents, and `index` indexes
  everything in the file. So each bench query is present in the index and
  its nearest hit is itself, on-topic by construction.
- The six topics use disjoint vocabularies in templated sentences, so
  same-topic documents are lexically very close and different topics barely
  overlap. Real corpora are not separated this cleanly.

So a bench recall of 1.000 on the demo corpus means the pipeline is wired
correctly and the graph navigates this corpus well. It is not evidence
about recall on natural text, and it is not the same measurement as the
brute-force recall in `test_hnsw.py`.

## Running it

Requirements: Python 3.9 or newer. Nothing else.

```bash
./demo.sh
```

That is the fastest full tour: corpus generation, indexing with M=12 and
ef_construction=64 (the CLI defaults are M=16 and ef_construction=128),
one sample query, a 60-query bench at k=10, and the test suite.

By hand:

```bash
python3 -m vecsmith index --input demo/corpus.jsonl --index ./my-index
python3 -m vecsmith query --index ./my-index --q "your question" --k 5
python3 -m vecsmith bench --index ./my-index --k 10 --queries 60
python3 -m vecsmith stats --index ./my-index
python3 -m unittest discover tests
```

Settings that matter:

- `--dim` (index only): embedder width and index dimension. More buckets
  mean fewer collisions and larger files. It is fixed once an index is
  built; queries use the saved value.
- `--m`: graph degree cap per layer above 0. Higher M means a denser graph,
  better recall, more memory, slower inserts.
- `--ef-construction`: beam width while building. Higher means better
  chosen neighbors and slower builds.
- `--ef` (query and bench): beam width at search time. This is the knob to
  turn first when trading latency for recall on an existing index, since it
  needs no rebuild.
- `--seed`: level-assignment seed. Change it and you get a different, still
  valid, graph.

## Extending it

### A different embedder

Implement the `Embedder` interface: set `dim`, optionally fit on the corpus
texts, and return a normalized vector from `embed`. Normalization is a real
requirement, not a style point: `cosine_distance` is only cosine distance
for unit vectors.

Then wire it in at two places in `cli.py`: the construction in `cmd_index`
and the reconstruction in `_load`. You will also need a save and load format
for your embedder's fitted state, replacing or extending `embedder.json`.
The index, store, bench, and stats code need no changes.

### A different distance

Pass any callable taking two vectors to `HNSWIndex(dim, distance=...)`.
Search, insert, pruning, and brute force all go through that callable.
Caveat from the storage section: the choice is not persisted, and a loaded
index silently reverts to cosine distance.

### A new corpus format

Add a branch to `read_corpus` in `store.py` that fills a `DocStore` in
reading order. Keep ids as strings and put anything you want `bench` or
future filters to see into `meta` (`topic` and `is_query` are the keys
`bench` reads today).

### A new CLI command

Write a `cmd_*` function taking the parsed args, load state with `_load`
if it needs an existing index, and register a subparser in `main()`
following the existing four.

### What is not there to extend

There is no delete or update path, no metadata filtering at query time, and
no server. Adding any of those is new design work, not configuration:
deletion in particular interacts with the graph links and entry point in
ways this codebase has not had to answer yet.

## Known limitations, plainly

- Pure Python and single-threaded. Latency numbers in the milliseconds on a
  few thousand documents become seconds of build time and slow queries long
  before a corpus reaches millions of documents.
- Append-only. No deletion, no update, no way to fix one bad document
  without rebuilding the index.
- The embedder is lexical. Synonyms do not match, word order barely
  matters, and at the default 384 buckets, unrelated words regularly share
  buckets on a large vocabulary.
- Tokenizing only keeps `[a-z0-9]` runs, so text in scripts outside ASCII
  letters and digits tokenizes to almost nothing.
- Persistence is whole-index JSON: large, slow to load, and missing the
  seed, generator state, and distance choice, as noted above.
- `bench` recall is topic recall on a synthetic, self-indexed query set.
  Read the correctness section before quoting it.
- Distances assume normalized vectors and nothing enforces that outside
  the bundled embedder. Feed `HNSWIndex` raw, unnormalized vectors through
  the library API and the ranking is by `1 - dot product`, not by cosine
  similarity.
- No concurrency story. Two processes writing the same index directory, or
  threads adding while another thread queries, are outside what the code
  attempts.
