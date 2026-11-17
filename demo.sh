#!/usr/bin/env bash
# Full demo: generate corpus, build index, query, benchmark, test.
# No dependencies, no network. Should finish in under two minutes.
set -euo pipefail
cd "$(dirname "$0")"

echo "=== 1. generating corpus ==="
python3 demo/gen_corpus.py --docs 900 --out demo/corpus.jsonl

echo ""
echo "=== 2. building index ==="
rm -rf demo/index
python3 -m vecsmith index --input demo/corpus.jsonl --index demo/index \
  --m 12 --ef-construction 64

echo ""
echo "=== 3. sample query ==="
python3 -m vecsmith query --index demo/index \
  --q "how do distributed databases stay consistent during network partitions" \
  --k 5

echo ""
echo "=== 4. benchmark vs brute force ==="
python3 -m vecsmith bench --index demo/index --k 10 --queries 60

echo ""
echo "=== 5. test suite ==="
python3 -m unittest discover tests 2>&1 | grep -E "^(OK|FAILED|Ran)"

echo ""
echo "demo complete."
