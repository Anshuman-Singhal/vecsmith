"""Document store: keeps raw docs and metadata next to the vector index."""

import json
import os


class DocStore:
    def __init__(self):
        self.docs = []  # each: {"id": str, "text": str, "meta": dict}

    def __len__(self):
        return len(self.docs)

    def add(self, doc_id, text, meta=None):
        self.docs.append({"id": doc_id, "text": text,
                          "meta": meta or {}})

    def get(self, idx):
        return self.docs[idx]

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.docs, f)

    @classmethod
    def load(cls, path):
        store = cls()
        with open(path, encoding="utf-8") as f:
            store.docs = json.load(f)
        return store


def read_corpus(path):
    """Read docs from a .jsonl file (one {"id","text",...} per line),
    a .json array, or a directory of .txt/.md files."""
    store = DocStore()
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            if name.endswith((".txt", ".md")):
                full = os.path.join(path, name)
                with open(full, encoding="utf-8") as f:
                    store.add(name, f.read())
        return store
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = obj.get("text", "")
                meta = {k: v for k, v in obj.items()
                        if k not in ("id", "text")}
                store.add(str(obj.get("id", i)), text, meta)
        return store
    with open(path, encoding="utf-8") as f:
        for i, obj in enumerate(json.load(f)):
            text = obj.get("text", "")
            meta = {k: v for k, v in obj.items() if k not in ("id", "text")}
            store.add(str(obj.get("id", i)), text, meta)
    return store
