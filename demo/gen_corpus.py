"""Generate a synthetic benchmark corpus: topic-clustered documents plus
held-out query documents. Ground truth for recall: docs sharing a query's
topic count as relevant. Deterministic (fixed seed)."""

import argparse
import json
import random

TOPICS = {
    "databases": {
        "nouns": ["b-tree index", "write-ahead log", "query planner",
                  "buffer pool", "lsm tree", "transaction", "isolation level",
                  "checkpoint", "replication slot", "materialized view"],
        "verbs": ["flushes dirty pages", "reorders joins", "holds row locks",
                  "compacts sstables", "replays the log", "caches hot tuples"],
        "templates": [
            "In this design the {n} {v} before the commit record is durable.",
            "A skewed workload makes the {n} the bottleneck, so the {n2} {v}.",
            "We tuned the {n} after profiling showed the {n2} {v} too often.",
            "Crash recovery replays the {n} while the {n2} {v} in the background.",
            "The {n} {v} to keep read latency flat under concurrent writes.",
        ],
    },
    "distributed-systems": {
        "nouns": ["consensus quorum", "raft leader", "gossip protocol",
                  "vector clock", "shard map", "heartbeat timeout",
                  "membership list", "write quorum", "snapshot boundary",
                  "partition detector"],
        "verbs": ["elects a new coordinator", "disseminates membership",
                  "detects split brain", "rebalances tablet ranges",
                  "persists the ballot", "throttles background repair"],
        "templates": [
            "During a network partition the {n} {v} to preserve linearizability.",
            "The {n} {v} whenever a follower misses two election timeouts.",
            "We added jitter so the {n} {v} without thundering herd retries.",
            "After the failover the {n} {v} before serving fresh reads.",
            "Backpressure from the {n} {v} keeps tail latency bounded.",
        ],
    },
    "machine-learning": {
        "nouns": ["gradient estimate", "attention head", "loss landscape",
                  "mini-batch", "learning rate schedule", "regularizer",
                  "embedding table", "validation split", "mixture of experts",
                  "distillation target"],
        "verbs": ["clips exploding updates", "attends over long contexts",
                  "anneals toward convergence", "prunes dead neurons",
                  "distills the teacher", "reweights rare classes"],
        "templates": [
            "Training diverged until the {n} {v} on every optimization step.",
            "The {n} {v} which cut overfitting on the held-out fold.",
            "We ablated the {n} and found the {n2} {v} instead.",
            "Mixed precision lets the {n} {v} without loss spikes.",
            "Ablations show the {n} {v} more than doubling the {n2} size helps.",
        ],
    },
    "networking": {
        "nouns": ["congestion window", "routing table", "tcp handshake",
                  "packet scheduler", "dns resolver", "tls session",
                  "load balancer", "mtu probe", "flow label", "anycast prefix"],
        "verbs": ["probes available bandwidth", "reroutes around congestion",
                  "retransmits lost segments", "balances across backends",
                  "caches negative responses", "terminates idle flows"],
        "templates": [
            "Under loss the {n} {v} to avoid collapse of goodput.",
            "The {n} {v} after the link failure was detected.",
            "We measured p99 handshake time while the {n} {v}.",
            "ECMP hashing keeps the {n} stable while the {n2} {v}.",
            "The {n} {v} which smoothed bursts from the edge cache.",
        ],
    },
    "security": {
        "nouns": ["threat model", "key rotation", "sandbox boundary",
                  "audit trail", "zero trust policy", "side channel",
                  "certificate chain", "rate limiter", "honeypot",
                  "privilege boundary"],
        "verbs": ["contains the blast radius", "rotates signing keys",
                  "logs every admin action", "enforces least privilege",
                  "detects anomalous logins", "isolates untrusted input"],
        "templates": [
            "The postmortem showed the {n} {v} before exfiltration began.",
            "We hardened the {n} so it {v} even under a compromised agent.",
            "Compliance requires the {n} to {v} on a quarterly cadence.",
            "The {n} {v} which stopped the credential stuffing wave.",
            "Defense in depth means the {n} {v} when the {n2} fails open.",
        ],
    },
    "programming-languages": {
        "nouns": ["type checker", "borrow checker", "garbage collector",
                  "macro expander", "jit compiler", "module system",
                  "pattern match", "effect handler", "repl loop",
                  "package resolver"],
        "verbs": ["rejects unsound programs", "inlines hot call sites",
                  "collects unreachable objects", "expands hygienic macros",
                  "resolves version conflicts", "infers principal types"],
        "templates": [
            "The {n} {v} at compile time with no runtime cost.",
            "We benchmarked while the {n} {v} across a large monorepo.",
            "Error messages improved once the {n} {v} more precisely.",
            "The {n} {v} which removed a whole class of data races.",
            "Incremental builds stay fast because the {n} {v}.",
        ],
    },
}


def make_doc(rng, topic, spec):
    nouns = spec["nouns"]
    n_sent = rng.randint(3, 5)
    sents = []
    for _ in range(n_sent):
        t = rng.choice(spec["templates"])
        n = rng.choice(nouns)
        n2 = rng.choice([x for x in nouns if x != n])
        v = rng.choice(spec["verbs"])
        sents.append(t.format(n=n, n2=n2, v=v))
    return " ".join(sents)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=1500)
    ap.add_argument("--queries-per-topic", type=int, default=10)
    ap.add_argument("--out", default="demo/corpus.jsonl")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    per_topic = args.docs // len(TOPICS)
    with open(args.out, "w", encoding="utf-8") as f:
        doc_id = 0
        for topic, spec in TOPICS.items():
            for _ in range(per_topic):
                text = make_doc(rng, topic, spec)
                f.write(json.dumps({"id": f"doc-{doc_id}", "text": text,
                                    "topic": topic}) + "\n")
                doc_id += 1
            for q in range(args.queries_per_topic):
                text = make_doc(rng, topic, spec)
                f.write(json.dumps({"id": f"query-{topic}-{q}", "text": text,
                                    "topic": topic, "is_query": True}) + "\n")
    total = per_topic * len(TOPICS)
    print(f"wrote {total} docs + {args.queries_per_topic * len(TOPICS)} "
          f"queries to {args.out}")


if __name__ == "__main__":
    main()
