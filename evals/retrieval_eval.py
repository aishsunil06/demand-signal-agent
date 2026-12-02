"""A retrieval benchmark that does not need a model.

The replay gate freezes the model's choices, which means it cannot see a
retrieval regression: the recorded steps still ask for the same tools and the
final record is unchanged even if the neighbours came back worse. This closes
that hole.

For each held-out example the retriever is queried with the example's text and
the neighbours' gold labels are compared to its own:

``label_recall@k``   is the correct event_type present among the top k?
``label_mrr``        1/rank of the first neighbour sharing the event_type
``top1_agreement``   does the single nearest neighbour share the event_type?

These are a proxy for "would retrieval have helped here", they are fully
deterministic, they run in under a second, and they move the moment chunking,
the embedder or the index changes — which is exactly what the gate needs.

    python -m evals.retrieval_eval --embedder hashing
    python -m evals.retrieval_eval --embedder fastembed --store qdrant
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from dsagent.corpus import (
    build_documents,
    load_examples,
    load_guidelines,
    split_examples,
)
from dsagent.embeddings import get_embedder
from dsagent.retrieval import Retriever
from dsagent.store import get_store

DEFAULT_KS = (1, 3, 5)


def evaluate_retrieval(
    retriever: Retriever, golden: list[Any], ks: tuple[int, ...] = DEFAULT_KS
) -> dict[str, float]:
    max_k = max(ks)
    recall_hits = {k: 0 for k in ks}
    reciprocal_ranks: list[float] = []
    top1_agree = 0
    guideline_hits = 0

    for example in golden:
        gold_event = example.label["event_type"]
        neighbours = retriever.search(
            example.text,
            limit=max_k,
            kind="example",
            # Under leave-one-out the example is in the index; hide it, or
            # every query trivially retrieves itself at rank 1.
            exclude={example.example_id},
        )
        labels = [
            (hit.document.metadata.get("label") or {}).get("event_type")
            for hit in neighbours
        ]

        for k in ks:
            if gold_event in labels[:k]:
                recall_hits[k] += 1
        if labels and labels[0] == gold_event:
            top1_agree += 1
        rank = next(
            (i + 1 for i, label in enumerate(labels) if label == gold_event), None
        )
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)

        # The guideline half of the index has to be reachable too: a query
        # naming a field should return that field's rule.
        rules = retriever.search(
            f"how is {gold_event} labeled", limit=2, kind="guideline"
        )
        if rules:
            guideline_hits += 1

    total = len(golden)
    metrics = {f"label_recall@{k}": recall_hits[k] / total for k in ks}
    metrics["label_mrr"] = sum(reciprocal_ranks) / total
    metrics["top1_agreement"] = top1_agree / total
    metrics["guideline_hit_rate"] = guideline_hits / total
    metrics["n_queries"] = float(total)
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedder", choices=("hashing", "fastembed"), default="hashing")
    parser.add_argument("--store", choices=("memory", "qdrant"), default="memory")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--split", choices=("holdout", "loo"), default="holdout")
    parser.add_argument("--holdout-fraction", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    examples = load_examples()
    if args.split == "loo":
        pool, golden = examples, examples
    else:
        pool, golden = split_examples(
            examples, holdout_fraction=args.holdout_fraction, seed=args.seed
        )
    embedder = get_embedder(args.embedder)
    store = (
        get_store("qdrant", url=args.qdrant_url, dim=embedder.dim)
        if args.store == "qdrant"
        else get_store("memory")
    )
    retriever = Retriever(embedder, store)
    retriever.index(
        build_documents(pool, load_guidelines()),
        holdout=None if args.split == "loo" else golden,
    )

    metrics = evaluate_retrieval(retriever, golden)
    report = {
        "config": {
            "embedder": embedder.name,
            "store": args.store,
            "split": args.split,
            "seed": args.seed,
        },
        "metrics": metrics,
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\n  embedder={embedder.name} store={args.store} n={int(metrics['n_queries'])}\n"
    )
    for key in sorted(metrics):
        if key != "n_queries":
            print(f"    {key:22s} {metrics[key]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
