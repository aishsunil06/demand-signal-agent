"""Loading the corpus, and the split that keeps the evaluation honest.

The agent retrieves similar labeled examples to guide its own extraction. The
eval scores it on labeled examples. Those two sets are drawn from the same 101
rows, so if nothing separates them the agent can retrieve the answer to the
question it is being asked and the eval measures nothing.

`split_examples` is that separation: a deterministic, stratified partition into
a retrieval pool and a held-out golden set. `build_documents` will only ever be
handed the retrieval pool, and `assert_no_leakage` re-checks the invariant at
index time rather than trusting callers to have done it right.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dsagent.store import Document

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATASET_PATH = DATA_DIR / "dataset.jsonl"
GUIDELINES_PATH = DATA_DIR / "labeling_guidelines.md"


@dataclass(frozen=True)
class Example:
    example_id: str
    category: str  # real | synthetic | adversarial
    text: str
    label: dict[str, Any]


def load_examples(path: Path | None = None) -> list[Example]:
    rows = []
    with open(path or DATASET_PATH, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            rows.append(
                Example(
                    example_id=raw["id"],
                    category=raw["category"],
                    text=raw["text"],
                    label=raw["label"],
                )
            )
    return rows


def load_guidelines(path: Path | None = None) -> list[Document]:
    """Split the annotation guidelines into one document per section.

    Sections are the natural retrieval unit here: the agent asks "how do I
    label magnitude" and wants that rule, not the whole file and not a
    sentence torn out of it.
    """
    text = (path or GUIDELINES_PATH).read_text(encoding="utf-8")
    documents: list[Document] = []

    for chunk in re.split(r"\n(?=#{1,6}\s)", text):
        section = chunk.strip()
        if not section:
            continue
        heading_match = re.match(r"#{1,6}\s*(.+)", section)
        heading = heading_match.group(1).strip() if heading_match else "section"

        # One section of the upstream guidelines holds the rules for all six
        # fields at once. Retrieving 2.8 kB to answer "how is magnitude
        # labeled" wastes most of the agent's context on five irrelevant
        # rules, so bold field markers become their own documents and the
        # heading is prepended to keep each one self-describing.
        parts = re.split(r"\n(?=\*\*[a-z_]+\*\*)", section)
        for part in parts:
            body = part.strip()
            if not body:
                continue
            # A heading whose body moved into the field documents below it
            # carries no retrievable content of its own.
            if not re.sub(r"^#{1,6}\s*.+", "", body, count=1).strip():
                continue
            field_match = re.match(r"\*\*([a-z_]+)\*\*", body)
            if field_match:
                label = f"{heading}: {field_match.group(1)}"
                body = f"## {label}\n\n{body}"
            else:
                label = heading
            documents.append(
                Document(
                    doc_id=f"guideline_{len(documents):02d}",
                    text=body,
                    kind="guideline",
                    metadata={"heading": label},
                )
            )
    return documents


def _stable_hash(value: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest(), "big"
    )


def split_examples(
    examples: list[Example], holdout_fraction: float = 0.4, seed: int = 20261202
) -> tuple[list[Example], list[Example]]:
    """Partition into ``(retrieval_pool, golden_set)``.

    Stratified by ``event_type`` so every label is represented on both sides —
    with 101 rows across 7 event types, an unstratified random split routinely
    leaves a class with no retrievable neighbours, and the resulting per-class
    scores swing on nothing but the seed.

    The assignment is a hash of ``seed + example_id``, not a shuffle, so adding
    a row to the dataset does not re-partition the rows already there. That
    matters because the regression baseline is only comparable across commits
    if the golden set is stable across them.
    """
    if not 0.0 < holdout_fraction < 1.0:
        raise ValueError("holdout_fraction must be strictly between 0 and 1")

    by_event: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        by_event[example.label["event_type"]].append(example)

    retrieval: list[Example] = []
    golden: list[Example] = []
    for event_type in sorted(by_event):
        group = sorted(by_event[event_type], key=lambda e: e.example_id)
        # Rank within the stratum by hash, then take the lowest-ranked
        # `holdout_fraction` of them. Ranking (rather than thresholding the
        # hash directly) guarantees the per-stratum proportion is exact.
        ranked = sorted(group, key=lambda e: _stable_hash(f"{seed}:{e.example_id}"))
        cut = max(1, round(len(ranked) * holdout_fraction))
        cut = min(cut, len(ranked) - 1)  # never empty either side of a stratum
        golden.extend(ranked[:cut])
        retrieval.extend(ranked[cut:])

    golden.sort(key=lambda e: e.example_id)
    retrieval.sort(key=lambda e: e.example_id)
    return retrieval, golden


def build_documents(
    retrieval_pool: list[Example], guidelines: list[Document] | None = None
) -> list[Document]:
    """Turn the retrieval pool into indexable documents.

    The indexed text is the example's *text only*. The gold label travels in
    the metadata, so an embedding can never be matched on label wording the
    input does not contain — the agent should be finding textually similar
    situations, not label strings.
    """
    documents = [
        Document(
            doc_id=example.example_id,
            text=example.text,
            kind="example",
            metadata={"label": example.label, "category": example.category},
        )
        for example in retrieval_pool
    ]
    if guidelines:
        documents.extend(guidelines)
    return documents


def assert_no_leakage(documents: list[Document], golden: list[Example]) -> None:
    """Raise if any held-out example is about to be indexed.

    Called by the retriever at index time. An eval harness that silently
    reports an inflated number is worse than one that crashes.
    """
    golden_ids = {example.example_id for example in golden}
    golden_texts = {example.text.strip().lower() for example in golden}

    leaked_ids = sorted(doc.doc_id for doc in documents if doc.doc_id in golden_ids)
    if leaked_ids:
        raise ValueError(
            f"{len(leaked_ids)} held-out example(s) present in the retrieval "
            f"index: {', '.join(leaked_ids[:5])}"
        )

    # Near-duplicate texts under different ids would leak just as effectively.
    leaked_texts = sorted(
        doc.doc_id
        for doc in documents
        if doc.kind == "example" and doc.text.strip().lower() in golden_texts
    )
    if leaked_texts:
        raise ValueError(
            f"{len(leaked_texts)} indexed document(s) duplicate held-out text: "
            f"{', '.join(leaked_texts[:5])}"
        )
