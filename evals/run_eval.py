"""Run the agent over the held-out golden set and report the metrics.

    python -m evals.run_eval --backend replay --embedder hashing
    python -m evals.run_eval --backend claude --embedder fastembed --workers 6
    python -m evals.run_eval --backend replay --gate evals/baseline.json

Three ablations are selectable, because the question a reviewer actually asks
about an agent is "what did the loop buy you over just prompting the model?"
and the only honest answer is a measured one:

``full``          every tool available, up to ``--max-steps`` turns
``no-retrieval``  search and guideline lookup disabled; validate/finalize only
``single-shot``   one turn, must finalize immediately — the prompting baseline
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dsagent.agent import Agent
from dsagent.corpus import (
    build_documents,
    load_examples,
    load_guidelines,
    split_examples,
)
from dsagent.embeddings import get_embedder
from dsagent.model import ClaudeCLIClient, ReplayClient
from dsagent.retrieval import Retriever
from dsagent.store import get_store
from dsagent.tools import ToolBox
from dsagent.trace import TraceWriter
from evals.metrics import GATED_METRICS, compare_to_baseline, score_runs
from evals.retrieval_eval import evaluate_retrieval

ABLATIONS = ("full", "no-retrieval", "single-shot")
DISABLED_BY_ABLATION = {
    "full": set(),
    "no-retrieval": {"search_examples", "lookup_guideline"},
    "single-shot": {"search_examples", "lookup_guideline", "validate_record"},
}

#: Appended to the system prompt per arm.
#:
#: The arms are meant to differ in capability, so the prompt is otherwise
#: identical across them — except that an arm with one turn has to be told it
#: has one turn. Without this the single-shot arm spends its only turn on a
#: tool that is no longer there and finalizes nothing, which measures the
#: harness rather than the baseline it is supposed to represent.
INSTRUCTIONS_BY_ABLATION = {
    "full": "",
    "no-retrieval": (
        "Retrieval is unavailable in this configuration. Work from the input "
        "text and the field definitions above."
    ),
    "single-shot": (
        "You have exactly ONE turn and no retrieval. Call finalize now, with "
        "your best record, judged from the input text and the field "
        "definitions above. There will be no second turn."
    ),
}


class AblatedToolBox(ToolBox):
    """A ToolBox with some tools switched off, for the ablation arms.

    A disabled tool returns an error rather than vanishing from the prompt, so
    the arms differ only in capability and not in how the task is described —
    otherwise a prompt-wording difference would be scored as a capability one.
    """

    def __init__(
        self,
        retriever: Retriever,
        disabled: set[str],
        exclude_ids: frozenset[str] = frozenset(),
    ) -> None:
        super().__init__(retriever, exclude_ids=exclude_ids)
        self.disabled = disabled

    def call(self, name: str, arguments: Any) -> dict[str, Any]:
        if name in self.disabled:
            self.call_counts[name] = self.call_counts.get(name, 0) + 1
            return {
                "error": f"{name} is not available in this configuration",
                "hint": "answer from the input text",
            }
        return super().call(name, arguments)


def build_retriever(embedder_kind: str, store_kind: str, qdrant_url: str) -> Retriever:
    embedder = get_embedder(embedder_kind)
    if store_kind == "qdrant":
        store = get_store("qdrant", url=qdrant_url, dim=embedder.dim)
    else:
        store = get_store("memory")
    return Retriever(embedder, store)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("claude", "replay"), default="replay")
    parser.add_argument("--model", default="sonnet")
    parser.add_argument(
        "--replay-trace",
        default="evals/recorded_trace.jsonl",
        help="trace to replay when --backend replay",
    )
    parser.add_argument("--embedder", choices=("hashing", "fastembed"), default="hashing")
    parser.add_argument("--store", choices=("memory", "qdrant"), default="memory")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--ablation", choices=ABLATIONS, default="full")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="score only the first N")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--split",
        choices=("holdout", "loo"),
        default="holdout",
        help=(
            "holdout: score a stratified held-out set against a disjoint "
            "retrieval pool. loo: score every example, hiding only that "
            "example from its own retrieval — 101 items instead of 39, which "
            "is the difference between a result and a hint."
        ),
    )
    parser.add_argument("--holdout-fraction", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--trace", default="", help="write a JSONL trace here")
    parser.add_argument("--out", default="", help="write metrics JSON here")
    parser.add_argument("--gate", default="", help="fail if worse than this baseline")
    parser.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args(argv)

    if args.ablation == "single-shot":
        args.max_steps = 1

    examples = load_examples()
    if args.split == "loo":
        pool, golden = examples, examples
    else:
        pool, golden = split_examples(
            examples, holdout_fraction=args.holdout_fraction, seed=args.seed
        )

    retriever = build_retriever(args.embedder, args.store, args.qdrant_url)
    indexed = retriever.index(
        build_documents(pool, load_guidelines()),
        # Under leave-one-out every example is indexed on purpose; the
        # exclusion happens per query instead, in the ToolBox below.
        holdout=None if args.split == "loo" else golden,
    )

    if args.backend == "claude":
        model: Any = ClaudeCLIClient(model=args.model)
    else:
        model = ReplayClient(args.replay_trace)
        recorded = set(model.example_ids)
        golden = [e for e in golden if e.example_id in recorded]
        if not golden:
            print(
                f"error: no golden examples appear in {args.replay_trace}",
                file=sys.stderr,
            )
            return 2
        # A replay is inherently serial per example and the steps are already
        # decided, so there is nothing to parallelise and a shared cursor
        # across threads would be a race.
        args.workers = 1

    if args.limit:
        golden = golden[: args.limit]

    tracer = TraceWriter(args.trace or None)
    disabled = DISABLED_BY_ABLATION[args.ablation]

    print(
        f"backend={model.name} embedder={args.embedder} store={args.store} "
        f"ablation={args.ablation} split={args.split} indexed={indexed} "
        f"golden={len(golden)}",
        file=sys.stderr,
    )

    def run_one(example: Any) -> dict[str, Any]:
        exclude = frozenset({example.example_id}) if args.split == "loo" else frozenset()
        toolbox = AblatedToolBox(retriever, disabled, exclude_ids=exclude)
        if args.backend == "replay":
            model.bind(example.example_id)
        agent = Agent(
            model,
            toolbox,
            max_steps=args.max_steps,
            tracer=tracer,
            extra_instructions=INSTRUCTIONS_BY_ABLATION[args.ablation],
        )
        result = agent.run(example.text, example_id=example.example_id)
        return {
            "example_id": example.example_id,
            "text": example.text,
            "category": example.category,
            "gold": example.label,
            "record": result.record,
            "status": result.status,
            "steps": result.steps,
            "tool_calls": result.tool_calls,
            "valid": result.valid,
            "recovered_from_error": result.recovered_from_error,
            "saw_tool_error": any(
                tool in disabled or tool not in toolbox.handlers()
                for tool in result.tool_calls
            ),
            "rejected_finalizes": result.rejected_finalizes,
            "elapsed_s": round(result.elapsed_s, 3),
            "error": result.error,
        }

    started = time.monotonic()
    if args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            runs = list(executor.map(run_one, golden))
    else:
        runs = [run_one(example) for example in golden]
    wall_s = time.monotonic() - started

    metrics = score_runs(runs)
    # Model-free, deterministic, and gated: see GATED_METRICS for why.
    metrics.update(evaluate_retrieval(retriever, golden))
    report = {
        "config": {
            "backend": model.name,
            "embedder": args.embedder,
            "store": args.store,
            "ablation": args.ablation,
            "split": args.split,
            "extra_instructions": INSTRUCTIONS_BY_ABLATION[args.ablation],
            "max_steps": args.max_steps,
            "holdout_fraction": args.holdout_fraction,
            "seed": args.seed,
            "indexed_documents": indexed,
        },
        "metrics": metrics,
        "wall_s": round(wall_s, 2),
        "cost_usd": round(getattr(model, "total_cost_usd", 0.0), 4),
        "model_calls": getattr(model, "total_calls", 0),
        "runs": runs,
    }

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(format_report(report))

    if args.gate:
        baseline = json.loads(Path(args.gate).read_text(encoding="utf-8"))
        passed, failures = compare_to_baseline(
            metrics, baseline.get("metrics", baseline), tolerance=args.tolerance
        )
        if not passed:
            print("\nREGRESSION GATE FAILED")
            for failure in failures:
                print(f"  {failure}")
            return 1
        print(f"\nregression gate passed ({len(GATED_METRICS)} metrics checked)")
    return 0


def format_report(report: dict[str, Any]) -> str:
    metrics = report["metrics"]
    lines = [
        "",
        f"  n={metrics['n_examples']}  "
        f"wall={report['wall_s']}s  cost=${report['cost_usd']}",
        "",
        "  quality",
        f"    event_type     acc {metrics['event_type_accuracy']:.3f}  "
        f"macro-F1 {metrics['event_type_macro_f1']:.3f}",
        f"    direction      acc {metrics['direction_accuracy']:.3f}  "
        f"macro-F1 {metrics['direction_macro_f1']:.3f}",
        f"    magnitude      acc {metrics['magnitude_accuracy']:.3f}  "
        f"macro-F1 {metrics['magnitude_macro_f1']:.3f}",
        f"    entity         exact {metrics['entity_exact']:.3f}  "
        f"token-F1 {metrics['entity_token_f1']:.3f}",
        f"    evidence       token-F1 {metrics['evidence_token_f1']:.3f}  "
        f"grounded {metrics['evidence_grounded']:.3f}",
        f"    all 3 categorical correct  {metrics['all_categorical_correct']:.3f}",
        "",
        "  behaviour",
        f"    schema valid   {metrics['schema_valid']:.3f}   "
        f"finalized {metrics['finalized']:.3f}",
        f"    mean steps     {metrics['mean_steps']:.2f}   "
        f"mean latency {metrics['mean_latency_s']:.1f}s",
        f"    rejected finalize rate {metrics['rejected_finalize_rate']:.3f}   "
        f"error recovery {metrics['error_recovery_rate']:.3f}",
        f"    tool calls     {metrics['tool_calls']}",
        f"    statuses       {metrics['statuses']}",
        "",
        "  retrieval (model-free)",
        f"    label recall@1 {metrics['label_recall@1']:.3f}   "
        f"@3 {metrics['label_recall@3']:.3f}   @5 {metrics['label_recall@5']:.3f}",
        f"    label MRR      {metrics['label_mrr']:.3f}   "
        f"guideline hit rate {metrics['guideline_hit_rate']:.3f}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
