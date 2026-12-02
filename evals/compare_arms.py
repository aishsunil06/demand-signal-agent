"""Paired comparison between two eval arms.

The arms run on the *same* held-out examples, so comparing their headline
averages throws away the pairing and overstates the uncertainty. This does the
paired test instead: for each example, did the arms disagree, and in whose
favour?

McNemar's exact test is the right one for a binary outcome measured twice on
the same items. It looks only at the discordant pairs — the examples one arm
got right and the other got wrong — because the examples both arms agree on
carry no information about which is better.

    python -m evals.compare_arms evals/results/full.json evals/results/no-retrieval.json
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path
from typing import Any

from dsagent.schema import CATEGORICAL_FIELDS

#: Per-example binary outcomes the comparison is run over.
OUTCOMES: dict[str, Any] = {
    "event_type": lambda run: (
        run["record"].get("event_type") == run["gold"].get("event_type")
    ),
    "direction": lambda run: (
        run["record"].get("direction") == run["gold"].get("direction")
    ),
    "magnitude": lambda run: (
        run["record"].get("magnitude") == run["gold"].get("magnitude")
    ),
    "all_categorical": lambda run: all(
        run["record"].get(f) == run["gold"].get(f) for f in CATEGORICAL_FIELDS
    ),
    "entity_exact": lambda run: (
        (run["record"].get("entity") or "").strip().casefold()
        == (run["gold"].get("entity") or "").strip().casefold()
    ),
    "evidence_grounded": lambda run: (
        bool(run["record"].get("evidence_span"))
        and run["record"]["evidence_span"] in run["text"]
    ),
}


def mcnemar_exact(wins_a: int, wins_b: int) -> float:
    """Two-sided exact p-value for ``wins_a`` of ``wins_a + wins_b`` discordants.

    Under the null the two arms are equally likely to win any discordant pair,
    so the count is Binomial(n, 0.5) and the exact test is a sign test. With
    39 examples the normal approximation is not safe, so this is exact.
    """
    n = wins_a + wins_b
    if n == 0:
        return 1.0
    extreme = min(wins_a, wins_b)
    tail = sum(comb(n, k) for k in range(extreme + 1)) / (2**n)
    return min(1.0, 2 * tail)


def load_runs(path: Path) -> tuple[str, dict[str, dict[str, Any]]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    label = report.get("config", {}).get("ablation", path.stem)
    return label, {run["example_id"]: run for run in report["runs"]}


def compare(path_a: Path, path_b: Path) -> dict[str, Any]:
    name_a, runs_a = load_runs(path_a)
    name_b, runs_b = load_runs(path_b)
    shared = sorted(set(runs_a) & set(runs_b))
    if not shared:
        raise ValueError("the two reports share no examples")

    results = []
    for outcome_name, predicate in OUTCOMES.items():
        a_only = b_only = both = neither = 0
        for example_id in shared:
            a_right = bool(predicate(runs_a[example_id]))
            b_right = bool(predicate(runs_b[example_id]))
            if a_right and b_right:
                both += 1
            elif a_right:
                a_only += 1
            elif b_right:
                b_only += 1
            else:
                neither += 1
        results.append(
            {
                "outcome": outcome_name,
                "a_rate": (both + a_only) / len(shared),
                "b_rate": (both + b_only) / len(shared),
                "a_only": a_only,
                "b_only": b_only,
                "discordant": a_only + b_only,
                "p_value": mcnemar_exact(a_only, b_only),
            }
        )
    return {"a": name_a, "b": name_b, "n": len(shared), "outcomes": results}


def format_comparison(comparison: dict[str, Any], alpha: float = 0.05) -> str:
    name_a, name_b = comparison["a"], comparison["b"]
    lines = [
        "",
        f"  paired McNemar, n={comparison['n']}   A={name_a}   B={name_b}",
        "",
        f"  {'outcome':<18}{'A':>7}{'B':>8}{'Δ':>8}{'A>B':>6}{'B>A':>6}{'p':>9}",
    ]
    for row in comparison["outcomes"]:
        delta = row["a_rate"] - row["b_rate"]
        mark = " *" if row["p_value"] < alpha else ""
        lines.append(
            f"  {row['outcome']:<18}{row['a_rate']:>7.3f}{row['b_rate']:>8.3f}"
            f"{delta:>+8.3f}{row['a_only']:>6}{row['b_only']:>6}"
            f"{row['p_value']:>9.3f}{mark}"
        )
    lines += [
        "",
        f"  * p < {alpha}. Columns A>B and B>A are the discordant examples —",
        "  the ones the test is actually computed from.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_a", type=Path)
    parser.add_argument("report_b", type=Path)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    comparison = compare(args.report_a, args.report_b)
    if args.out:
        Path(args.out).write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(format_comparison(comparison))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
