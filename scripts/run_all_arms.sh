#!/usr/bin/env bash
# Runs every ablation arm and saves a report per arm.
#
#   ./scripts/run_all_arms.sh            # leave-one-out, n=101 (the headline)
#   ./scripts/run_all_arms.sh holdout    # held-out split, n=39
set -euo pipefail
cd "$(dirname "$0")/.."
SPLIT="${1:-loo}"
PY=.venv/bin/python
mkdir -p evals/results traces
for arm in full no-retrieval single-shot; do
  echo "=== ${arm} (${SPLIT}) ==="
  $PY -m evals.run_eval \
    --backend claude --embedder fastembed --ablation "$arm" --split "$SPLIT" \
    --workers 8 \
    --trace "traces/${SPLIT}-${arm}.jsonl" \
    --out "evals/results/${SPLIT}-${arm}.json"
done
echo "=== paired comparisons ==="
$PY -m evals.compare_arms "evals/results/${SPLIT}-full.json" "evals/results/${SPLIT}-single-shot.json"
$PY -m evals.compare_arms "evals/results/${SPLIT}-full.json" "evals/results/${SPLIT}-no-retrieval.json"
