PY := .venv/bin/python

.PHONY: install test lint eval eval-live arms gate qdrant-up qdrant-down

install:
	python3 -m venv .venv
	$(PY) -m pip install -q --upgrade pip
	$(PY) -m pip install -q -e ".[dev]"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check dsagent evals tests
	$(PY) -m ruff format --check dsagent evals tests

# Offline: replays the recorded trace, re-executing the real tools.
eval:
	$(PY) -m evals.run_eval --backend replay --embedder hashing

gate:
	$(PY) -m evals.run_eval --backend replay --embedder hashing --gate evals/baseline.json

# Live: calls the model. Costs money.
eval-live:
	$(PY) -m evals.run_eval --backend claude --embedder fastembed --workers 8

arms:
	./scripts/run_all_arms.sh

qdrant-up:
	docker compose up -d qdrant

qdrant-down:
	docker compose down -v
