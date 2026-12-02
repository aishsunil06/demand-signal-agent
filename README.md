# Demand-Signal Agent

A tool-using extraction agent with the evaluation harness to say whether the
agent was worth building.

The task: read a short news snippet or product review and emit one structured
**demand signal** — what thing is being discussed, what happened to it, which
way that pushes demand, how strongly, and the exact span of text that justifies
the call.

```
"Stanley tumblers are sold out at every Target within 50 miles,
 employees say restocks sell out within the hour."

 → entity        Stanley tumblers
   event_type    shortage
   direction     increase
   magnitude     high
   evidence_span "sold out at every Target within 50 miles"
```

A single prompt already does this tolerably. The question this repo exists to
answer is whether wrapping a model in retrieval, a validator and a multi-turn
loop measurably beats that prompt, and what the extra latency and cost buy.
**[RESULTS.md](RESULTS.md)** has the numbers, generated from the run reports
rather than typed.

---

## How it works

```
                 ┌──────────── agent loop (≤8 turns) ────────────┐
   input text ──▶│  model picks one tool  ──▶  tool runs  ──▶  …  │──▶ record
                 └───────────────┬───────────────────────────────┘
                                 │
        ┌────────────────────────┼────────────────────────┐
        ▼                        ▼                        ▼
  search_examples         lookup_guideline        validate_record
  k-NN over labeled       k-NN over the           full schema check,
  examples (vector DB)    annotation rules        every problem at once
                                                        │
                                                        ▼
                                                    finalize
                                             validates, and on failure
                                             returns the problems and
                                             lets the run continue
```

The model never sees the corpus up front. It decides, per input, whether it
needs neighbours, a written rule, both or neither — and the eval records which
it chose.

**Retrieval.** `BAAI/bge-small-en-v1.5` through ONNX Runtime (no PyTorch, no
API key, ~130 MB, CPU), over either an in-memory exact-cosine index or
**Qdrant**. Both sit behind one `VectorStore` interface, and
`tests/test_qdrant_parity.py` runs the same assertions against both so
"swappable" is a tested claim rather than a design note.

**Model backend.** Also an interface. `ClaudeCLIClient` drives the local
`claude` CLI with a JSON schema per turn, so every step parses. `ReplayClient`
replays a recorded run. `ScriptedClient` returns hand-written steps for unit
tests.

## The part that took the work: making the eval trustworthy

An agent demo is easy. An agent demo whose numbers mean something is not. Four
things here exist because the obvious version is wrong.

**1 · Retrieval leakage.** The agent retrieves labeled examples; the eval
scores against labeled examples. Same 101 rows. Without a barrier the agent
retrieves the answer to the question it is being asked, scores near-perfectly,
and has measured nothing. Two defences: `split_examples` partitions the data
into a retrieval pool and a disjoint golden set, and `assert_no_leakage` re-checks
at index time — by id *and* by normalised text, because the same sentence under
a new id leaks exactly as well. The leave-one-out mode indexes everything and
hides the query row at search time instead; `test_leave_one_out_never_retrieves_the_query_itself`
fails if recall@1 climbs above 0.95, which is what self-retrieval looks like.

**2 · The split has to be stable across commits.** The regression baseline is
only comparable between two commits if both scored the same examples. So the
split is a hash of `seed + example_id`, not a shuffle: adding a row to the
dataset does not re-partition the rows already there. It is stratified by
`event_type`, because with 7 classes over 101 rows an unstratified draw
routinely leaves a class with no retrievable neighbours and the per-class
numbers then swing on the seed alone.

**3 · Averages hide the pairing.** The arms run on the same examples, so
comparing their headline rates throws information away. `evals/compare_arms.py`
runs **McNemar's exact test** per outcome, over the discordant pairs only — the
examples one arm got right and the other got wrong. Exact, not normal-approximated:
at n=101 the approximation is not safe.

**4 · Accuracy is the wrong headline on skewed labels.** 56 of 101 examples are
`direction=increase`, so a model that always guesses "increase" scores 0.55 and
looks competent. Every categorical field is reported as **macro-F1** alongside
accuracy.

Separately, `evidence_grounded` asks only whether the quoted span is a verbatim
substring of the input — the hallucination check, deliberately kept apart from
whether the span *matches gold*. A span that is wrong but real is a different
failure from one the model invented, and conflating them hides which is
happening.

## CI that can actually fail

Three jobs, none of which calls a model or needs a key:

| job | what it protects |
|---|---|
| `test` | ruff + the unit suite |
| `regression-gate` | replays a recorded trace against the **real** tools and the **real** scorer, then fails if a gated metric drops more than 0.05 |
| `qdrant-parity` | in-memory and Qdrant return the same neighbours, same scores, same order |

The replay deserves a note, because it is the piece that makes a model-dependent
project testable. Only the model's *choices* are frozen. The tools re-execute,
the validator re-runs, the scorer re-scores — so a change that breaks retrieval,
the schema or the loop fails in CI without a single API call.

That freezing has a limit worth stating: a replayed run cannot notice that
retrieval got *worse*, because the recorded steps ask for the same tools and
produce the same record either way. So the gate also covers `label_recall@3`
and `label_mrr` from `evals/retrieval_eval.py`, a model-free benchmark that
scores the retriever directly. It moves the moment chunking, the embedder or the
index changes.

The 0.05 tolerance is deliberate. The backend is sampled, not deterministic, and
a gate that fires on noise is a gate someone switches off within a week.

## Running it

```bash
make install        # venv + deps
make test           # 127 tests, no network, no key
make eval           # replay the recorded trace offline
make gate           # the same, against the committed baseline
```

Live runs call the model and cost money:

```bash
make eval-live                      # full agent, leave-one-out, n=101
./scripts/run_all_arms.sh loo       # all three arms + paired tests
./scripts/run_all_arms.sh holdout   # the stricter, smaller split
.venv/bin/python scripts/render_results.py   # regenerate RESULTS.md
```

Against Qdrant instead of the in-memory index:

```bash
make qdrant-up
.venv/bin/python -m evals.run_eval --backend claude --store qdrant --embedder fastembed
.venv/bin/python -m pytest -m qdrant
```

## Layout

```
dsagent/
  schema.py        the record, its vocabularies, and a validator that
                   reports every problem at once (one per turn is slow)
  corpus.py        loading, the stratified split, the leakage guard
  embeddings.py    Embedder: fastembed (neural) | hashing (offline, CI)
  store.py         VectorStore: in-memory exact cosine | Qdrant
  retrieval.py     index + search, with per-query exclusion for LOO
  tools.py         the four tools; errors are observations, never raises
  model.py         ModelClient: claude CLI | replay | scripted
  agent.py         the loop, the step budget, the fallback draft
  trace.py         JSONL traces, written as the run happens
evals/
  metrics.py       quality, groundedness, behaviour; the gate
  retrieval_eval.py  model-free retrieval benchmark (gated)
  compare_arms.py  paired McNemar between two arms
  run_eval.py      the runner, the ablation arms
tests/             127 tests
```

## What the numbers say

Leave-one-out, n=101, paired McNemar against the full agent:

| | full | single-shot | Δ | p |
|---|---|---|---|---|
| all three categorical fields correct | **0.713** | 0.564 | +0.149 | **0.024** |
| magnitude correct | **0.832** | 0.683 | +0.149 | **0.006** |
| entity exact | 0.762 | 0.693 | +0.069 | 0.065 |
| event_type correct | 0.842 | 0.842 | 0.000 | 1.000 |

It costs 7× the money and 3.5× the latency to get there: $0.033 against
$0.005 per example, 30s against 8.5s.

- **The gain is real but narrow.** The agent wins decisively on `magnitude` —
  the field where the written rule genuinely matters and the model's prior is
  weakest — and not at all on `event_type`, which a single prompt already
  gets right 84% of the time. Buying the loop for `event_type` alone would be
  a waste.
- **Retrieval is the part that pays, not the extra turns.** Dropping retrieval
  while keeping all 8 turns costs more than dropping to a single turn:
  no-retrieval scores 0.515 on all-three-correct against single-shot's 0.564.
  Turns without anything to look up are turns spent reconsidering.
- **A finding from the smaller split did not replicate.** At n=39 retrieval
  appeared to *hurt* `event_type` by 10 points, with a tidy story attached
  about the nearest neighbour's label dragging the model toward it. At n=101
  the gap is zero. The story was good and the effect was noise, which is the
  argument for running the larger split before writing any of this down.
- **The first ablation design was broken and the numbers said so.** The
  single-shot arm originally spent its only turn calling a disabled tool and
  finalized nothing, scoring near zero — it measured the harness, not the
  baseline. An arm that removes the agent's turns has to *tell the model* it
  has one turn. The fix is `INSTRUCTIONS_BY_ABLATION` in `evals/run_eval.py`.

## Data

`data/dataset.jsonl` is 101 hand-labeled examples (66 real, 25 synthetic, 10
adversarial) and `data/labeling_guidelines.md` the annotation rules, both from
the upstream extraction study,
[demand-signal-extraction](https://github.com/aishsunil06/demand-signal-extraction),
which compared rule-based, prompted and fine-tuned DistilBERT methods on the
same schema. This repo reuses the data and the vocabularies, and asks a
different question: not which extractor is most accurate, but whether an agent
architecture earns its cost.

101 examples is small, and it is the binding constraint on every claim here.
It is enough to separate the arms on the fields where the effect is large; it
is not enough to resolve the small ones. RESULTS.md reports the p-values rather
than rounding them away.
