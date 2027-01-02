# Strands Evals integration contract

strands-agents-evals scores structured output with stickler:
`StructuredOutputSimilarity` and `StructuredOutputReport`, in
`strands_evals/evaluators/deterministic/structured_output.py` (1.6.0). Their
suite pins a released stickler, so only these tests fail on the commit that
breaks the integration (#365).

The evaluator reads `EvalResult.raw` with `.get()` defaults, so a renamed key
makes every case pass instead of raising. Tests assert that keys exist.

| File | Pins | Needs strands |
| --- | --- | --- |
| [`../conftest.py`](../conftest.py) | Stops the run (exit code 4) before any test unless `stickler` is imported from this checkout | no |
| `strands_corpus.py` | Models, cases, and `strands_test_pass`, a verbatim copy of 1.6.0's `_passed` | no |
| `test_strands_evals_contract.py` | Import paths, `eval_for` kwargs, `evaluate`/`explain` shapes, every `EvalResult` attribute, `raw["confusion_matrix"]["overall"]` counts, `matched`, the guard, `aggregate_from_comparisons` | no |
| `test_strands_evals_snapshot.py` + `strands_evals_snapshot.json` | Exact scores, verdicts and aggregate metrics for typical shapes | no |
| `test_strands_evals_e2e.py` | The real evaluator through `Experiment`, `per_case()`, `metrics()`, `explain()`, JSON round trip | yes, skipped otherwise |

## Running

```bash
pytest tests/integrations                   # e2e skips without strands_evals

# e2e: install strands-agents-evals WITHOUT the [stickler] extra, which would
# pull a PyPI stickler-eval over this checkout. The guard stops the run if it did.
# Same command as CI. -c holds every package in uv.lock's default (no-extras)
# export at its locked version; packages locked only under extras (boto3,
# httpx, ...) can move. The cutoff lets the pin through the [tool.uv] cooldown.
# A temp file, not <(...): with <(...) a failed export installs unconstrained.
lock=$(mktemp)
uv export --frozen --no-hashes --no-emit-project -q -o "$lock" &&
  uv pip install --python .venv -c "$lock" \
    --exclude-newer-package "strands-agents-evals=2026-10-15T00:00:00Z" \
    "strands-agents-evals==1.6.0"
rm -f "$lock"
uv run --no-sync pytest tests/integrations
```

CI runs the e2e in the `strands-evals` job of `.github/workflows/run_pytest.yaml`.

## Changing the snapshot

A snapshot change changes what Strands Evals users see. It needs a CHANGELOG
entry and an e2e run against strands-agents-evals before merging. Regenerate,
then review the JSON diff:

```bash
STICKLER_UPDATE_STRANDS_SNAPSHOT=1 pytest tests/integrations/test_strands_evals_snapshot.py
```

Keep shapes an open change is deliberately moving out of the snapshot with
`snapshot=False` in `strands_corpus.py`; they still run through the contract.

## Bumping strands-agents-evals

Re-read `structured_output.py` in the new wheel, update the line references and
`strands_test_pass` if `_passed` changed, then change the `==1.6.0` pin and move
the `--exclude-newer-package` cutoff to just after the new release's upload
time, in both the workflow and the command above. `git grep -n 1.6.0` finds the
remaining references. The cutoff replaces the cooldown for strands-agents-evals,
so a pin newer than the cutoff never resolves. The e2e checks the copied guard
against the real evaluator on every case.

## MLflow contract

| File | Pins | Needs mlflow |
| --- | --- | --- |
| `test_mlflow.py` | One numeric `Feedback` per top-level field plus overall/precision/recall/f1, confusion-matrix rollup as JSON metadata, precision/recall/f1 and argument order, both expectations paths (dataset dict and trace assessments keyed by name), invalid predictions scoring 0 instead of dropping out of the means, custom scorer name prefixing feedback names, and end-to-end `mlflow.genai.evaluate` per-field metrics and `result_df` columns | yes, skipped otherwise |

```bash
pytest tests/integrations/test_mlflow.py   # skips without mlflow installed
```

## Langfuse contract

`test_langfuse.py` runs the real SDK through `run_experiment` and
`run_batched_evaluation` with only the network replaced, and checks the scores
it would send. It also pins score names, invalid predictions scoring 0, and
importing without Langfuse. Skipped without Langfuse installed.

```bash
pytest tests/integrations/test_langfuse.py
```
