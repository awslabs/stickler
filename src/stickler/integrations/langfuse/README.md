# stickler.integrations.langfuse

`stickler_evaluator(model, prefix="stickler")` returns a function for Langfuse's
`evaluators=[...]`, in `run_experiment` and `run_batched_evaluation`.

- `evaluator.py` holds the whole adapter. It builds an `EvalSpec` once, then per
  row returns one `Evaluation` per top-level field plus overall, precision,
  recall and f1.
- `Evaluation` is imported when the evaluator runs, so the module loads without
  Langfuse and there is no extra. Plain dicts would avoid the import, but
  `run_batched_evaluation` reads attributes and fails on them.
- An invalid prediction scores 0 on the same names a valid row reports. Raising
  would make Langfuse drop the row and inflate the averages.
- Supports Langfuse 4 and 5. Langfuse 5 needs Python 3.11, so `uv.lock` holds
  Langfuse 4 for Python 3.10.

Contract tests: `tests/integrations/test_langfuse.py`. Guide:
`docs/docs/Guides/Integrations/langfuse.md`.
