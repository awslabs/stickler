# stickler.integrations.mlflow

`SticklerScorer`, an MLflow GenAI scorer that grades structured output with
stickler's field-by-field comparison instead of an LLM judge.

- `scorer.py` holds the whole adapter: build an `EvalSpec` once in the
  constructor via `stickler.eval_for(model)`, then per row call
  `spec.evaluate(expectations, outputs)` and return one numeric
  `Feedback` per top-level field (`stickler/<field>`) plus
  `stickler/overall`, `/precision`, `/recall`, `/f1`. A single
  dict-valued Feedback would lose every per-field aggregate, because
  MLflow only aggregates numeric values.
- This is the one adapter that imports its external SDK: subclassing
  MLflow's `Scorer` requires it. It stays out of
  `stickler.integrations.__init__` so `import stickler` never loads
  MLflow, and importing it without MLflow raises an `ImportError`
  naming `pip install "stickler-eval[mlflow]"`.
- `expectation_key` names which key of `expectations` holds the ground
  truth when expectations come from trace assessments (keyed by
  expectation name); unset means `expectations` is the ground-truth
  dict itself, as in a dataset column.
- Limits, documented in the guide: in-process `mlflow.genai.evaluate`
  only (`.register()` needs an upstream MLflow allowlist change), model
  class only (no JSON Schema or dotted-path configuration), top-level
  `field_scores` only (#249), no `matched` pass/fail feedback.

Contract tests: `tests/integrations/test_mlflow.py`. Guide:
`docs/docs/Guides/Integrations/mlflow.md`.
