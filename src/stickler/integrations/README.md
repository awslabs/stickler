# stickler.integrations

Adapters between Stickler and other systems' wire formats. Each subpackage is thin: it converts shapes and builds models, and leaves scoring to the core. None adds a runtime dependency on the system it adapts, with one exception: `mlflow/` subclasses MLflow's `Scorer`, so it imports MLflow, gated behind the `[mlflow]` extra and kept out of this package's `__init__` so `import stickler` never loads MLflow.

## systemone

For System One decision models (Strands Decider, OpenJev, Jev).

- `model_from_questions(questions, weights=None)` builds a `StructuredModel` with one `Choice`, `Score` or `Noul` field per question id (see `stickler.decisions`). Every field is `Optional`, so an unasked question is `None`. Questions may be wire dicts or SDK objects; the type is read from `type`, or from the class name.
- `from_systemone(response)` returns `response["answers"]` unchanged, from a dict or an object with `.answers`.

Contract tests: `tests/integrations/test_systemone.py`, pinned to Decider's published answer shapes. Fixture: `examples/notebooks/fixtures/systemone/`.

## mlflow

`SticklerScorer` for `mlflow.genai.evaluate`: grades structured output field by field inside MLflow instead of with an LLM judge.

- `SticklerScorer(model=Invoice)` builds an `EvalSpec` once via `eval_for()`; per row it returns one numeric `Feedback` per top-level field (`stickler/<field>`) plus `stickler/overall`, `/precision`, `/recall`, `/f1`, so each field gets its own MLflow metric and `result_df` column.
- `expectation_key` names the ground-truth key when expectations come from trace assessments; unset means `expectations` is the ground-truth dict itself.
- In-process only: `.register()` needs an upstream MLflow allowlist change. Model class only, no JSON Schema configuration.

Contract tests: `tests/integrations/test_mlflow.py`. Guide: `docs/docs/Guides/Integrations/mlflow.md`.

## promptfoo

`get_assert(output, context)`, a Promptfoo Python assertion configured by JSON Schema. It returns one named score and weight per top-level field, and a pass or fail that also needs the output to fit the schema and recall to reach the threshold. No extra: Promptfoo is a Node tool.

Contract tests: `tests/integrations/test_promptfoo.py`. Guide: `docs/docs/Guides/Integrations/promptfoo.md`.
