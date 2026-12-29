---
title: MLflow
description: "Use Stickler as a scorer in MLflow GenAI evaluation."
---

# MLflow

`SticklerScorer` grades structured output inside
[MLflow](https://mlflow.org/) GenAI evaluation, field by field, with
stickler's deterministic comparison instead of an LLM judge. Each field
becomes its own MLflow metric and its own `result_df` column, so you can
see which field broke, not just that a row failed.

```bash
pip install "stickler-eval[mlflow]"
```

```python
import mlflow
from stickler.integrations.mlflow import SticklerScorer

data = [
    {
        "inputs": {"doc": "invoice-1.png"},
        "outputs": {"shipment_id": "SHP-2024-001", "amount": 1247.495, ...},
        "expectations": {"shipment_id": "SHP-2024-001", "amount": 1247.50, ...},
    },
    ...
]

result = mlflow.genai.evaluate(
    data=data,
    scorers=[SticklerScorer(model=Invoice)],
)

result.metrics    # {"stickler/shipment_id/mean": ..., "stickler/amount/mean": ...}
result.result_df  # one column per field, e.g. "stickler/amount/value"
```

`model` is anything `stickler.eval_for()` accepts: a plain pydantic
model (comparators inferred) or a `StructuredModel` subclass (used as
configured, with your comparators and weights). No MLflow source change
is needed for this in-process path.

## What each row returns

One numeric `Feedback` per top-level field (`stickler/<field>`), plus
`stickler/overall`, `stickler/precision`, `stickler/recall` and
`stickler/f1`. The overall feedback carries the confusion-matrix rollup
as JSON in its `confusion_matrix` metadata. The scorer's `name`
prefixes every feedback name, so two scorers in one `evaluate` call
keep separate metrics; the default name keeps the `stickler/...` names
above.

A prediction that fails validation (a missing required field, a wrong
type, or a raw JSON string instead of a dict) scores 0 on every field
and on overall/precision/recall/f1, with the validation error in the
overall feedback's rationale. It does not raise: MLflow averages only
the rows that scored, so raising would drop the broken row from every
mean and inflate the metrics. With a valid prediction, an invalid
ground truth still raises, so dataset errors are not masked as model
failures; when both are invalid the row scores 0 like any other broken
prediction. An omitted `ComparableField` on a `StructuredModel` is not
a validation failure: the fields that are present are scored, as
`EvalSpec.evaluate` scores them.

Field scores are top-level only: a nested `address: Address` field
scores as `stickler/address`, not `stickler/address.city`. Fields
inside a `List[StructuredModel]` get no scores of their own.

There is no pass/fail `matched` feedback: an empty prediction can clear
the match threshold on a sparse schema while recall is 0, so a verdict
would need to require recall as well.

## Expectations from traces

When `expectations` comes from a dataset column, it is the ground-truth
dict itself. When it comes from assessments logged on a trace, MLflow
passes it keyed by expectation name. Name that key:

```python
SticklerScorer(model=Invoice, expectation_key="expected_invoice")
```

MLflow rejects an expectation whose value is `None`, so a ground truth
with absent fields cannot be logged field by field. Nest the whole
ground truth under one key and name it with `expectation_key`, as
above.

## Limits

- **In-process only.** `.register()` (scheduled and online scoring) is
  not reachable without an upstream MLflow change: MLflow only
  deserialises third-party scorers from its own allowlist.
- **Model class only.** Configuration by JSON Schema or dotted path is
  not supported yet; pass the class.
- **`SecretStr` fields are not graded by value.** Both sides compare as
  the masked dump (`**********`), so a wrong secret scores 1.0. Do not
  rely on this scorer for credential fields.
- **Reserved field names.** A top-level field named `overall`,
  `precision`, `recall` or `f1` would collide with the derived metric
  of the same name, so such models are rejected at construction.
  Rename the field; a pydantic alias keeps the JSON name.
- **Extra keys depend on model flavour.** Hallucinated keys in the
  prediction are counted against precision for a `StructuredModel` (or
  `extra="allow"`), but a plain pydantic model with the default
  `extra="ignore"` drops them before comparison, so precision stays
  1.0.
