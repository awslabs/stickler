---
description: "Reference for evaluate, eval_for and EvalSpec."
---

# Auto (Zero-Config Evaluation)

::: stickler.auto
    options:
      heading_level: 1
      members: false

`evaluate`, `eval_for`, `EvalResult` and `EvalSpec` are re-exported at the top level, so
`stickler.evaluate` and `stickler.auto.evaluate` are the same function. `InferredSpec` and
`infer_field_config` are public but only under `stickler.auto`.

!!! tip "Which path is this?"
    This is the inference path: it takes a live Pydantic **class** and infers a comparator and
    threshold per field from the type *and* the field name. The JSON Schema path takes a schema
    **dict** and reads structure only, never names, with different thresholds. See
    [Choosing a Configuration Path](../Getting-Started/choosing-a-configuration-path.md).

::: stickler.auto.facade
    options:
      heading_level: 2
      members: false

::: stickler.auto.facade.evaluate
    options:
      heading_level: 3

::: stickler.auto.facade.eval_for
    options:
      heading_level: 3

::: stickler.auto.facade.EvalSpec
    options:
      heading_level: 3

`evaluate()` returns an `EvalResult`. See [Result Objects](results.md).

## Auditing the inferred config

`explain()` reports what was chosen and why, so an inferred evaluation is never a black box:

```python
result = stickler.evaluate(gt, pred)
result.explain()["invoice_id"]
```

```python
{'comparator': 'ExactComparator',
 'threshold': 1.0,
 'weight': 1.0,
 'clip_under_threshold': True,
 'required_match': False,
 'source': 'name-token',
 'why': ['type:str -> LevenshteinComparator@0.7',
         'name-token:invoice_id -> ExactComparator@1.0'],
 'score': 0.0,
 'raw_similarity': 0.0}
```

When a field with some similarity still scores `0.0`, the entry also has a `verdict` naming the
threshold that caused it, such as `'raw 0.56 < threshold 0.85 -> clipped to 0.0'`. A list of models
is not clipped at its own `threshold`, so its verdict names what did apply: the items' own field
thresholds, or their `match_threshold` when the list sets `clip_under_threshold`.

`required_match` is `True` only for a `StructuredModel` field that sets it
([Evaluation](../Guides/Evaluation/README.md#how-each-parameter-affects-scoring)). It is never inferred.

`why` is the ordered trail: the type signal fired first, then the name token overrode it. Calling
`explain()` on the `EvalSpec` instead omits `score` and `raw_similarity`, since no pair has been
scored yet. Use it to review the configuration before running a dataset.

## Excluded fields

A plain model's `Field(exclude=True)` is not evaluated, at any depth. It is outside the model's
output, like a reasoning trace or an internal note, so it is not scored, not listed by `explain()`,
and its value does not reach `non_matches` or a report.

- **`exclude_if`** is decided per value. A value it keeps is scored, and a value it omits is absent,
  like `None`.
- **A nested model whose fields are all excluded** is scored only on whether it is present.
- **A `StructuredModel`**, given directly or as a field or list of a plain model, is used as
  configured: its excluded fields are compared, as in `compare_with()`, and a mismatch shows their
  values.
- **`StructuredModel.from_pydantic()`** keeps an excluded field. `model_dump()` omits it, so in rows
  built from dumps it is absent on both sides, which scores 1.0, or raises if it is required.

To score an excluded field, evaluate a `StructuredModel` that declares it.

## Inference

The rules behind every decision above, plus the precedence between the type signal and the
name-token refinement, are documented in
[`src/stickler/auto/README.md`](https://github.com/awslabs/stickler/blob/main/src/stickler/auto/README.md).

::: stickler.auto.inference
    options:
      heading_level: 3
      members: false

::: stickler.auto.inference.infer_field_config
    options:
      heading_level: 3

::: stickler.auto.inference.InferredSpec
    options:
      heading_level: 3
