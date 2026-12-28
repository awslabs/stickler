---
title: Choosing a Configuration Path
description: "Choose between a Pydantic model, a StructuredModel and a JSON Schema."
---

# Choosing a Configuration Path

Stickler needs a comparator, a threshold and a weight for each field. There are three ways to supply them.

| You have | Use | Stickler uses |
|---|---|---|
| A Pydantic model | `stickler.evaluate(gt, pred)` | Defaults from each field's type and name. `result.explain()` lists them. |
| Fields you want to set yourself | A `StructuredModel` with `ComparableField(...)` | What you wrote. See [Getting Started](README.md). |
| Configuration outside Python | `StructuredModel.from_json_schema()` or `model_from_json()` | The keys you set, plus defaults on `from_json_schema()` (or opt-in inference on `model_from_json()`, where primitive fields otherwise require `comparator`). See [Dynamic Model Creation](../Advanced/dynamic-models.md). |

Start with `stickler.evaluate`. When `explain()` shows a choice you disagree with, export it and edit it:
`StructuredModel.from_pydantic(MyModel).to_json_schema()`.

The paths pick different defaults for a field you leave unset, so the same data can score differently.
Compare scores only within one path.

## Next

- [Ultra Quick Start](ultra-quick-start.md): the inference path end to end
- [Dynamic Model Creation](../Advanced/dynamic-models.md): schema-path defaults, JSON Schema and Stickler config
- [Model Export](../Advanced/model-export.md): round-tripping models and schemas
- [Thresholds and Metrics](thresholds-and-metrics.md): what a threshold changes once one is chosen
