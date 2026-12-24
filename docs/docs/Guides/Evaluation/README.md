---
title: Customizing Your Evaluation
---

# Customizing Your Evaluation

Stickler gives you fine-grained control over how every field in your structured data is compared. You can tune comparison algorithms, thresholds, and weights at the field level -- whether you define your models in Python or through JSON Schema configuration files.

## Which call do I use?

| You want to | Call | You get |
|---|---|---|
| Score one document | `stickler.evaluate(ground_truth, prediction)` | A typed [`EvalResult`](../../API-Reference/results.md) with the same attributes every time |
| Score a test set | [`BulkStructuredModelEvaluator`](bulk-evaluation.md) | A typed [`ProcessEvaluation`](../../API-Reference/results.md#bulk-results) with totals over every document |
| Get confidence or bounding-box metrics for one document, count false discoveries in recall (`recall_with_fd`), or save raw results for [map/reduce](bulk-evaluation.md#mapreduce-single-doc-compare-bulk-aggregate) | [`ground_truth.compare_with(prediction, ...)`](#the-compare_with-method) | A dict whose keys depend on the arguments |

Start with `evaluate()`. It takes plain Pydantic models and `StructuredModel`s, and scores a `StructuredModel` exactly as you configured it. If you have code that reads the `compare_with()` dict, see [Coming from `compare_with()`](../../API-Reference/results.md#coming-from-compare_with).

How you configure the fields is a separate choice:

| Goal | Path |
|------|------|
| Have a Pydantic model? | `stickler.evaluate(gt, pred)` |
| Need per-field control? | A `StructuredModel` with `ComparableField`, or a JSON Schema |

Inference and JSON Schema infer differently, not as two steps of one workflow — see [Choosing a Configuration Path](../../Getting-Started/choosing-a-configuration-path.md).

!!! tip "Evaluating a test set?"
    If you need to evaluate many document pairs (not just one), use **`BulkStructuredModelEvaluator`** — it handles streaming aggregation, progress reporting, and metrics export. See the [Bulk Evaluation](bulk-evaluation.md) guide.

!!! tip "Evaluating confidence scores?"
    If your model produces confidence scores alongside predictions, see the [Confidence Evaluation](confidence-evaluation.md) guide for AUROC, Brier Score, ECE, and Error Capture at Review Budget metrics.

!!! tip "Evaluating a decision model?"
    If your model answers Choice, Score or Noul questions with probabilities (Strands Decider, OpenJev, Jev), see the [Evaluating Decision Models](decision-models.md) guide.

!!! tip "Evaluating bounding boxes?"
    If your model returns bounding boxes (via the `_bbox` rich-value key), see the [Bounding Box mAP Metrics](../../Advanced/bbox-map-metrics.md) page for COCO-style mean Average Precision over a configurable IoU-threshold range.

---

## How Evaluation Works

Stickler evaluates structured data from the inside out. At the innermost layer, **Comparators** compute a raw similarity score (0.0–1.0) between two primitive values. Each **ComparableField** wraps a comparator with a threshold and weight — scores below the threshold are clipped to zero, and weights control how much the field matters. **StructuredModels** aggregate field scores into a weighted average. For list fields, the **Hungarian algorithm** finds the optimal one-to-one pairing between ground truth and prediction items before scoring.

```mermaid
graph LR
    A["Comparator<br/>(raw score 0.0–1.0)"] --> B["ComparableField<br/>(threshold + clip + weight)"]
    B --> C["List fields<br/>(Hungarian pairing)"]
    C --> D["StructuredModel<br/>(weighted average)"]
    D --> E["overall_score"]
```

---

## ComparableField Parameters

When defining a `StructuredModel` subclass in Python, each field is declared with `ComparableField(...)`. This function accepts comparison parameters that control how that specific field is evaluated.

### Parameter Reference

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `comparator` | `BaseComparator` | `LevenshteinComparator()` | The comparison algorithm to use. See [Comparators](../Comparators/README.md) for the full list. |
| `threshold` | `float` (0.0--1.0) | `0.5` | Minimum similarity score required for a field to be classified as a match. |
| `weight` | `float` (> 0.0) | `1.0` | Relative importance of this field when computing aggregate scores. |
| `clip_under_threshold` | `bool` | `True` (`False` on dict and plain-model fields, lists of them, and `List[StructuredModel]`) | When `True`, scores below `threshold` are zeroed out before contributing to the weighted average. List fields follow the [Score](../../Advanced/classification-logic.md#list-contract) rule of the list contract, which also covers a list of models spelled another way, such as `List[Union[...]]`, `List[Any]` or `Sequence[...]`. |
| `required_match` | `bool` | `False` | When `True`, a score not at or above `threshold` vetoes the object pair when objects are matched inside a list. |

### How Each Parameter Affects Scoring

**`comparator`** -- Determines which algorithm computes the raw similarity score between two field values. Different comparators suit different data types:

- `LevenshteinComparator` for names and addresses (edit-distance based)
- `ExactComparator` for IDs and codes (binary match)
- `NumericComparator` for prices and quantities (tolerance-based)
- `FuzzyComparator` for descriptions (word order matters unless you pass `method="token_sort_ratio"` or `"token_set_ratio"`)

See the [Comparators](../Comparators/README.md) section for the complete list and detailed descriptions.

**`threshold`** -- Acts as a binary classification cutoff. A similarity score at or above the threshold counts as a True Positive; below it counts as a False Discovery. See [Meeting a Threshold](../../Getting-Started/thresholds-and-metrics.md#meeting-a-threshold). Choose stricter thresholds (0.9--1.0) for critical fields and looser thresholds (0.5--0.7) for flexible fields. The field's threshold, set here or adopted from the comparator, must be a number from 0.0 to 1.0; anything else raises `ValueError` when the class is defined. An `Annotated` field that names something defined further down, its type or a value in its `ComparableField(...)`, is not yet checked at class definition when its annotation is a string, as every annotation is under `from __future__ import annotations`. The message reads:

```text
ValueError: Invalid threshold for field 'vendor' of model 'Invoice': ComparableField(threshold=85) is out of range. A threshold is the minimum similarity score for a match, from 0.0 to 1.0. 85 is above 1.0, so even identical values would not match. If 85 is a percentage, write ComparableField(threshold=0.85). (Set at invoice_models.py:5.)
```

See [Valid Threshold Values](../../Getting-Started/thresholds-and-metrics.md#valid-threshold-values).

**`weight`** -- Controls how much a field contributes to the overall score. The overall score is computed as:

```
overall_score = sum(field_score * weight) / sum(weights)
```

Fields with higher weights pull the overall score toward their individual result. At the dataset level, `BulkStructuredModelEvaluator.compute()` exposes this weight-aware aggregate as `weighted_overall_score` -- prefer it over `f1` when weights are non-uniform, since `f1` treats every field-match equally. See [Weighted Overall Score](bulk-evaluation.md#weighted-overall-score) in the bulk-evaluation guide.

**`clip_under_threshold`** -- When enabled (the default, except on dict and plain-model fields), a field that scores below its threshold contributes 0.0 to the weighted average instead of its partial similarity. This prevents low-confidence matches from inflating the overall score. A list field follows the [Score](../../Advanced/classification-logic.md#list-contract) rule of the list contract instead.

**`required_match`** -- Without it, an object with one wrong field still matches when its overall score reaches the element class's `match_threshold`. Use it instead of `weight` when a wrong value must never pair two objects, however well the rest agrees.

```python
class Det(StructuredModel):
    match_threshold = 0.5
    cls: str = ComparableField(threshold=1.0, required_match=True)
    x: float = ComparableField(comparator=NumericComparator(), threshold=0.9)
```

In a `List[Det]`, a `Det` with `cls="tote"` against one with `cls="pallet"` and the same `x` counts as one FN plus one FA, and the list scores `0.0`. Without `required_match` the pair is a TP and the list scores `0.5`.

The veto does not apply to a `Det` held in a `Union` arm, a `Dict` value or a nested list, and applies only sometimes in a list that mixes `Det` with other values. A class with such a field warns when it is defined.

- A required field that is not at or above its resolved threshold (the field's `threshold`, else one named on the comparator, else `0.5`) vetoes the pair before the Hungarian assignment. A threshold of `0.0` never vetoes a pair whose values are both present.
- A veto takes priority over similarity: the assignment keeps as many allowed pairs as it can, even at lower scores. Mark every field that identifies an object as required. A field that is not required can be traded off by the matcher, so similar objects may be paired with each other.
- An object left with no allowed partner counts as a False Negative (ground truth) or a False Alarm (prediction), never as a False Discovery, and adds nothing to the list score. The two objects of a vetoed pair can still pair with others: with `label` required, `[a, b]` against `[b, a]` is 2 TP.
- A value that is null on one side fails; null on both sides passes.
- When the two objects have different classes, a field required by either class can veto the pair, whichever of them is the ground truth. Each required field is scored ground truth first, as the field itself is.
- A required field can be a `str`, `int`, `float`, `bool`, `Enum` or `Literal`, including their `Optional` forms. Required `Enum` and `Literal` labels default to `ExactComparator` at 1.0. An explicit comparator or threshold takes precedence. A class may not hold a nested `StructuredModel` field whose class has required fields. An unsupported type or nesting raises `ValueError` when the class is defined, or, for a nested class defined further down, when the class is rebuilt, at the latest on its first instantiation. Only a direct, `Optional` or `Annotated` nested field is checked; one reached through a `Dict` or a `Union` is not, and its required fields are ignored.
- The veto applies where objects are paired in a `List[StructuredModel]`. A single nested object has no pairing step, so it is not vetoed. Neither are the objects in a `List[List[Det]]`, which compares each inner list as one value. A list that mixes objects with primitives is paired as objects, with the veto, only when the ground truth list's first element that is not `None` is an object.
- In a JSON Schema the key is `x-aws-stickler-required-match`, and in a Stickler config it is `required_match`. Both exports write it and both imports read it, with the same field rules.

### Example Model

```python
from stickler import (
    ComparableField,
    ExactComparator,
    FuzzyComparator,
    LevenshteinComparator,
    NumericComparator,
    StructuredModel,
)


class Invoice(StructuredModel):
    invoice_id: str = ComparableField(
        comparator=ExactComparator(),  # Must match exactly
        threshold=1.0,
        weight=3.0,                    # Highest weight — wrong ID = wrong customer
        clip_under_threshold=True,
    )

    customer_name: str = ComparableField(
        comparator=LevenshteinComparator(),  # Tolerates typos
        threshold=0.8,
        weight=1.5,
    )

    total_amount: float = ComparableField(
        comparator=NumericComparator(absolute_tolerance=0.01),  # Equal within 0.01
        weight=2.5,
    )

    notes: str = ComparableField(
        comparator=FuzzyComparator(),  # Low threshold, minimal weight — cosmetic field
        threshold=0.6,
        weight=0.3,
    )
```

---

## Run the Evaluation

```python
import stickler

ground_truth = Invoice(
    invoice_id="INV-1001",
    customer_name="Acme Corporation",
    total_amount=1250.00,
    notes="Net 30",
)
prediction = Invoice(
    invoice_id="INV-1001",
    customer_name="Acme Corp",
    total_amount=1250.00,
    notes="Net 30 days",
)

result = stickler.evaluate(ground_truth, prediction)

print(result)                           # verdict, what failed and why, every field
print(result.overall_score)             # weighted average of the field scores
print(result["total_amount"].overall)   # counts for one field
for row in result.failures:
    print(row.expected_key, row.expected_value, row.actual_value, row.reason)
```

---

## The `compare_with()` Method

`compare_with()` returns a dictionary and takes options that `evaluate()` does not. See [Which call do I use?](#which-call-do-i-use)

### Basic Usage

```python
result = ground_truth.compare_with(prediction)

print(f"Overall score: {result['overall_score']:.2%}")

for field, score in result['field_scores'].items():
    print(f"  {field}: {score:.3f}")
```

The default output contains two keys:

- **`overall_score`** (float) -- Weighted average of all field scores (0.0 to 1.0).
- **`field_scores`** (dict) -- Maps each field name to its similarity score.

### Key Parameters

| Parameter | Type | Default | What It Enables |
|-----------|------|---------|-----------------|
| `include_confusion_matrix` | `bool` | `False` | Adds a `confusion_matrix` key with TP/FP/TN/FN/FD/FA counts and derived precision, recall, F1, and accuracy metrics at both the overall and field levels. |
| `document_non_matches` | `bool` | `False` | Adds a `non_matches` list with details about every field that failed to match, including the field path, non-match type, both values, and a human-readable reason. |
| `document_field_comparisons` | `bool` | `False` | Adds a `field_comparisons` list documenting every field-level comparison (both matches and non-matches) with expected/actual keys and values, scores, and reasons. |
| `add_confidence_metrics` | `bool` | `False` | Adds a `confidence_metrics` dict with `overall`, `fields`, and `coverage` keys, using the configured metrics (AUROC by default). Auto-enables `document_field_comparisons` so the field-level join data is available. |
| `add_bbox_metrics` | `bool` | `False` | Adds a `bbox_metrics` dict with `mean_ap`, `map_50`, `map_75`, per-field AP, and `coverage`, using bounding boxes from the `_bbox` rich-value key. Auto-enables `document_field_comparisons`. Single-document mAP is a sanity check; emits a warning recommending `BulkStructuredModelEvaluator` with `BBoxMAPAccumulator` for meaningful results. |
| `bbox_iou_thresholds` | `float \| Iterable[float] \| None` | `None` | IoU threshold(s) for mAP. Defaults to the COCO range `(0.50, 0.55, ..., 0.95)`; pass a single float for a single-threshold `mean_ap` (equal to `map_50`). Only used when `add_bbox_metrics=True`. |
| `evaluator_format` | `bool` | `False` | Restructures the output for bulk evaluation integration. See [Evaluator Format](#evaluator-format) below. |

### Example with Detailed Metrics

```python
result = ground_truth.compare_with(
    prediction,
    include_confusion_matrix=True,
    document_non_matches=True,
)

# Overall score
print(f"Score: {result['overall_score']:.3f}")

# Confusion matrix totals
cm = result['confusion_matrix']['aggregate']
print(f"Precision: {cm['derived']['cm_precision']:.3f}")
print(f"Recall:    {cm['derived']['cm_recall']:.3f}")
print(f"F1:        {cm['derived']['cm_f1']:.3f}")

# Inspect non-matches for debugging
for nm in result.get('non_matches', []):
    score = nm.get('similarity_score')  # false discoveries only
    print(f"  {nm['field_path']}: {nm['non_match_type']}"
          + (f" (score={score:.3f})" if score is not None else ""))
```

---

## JSON Schema Extensions

For configuration-driven evaluation -- where you want to define models and comparison logic without writing Python code -- Stickler supports standard JSON Schema (Draft 7+) with custom `x-aws-stickler-*` extensions.

### Extension Reference

Add these extensions to any property in your JSON Schema to control comparison behavior:

| Extension | Type | Default | Purpose |
|-----------|------|---------|---------|
| `x-aws-stickler-comparator` | string | Type-dependent | Comparison algorithm (e.g., `"ExactComparator"`, `"LevenshteinComparator"`). On an object with `properties`, which is scored field by field, it has no effect except for a threshold it names, and warns |
| `x-aws-stickler-threshold` | number (0.0--1.0) | see below | Match classification cutoff. Read on a scalar, an object, and an array of scalars. **Ignored on an array of models** -- an array whose `items` declare `properties` -- where pairing is gated by the element class's `x-aws-stickler-match-threshold`, and a declared value from 0.0 to 1.0 other than 0.5 warns there (in Python, `ComparableField(threshold=...)` on a `List[StructuredModel]` raises `ValueError`); any other value raises, naming `x-aws-stickler-match-threshold`. Read, not ignored, on an array of free-form `{"type": "object"}` items |
| `x-aws-stickler-weight` | number (> 0.0) | 1.0 | Field importance multiplier |
| `x-aws-stickler-clip-under-threshold` | boolean | `true`; `false` on a free-form object, an array of them, or an array of models | Zero out scores below threshold. An inferred property takes it from inference (see below) |
| `x-aws-stickler-required-match` | boolean | `false` | `required_match` for this property, with the same field rules. See [How Each Parameter Affects Scoring](#how-each-parameter-affects-scoring) |
| `x-aws-stickler-model-name` | string | `"DynamicModel"` | Name of the generated Python class (root level) |
| `x-aws-stickler-match-threshold` | number (0.0--1.0) | 0.7 | Model-level matching threshold for Hungarian algorithm (root level) |
| `x-aws-stickler-infer-unspecified` | boolean | `false` | Infer a comparator, threshold, weight and clip setting for any property that names none, using the same rules `stickler.evaluate()` uses (root level) |
| `x-aws-stickler-comparator-config` | object | `{}` | Keyword arguments passed to the named comparator. On an object with `properties` only its `threshold` is read; on an array of models nothing is. Every key not read warns |

An unstated `x-aws-stickler-threshold` does not resolve to one number. It depends
on the position, because different positions fall back to different defaults:

| Position | Default threshold | Where it comes from |
|---|---|---|
| plain scalar (`string`, `number`, ...) | `0.5` | `ComparableField`'s own default |
| object with `properties` (a nested model) | `0.7` | a fixed importer default; the nested class's own `x-aws-stickler-match-threshold` does not change it |
| free-form `{"type": "object"}` (a `Dict`), or an array of them | `1.0` | the mapping default |
| array of plain scalars | `0.5` | `ComparableField`'s own default |
| array of models | `0.5`, and never read from the schema | the element class's `match_threshold` gates instead |
| `enum` or `const` on any type, or a string `format` of `date`/`date-time`/`uri`/`uuid`/`time`, on the property or its array `items` | `1.0` | the type that keyword parses to, even when a comparator is declared |

A scalar is plain when it has none of the keywords in the last row. Any other
`format` (`email`, `hostname`, ...) leaves it plain. Declaring the key explicitly
overrides the default in every position that reads it. Without it, a threshold
named on the comparator, in `x-aws-stickler-comparator-config` or by a custom
comparator's constructor, overrides the default instead, as it does on the
Python path. Whichever the field uses must be a number from 0.0 to 1.0;
any other value raises `ValueError` on import, quoting the key as written:

```text
ValueError: Invalid threshold for field 'total' of model 'Invoice': the field sets no "x-aws-stickler-threshold", so it adopts its comparator's: "x-aws-stickler-comparator-config": {"threshold": 85}. A threshold is the minimum similarity score for a match, from 0.0 to 1.0. 85 is above 1.0, so even identical values would not match. If 85 is a percentage, write "x-aws-stickler-comparator-config": {"threshold": 0.85}, or "x-aws-stickler-threshold": 0.85 on the property, which wins over the comparator's.
```

When `x-aws-stickler-threshold` is set, the comparator's threshold is not read
and not checked. See [Valid Threshold Values](../../Getting-Started/thresholds-and-metrics.md#valid-threshold-values).

`x-aws-stickler-clip-under-threshold` defaults to `true`, except on a free-form
object or an array of them, where it defaults to `false` so a comparator such as
`ANLSStarComparator` keeps its partial credit. The default `ExactComparator`
scores each object `0.0` or `1.0`, so clipping does not change them. On an array
of models it also defaults to `false`, so an item below the element class's
`x-aws-stickler-match-threshold` keeps its partial score; set it to `true` to
score such an item `0.0`.

With `x-aws-stickler-infer-unspecified`, a scalar, a free-form object, or an
array of either that names no comparator takes any threshold or clip setting it
leaves unstated from
[inference](../../Advanced/dynamic-models.md#what-inference-chooses) instead.
Inference turns clip off for a free-form object, a free-text string such as
`notes` or `description`, and an array of either, and leaves it on elsewhere.

### Example Schema

```json
{
  "type": "object",
  "x-aws-stickler-model-name": "Invoice",
  "x-aws-stickler-match-threshold": 0.75,
  "properties": {
    "invoice_id": {
      "type": "string",
      "x-aws-stickler-comparator": "ExactComparator",
      "x-aws-stickler-threshold": 1.0,
      "x-aws-stickler-weight": 3.0,
      "x-aws-stickler-clip-under-threshold": true
    },
    "customer_name": {
      "type": ["string", "null"],
      "x-aws-stickler-comparator": "LevenshteinComparator",
      "x-aws-stickler-threshold": 0.8,
      "x-aws-stickler-weight": 1.5
    },
    "total_amount": {
      "type": ["number", "null"],
      "x-aws-stickler-comparator": "NumericComparator",
      "x-aws-stickler-comparator-config": {"absolute_tolerance": 0.01},
      "x-aws-stickler-weight": 2.5
    }
  },
  "required": ["invoice_id", "customer_name", "total_amount"]
}
```

The two fields that a document may not show are typed `["string", "null"]` and `["number", "null"]`. A field listed in `required` and typed `"string"` alone raises `ValidationError` when the value is genuinely `None`, so a schema that omits `"null"` fails on exactly the documents that test absence handling. `invoice_id` keeps its bare `"string"`: an invoice without an identifier is a broken record, not an absent field.

### Loading a Schema

```python
import json

import stickler
from stickler import StructuredModel

with open("invoice_schema.json") as f:
    schema = json.load(f)

Invoice = StructuredModel.from_json_schema(schema)

ground_truth = Invoice(**{"invoice_id": "INV-001", "customer_name": "Acme Corp", "total_amount": 1250.00})
prediction = Invoice(**{"invoice_id": "INV-001", "customer_name": "ACME Corporation", "total_amount": 1250.00})

print(stickler.evaluate(ground_truth, prediction))
```

??? example "Sample Output"

    ```text
    EvalResult: matched
      overall_score 0.786 (match_threshold 0.75)
      precision 0.667  recall 1.000  f1 0.800  (tp 2, fd 1, fa 0, fn 0, tn 0)

      failures: 1
        customer_name: below threshold (0.562 < 0.8)
          expected 'Acme Corp'
          got      'ACME Corporation'

      field          score     f1   tp  fd  fa  fn  tn
      invoice_id     1.000  1.000    1   0   0   0   0
      customer_name  0.000  0.000    0   1   0   0   0
      total_amount   1.000  1.000    1   0   0   0   0
    ```

    Note that `customer_name` scores 0.0: "Acme Corp" vs "ACME Corporation" produces a Levenshtein similarity below the 0.8 threshold, so `clip_under_threshold` zeros it out.

Per-extension detail, default comparators by type, and a full production example are in [Dynamic Model Creation](../../Advanced/dynamic-models.md#json-schema-extension-reference).

---

## Evaluator Format

When you need output structured for bulk evaluation pipelines, pass `evaluator_format=True`. This restructures the result into a format optimized for aggregation.

```python
result = ground_truth.compare_with(
    prediction, evaluator_format=True, document_non_matches=True
)
```

For the `ground_truth` and `prediction` above, where `customer_name` is a false discovery, the output changes to:

```json
{
  "overall": {
    "precision": 0.667,
    "recall": 1.0,
    "f1": 0.8,
    "accuracy": 0.667,
    "anls_score": 0.786
  },
  "fields": {
    "invoice_id": { "precision": 1.0, "recall": 1.0, "f1": 1.0, "accuracy": 1.0, "anls_score": 1.0 },
    "customer_name": { "precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0, "anls_score": 0.0 },
    "total_amount": { "precision": 1.0, "recall": 1.0, "f1": 1.0, "accuracy": 1.0, "anls_score": 1.0 }
  },
  "confusion_matrix": {},
  "non_matches": [
    {
      "field_path": "customer_name",
      "non_match_type": "false_discovery",
      "ground_truth_value": "Acme Corp",
      "prediction_value": "ACME Corporation",
      "similarity_score": 0.5625,
      "details": { "reason": "below threshold (0.562 < 0.8)" }
    }
  ]
}
```

Key differences from the default output:

- The top-level key is `overall` (a dict of metrics), not `overall_score` (a float).
- `overall` and list-field `overall` take precision, recall, F1, and accuracy from the confusion counts in [Derived Metrics](understanding-results.md#derived-metrics) whenever at least one TP, FP, or FN exists (and `overall` reads `derived` when `include_confusion_matrix=True`). Other fields convert their score: ≥ 0.5 gives precision equal to the score and recall `1.0`; below 0.5 gives `0.0` for both.
- `confusion_matrix` is `{}` unless `include_confusion_matrix=True`.
- `non_matches` is present only with `document_non_matches=True`, as in the default output (`result.get("non_matches")` is `None` when not collected, `[]` when none were found).

This format is what `BulkStructuredModelEvaluator` expects when aggregating results across many documents.

---

## Next Steps

- [Bulk Evaluation](bulk-evaluation.md) -- Evaluate hundreds or thousands of document pairs with memory-efficient streaming.
- [Understanding Results](understanding-results.md) -- Learn how to read confusion matrices, derived metrics, and non-match reports.
