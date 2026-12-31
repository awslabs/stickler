---
title: Thresholds and Metrics
description: "The four thresholds in Stickler, which one to set, and how precision, recall and F1 are calculated."
---

# Thresholds and Metrics

Stickler gives every pair of values a similarity score from 0 to 1. A threshold is the lowest score that still counts as correct. This page explains which thresholds you can set, and how Stickler turns the results into precision, recall and F1.

## Which One Do I Set?

- **Is this value correct?** Set `threshold` on its `ComparableField`.
- **Are these two list items the same item?** Set `match_threshold` on the item's class.
- **Does the whole document pass?** Pass `match_threshold` to `evaluate()`.

If you pass a plain Pydantic model to `evaluate()`, Stickler chooses the thresholds, and `result.explain()` shows them. The rest of this page is a reference for a `StructuredModel` you write yourself.

## The Four Thresholds

### 1. Comparator Threshold

You can pass a threshold to a comparator, as in `LevenshteinComparator(threshold=0.8)`. A field that uses this comparator and has no threshold of its own uses this one to decide whether a value is correct (TP) or wrong (FD). `binary_compare()` uses it too.

If the field also has a threshold, the field's threshold wins. If you don't pass one to the comparator, the field ignores the comparator's built-in default. For example, `LevenshteinComparator()` leaves the field at `0.5`, even though its own default is `0.7`.

### 2. Field Threshold

Set it with `ComparableField(threshold=...)`. The default is `0.5`. It decides:

- **TP vs FD classification:** `similarity >= threshold` (see [Meeting a Threshold](#meeting-a-threshold)) is TP; otherwise FD.
- **Score clipping:** when `clip_under_threshold=True` (the default, except on dict, plain-model, and `List[StructuredModel]` fields), scores below the threshold are zeroed in the weighted average.
- **Object pairing:** with `required_match=True`, a null mismatch or below-threshold score vetoes the object pair in `List[StructuredModel]` ([Hungarian Matching](../Advanced/hungarian-matching.md)).

### 3. Model Match Threshold

Set it with a `match_threshold` attribute on a `StructuredModel` class. The default is `0.7`. It decides:

- **Hungarian matching:** in `List[StructuredModel]`, each paired object's overall similarity is compared against `match_threshold` for TP vs FD and to decide whether to recurse into its fields.
- **Bare-annotated fields:** a field without `ComparableField` (`name: str`) takes `match_threshold` as its field threshold, unless it holds a `StructuredModel`.

### 4. Runtime Match Threshold

The `match_threshold` passed to `evaluate()` or `eval_for()` (default: the class `match_threshold` on a `StructuredModel`, else `0.7`).

It decides whether `result.matched` is true, which means `overall_score` is at least this high. On a `StructuredModel`, it changes nothing else. On a plain Pydantic model (zero-config), it also sets TP vs FD for `List[Model]` and `List[dict]` elements and the threshold of nested plain-model and `dict` fields.

## Threshold Precedence

| Situation | Which threshold applies |
|-----------|------------------------|
| **Primitive field** (`str`, `int`, `float`, `date`, `Enum`, ...) | Field threshold, else a threshold named on the comparator |
| **Nested object** | Recurses into fields; each field uses its own threshold |
| **List element pairing** (`List[StructuredModel]`) | The element class's `match_threshold`; a runtime value does not override it |
| **List element pairing** (zero-config `List[BaseModel]`, `List[dict]`) | Runtime `match_threshold` if provided, else `0.7` |
| **List element pairing** (primitive, dict, plain-model lists on `StructuredModel`) | Field threshold, else comparator threshold, else `0.5` with `ComparableField()` or class `match_threshold` without it |
| **Score clipping** | Field threshold (when `clip_under_threshold=True`); lists follow the [list contract](../Advanced/classification-logic.md#list-contract) |
| **Document `matched` verdict** | Runtime `match_threshold` if provided, else class `match_threshold`, else `0.7` |

| Declaration on a `StructuredModel` | Default threshold |
|---|---|
| `name: str = ComparableField()` | `0.5` |
| `name: str` (bare annotation, including `int`, `List[str]`, `dict`, plain `BaseModel`) | class `match_threshold` (`0.7` unless set) |
| `addr: Address` (bare `StructuredModel`) | `0.9` |
| `addrs: List[Address]` (bare list of `StructuredModel`) | none: pairs use `Address.match_threshold` (`0.7` unless set) |

Bare `int` and `float` fields are compared as text by `LevenshteinComparator`; declare `ComparableField(comparator=NumericComparator())` to compare numbers as numbers.

## Valid Threshold Values

A threshold must be a number from `0.0` to `1.0`, inclusive (not a boolean, string, NaN, or infinity). Out-of-range or invalid values raise `ValueError` at class definition or schema load (for `List[StructuredModel]` comparator thresholds, which are unused, Stickler warns instead). A class `match_threshold = None` is not checked at class definition and raises `TypeError` when Stickler compares a score against it. Omit `match_threshold` to use the `0.7` default. The runtime `match_threshold` on `evaluate()` and `eval_for()` is validated for plain Pydantic models (`ValueError` if out of range or non-numeric).

## Meeting a Threshold

A score meets its threshold when it is at or above it, or less than `1e-10` under it. This tolerance absorbs floating-point rounding (for example, `0.7 + 0.1` is `0.7999999999999999`, which meets `0.8`). Wherever these docs write `similarity >= threshold`, they mean this test.

---

## Metrics Glossary

### Base Categories

| Category | Abbr | Definition | Intuition |
|----------|------|------------|-----------|
| **True Positive** | TP | Both GT and Pred are non-null and match at or above threshold | Correct prediction |
| **True Negative** | TN | Both GT and Pred are null | Correctly absent |
| **False Negative** | FN | GT is non-null, Pred is null | Missing prediction |
| **False Alarm** | FA | GT is null, Pred is non-null | Spurious prediction |
| **False Discovery** | FD | Both non-null, similarity < threshold | Wrong prediction |

### The FP Split

Stickler splits False Positives into **FA** (hallucinated a value where none existed) and **FD** (produced a wrong value): `FP = FA + FD`.

### Derived Metrics

With `Total = TP + TN + FA + FD + FN`:

| Metric | Formula | Meaning |
|--------|---------|---------|
| **Precision** | `TP / (TP + FA + FD)` | Of all predictions made, how many were correct? |
| **Recall** | `TP / (TP + FN)` | Of all ground-truth values, how many were found? |
| **Recall (with FD)** | `TP / (TP + FN + FD)` | Recall when wrong values also count as misses |
| **F1 Score** | `2 × P × R / (P + R)` | Harmonic mean of precision and recall |
| **Accuracy** | `(TP + TN) / Total` | Overall correctness rate |

Default recall ignores FD. If you compare recall across threshold changes, set `recall_with_fd=True`: `gt.compare_with(pred, recall_with_fd=True)`. See [Two moves that push recall in opposite directions](../Advanced/hungarian-matching.md#two-moves-that-push-recall-in-opposite-directions).

## The Zero-Threshold Trap

Setting a field `threshold` to `0.0` makes every compared value a TP, because `0.0` is satisfied by every score including `0.0` itself. A `match_threshold` of `0.0` does the same for list pairs and bare-annotated fields, while a `ComparableField()` field keeps its own threshold. Stickler emits a `UserWarning` when it sees `0.0`. Use a small positive value such as `0.01` instead: it still accepts weak matches while classifying `0.0` scores as FD.

---

## Worked Example

```python
from typing import List, Optional
from stickler import StructuredModel, ComparableField, ExactComparator, LevenshteinComparator

class LineItem(StructuredModel):
    match_threshold = 0.7
    sku: str = ComparableField(comparator=ExactComparator(), threshold=1.0, weight=2.0)
    description: str = ComparableField(comparator=LevenshteinComparator(), threshold=0.6)

class Invoice(StructuredModel):
    invoice_id: str = ComparableField(comparator=ExactComparator(), threshold=1.0)
    vendor: str = ComparableField(comparator=LevenshteinComparator(), threshold=0.8)
    notes: Optional[str] = ComparableField(threshold=0.6, default=None)
    line_items: List[LineItem] = ComparableField(weight=2.0)

gt = Invoice(
    invoice_id="INV-001", vendor="Acme Corporation", notes="Net 30",
    line_items=[
        LineItem(sku="SKU-A", description="Widget Alpha"),
        LineItem(sku="SKU-B", description="Widget Beta"),
        LineItem(sku="SKU-C", description="Widget Gamma"),
    ],
)
pred = Invoice(
    invoice_id="INV-001", vendor="Acme Corp", notes=None,
    line_items=[
        LineItem(sku="SKU-A", description="Widget Alpha"),
        LineItem(sku="SKU-B", description="Widget Bet"),
        LineItem(sku="SKU-X", description="New Item"),
    ],
)
```

| Field / Pair | Similarity | Threshold | Classification |
|--------------|------------|-----------|----------------|
| `invoice_id` | 1.0 | 1.0 | **TP** |
| `vendor` ("Acme Corporation" vs "Acme Corp") | 0.5625 | 0.8 | **FD** |
| `notes` ("Net 30" vs null) | none | 0.6 | **FN** |
| `line_items[0]` (SKU-A) | 1.0 | 0.7 | **TP** → recurse (2 field TPs) |
| `line_items[1]` (SKU-B) | ~0.97 | 0.7 | **TP** → recurse (2 field TPs) |
| `line_items[2]` (SKU-C vs SKU-X) | 0.083 | 0.7 | **FD** → fields not compared (2 values wrong) |

In `result.aggregate` (`confusion_matrix["aggregate"]` in the dictionary, single values): `TP=5`, `TN=0`, `FN=1`, `FA=0`, `FD=3`, `Total=9` → `Precision=0.625`, `Recall=0.833`, `F1=0.714`, `Accuracy=0.556`, `Recall (with FD)=0.556`. Both values of the rejected SKU-C pair count as `FD`. `result.f1` and bulk `cm_f1` read `overall` (top-level fields and list pairs: `TP=3`, `FD=2`, `FN=1`, `F1=0.667`). See [`overall` vs `aggregate`](../Guides/Evaluation/understanding-results.md#overall-vs-aggregate).

## See Also

- [Known Issues](known-issues.md): platform-specific installation notes
- [Classification Logic](../Advanced/classification-logic.md): detailed definitions
- [Threshold-Gated Evaluation](../Advanced/threshold-gated-evaluation.md): how below-threshold pairs are classified
- [Hungarian Matching](../Advanced/hungarian-matching.md): list pairing algorithm
