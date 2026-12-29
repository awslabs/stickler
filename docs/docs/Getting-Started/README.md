---
title: Getting Started
---

# Getting Started

This page configures each field by hand with a `StructuredModel`. If you have a Pydantic model and want defaults, start with [Ultra Quick Start](ultra-quick-start.md).

## What is Stickler?

You're building an invoice extraction pipeline. Your AI reads scanned documents and produces structured JSON — invoice IDs, amounts, line items. How accurate is it? Do the errors matter? A wrong total is a billing error. A wrong ID routes a package to the wrong warehouse. A minor typo in a vendor name is cosmetic.

Stickler answers these questions. It compares structured AI output against ground truth using specialized comparators tailored to each data type (exact, numeric, fuzzy, semantic, bounding-box IoU), business-weighted scoring so critical fields count more than cosmetic ones, and Hungarian algorithm matching for lists regardless of order. The result is a single weighted score that reflects real operational impact, not just raw accuracy.

## Your First Evaluation in 30 Seconds

```python
# pip install stickler-eval
from typing import List

import stickler
from stickler import StructuredModel, ComparableField
from stickler import ExactComparator, NumericComparator, LevenshteinComparator

# Define your models
class LineItem(StructuredModel):
    product: str = ComparableField(comparator=LevenshteinComparator(), weight=1.0)
    quantity: int = ComparableField(comparator=NumericComparator(), weight=0.8)
    price: float = ComparableField(comparator=NumericComparator(absolute_tolerance=0.01), weight=1.2)

class Invoice(StructuredModel):
    shipment_id: str = ComparableField(comparator=ExactComparator(), weight=3.0)  # Critical
    amount: float = ComparableField(comparator=NumericComparator(absolute_tolerance=0.01), weight=2.0)
    line_items: List[LineItem] = ComparableField(weight=2.0)  # Hungarian matching!

# JSON from your systems (agent output, ground truth, etc.)
ground_truth_json = {
    "shipment_id": "SHP-2024-001",
    "amount": 1247.50,
    "line_items": [
        {"product": "Wireless Mouse", "quantity": 2, "price": 29.99},
        {"product": "USB Cable", "quantity": 5, "price": 12.99}
    ]
}

prediction_json = {
    "shipment_id": "SHP-2024-001",  # Perfect match
    "amount": 1274.50,  # Wrong: two digits swapped
    "line_items": [
        {"product": "USB Cord", "quantity": 5, "price": 12.99},  # Name variation
        {"product": "Wireless Mouse", "quantity": 2, "price": 29.985}  # Reordered, price within tolerance
    ]
}

# Construct from JSON and compare
ground_truth = Invoice(**ground_truth_json)
prediction = Invoice(**prediction_json)
result = stickler.evaluate(ground_truth, prediction)

print(result)
```

```text
EvalResult: not matched
  overall_score 0.693 (match_threshold 0.7)
  precision 0.750  recall 1.000  f1 0.857  (tp 3, fd 1, fa 0, fn 0, tn 0)

  failures: 1
    amount: below threshold (0.000 < 0.5)
      expected 1247.5
      got      1274.5

  field        score     f1   tp  fd  fa  fn  tn
  shipment_id  1.000  1.000    1   0   0   0   0
  amount       0.000  0.000    0   1   0   0   0
  line_items   0.926  1.000    2   0   0   0   0
    product        -  1.000    2   0   0   0   0
    quantity       -  1.000    2   0   0   0   0
    price          -  1.000    2   0   0   0   0
```

The wrong amount fails the document. The reordered items, the reworded product and the half-cent price difference do not.

`tp` is a correct value and `tn` one rightly left empty. `fd` is a wrong value, `fn` a missing one, and `fa` one that should not be there. An item in a list is counted once for the list and its fields are counted on their own rows.

`evaluate()` uses the comparators, thresholds and weights you configured. Everything it prints is also an attribute:

```python
result.overall_score          # 0.693
result.field_scores           # {'shipment_id': 1.0, 'amount': 0.0, 'line_items': 0.926}
result["line_items.price"].f1 # 1.0, one field across every list item
result.failures               # each wrong value, with the reason: here, amount
```

See [Result Objects](../API-Reference/results.md) for the rest. For the raw dictionary, or an option `evaluate()` does not take, call `ground_truth.compare_with(prediction)`.

## What You Just Did

- **Defined models with `ComparableField`**: Each field declares its own comparator and weight, turning a plain data class into an evaluation-aware structure.
- **Chose specialized comparators**: `ExactComparator` for the shipment ID that must match perfectly, `NumericComparator` for quantities and, with a tolerance, for currency amounts, and `LevenshteinComparator` for product names that may have minor variations.
- **Applied business-weighted scoring**: The shipment ID carries a weight of 3.0 because a wrong ID routes packages to the wrong warehouse. Lower-priority fields have smaller weights. The overall score is a weighted average that reflects operational impact.
- **Used Hungarian matching for lists**: The `line_items` field contains a list of `LineItem` objects. Stickler uses the Hungarian algorithm to find the optimal one-to-one pairing between ground truth and prediction items, regardless of order.
- **Compared and got results**: `stickler.evaluate()` returns a typed result with an `overall_score`, a score for each field, and a list of failures, so you can see exactly where the differences are and how much they matter.

## Evaluate a Test Set

In production, you'll compare many document pairs at once. `BulkStructuredModelEvaluator` handles this with streaming aggregation and progress reporting:

```python
from stickler import BulkStructuredModelEvaluator

evaluator = BulkStructuredModelEvaluator(target_schema=Invoice, verbose=True)

test_set = [(ground_truth_json, prediction_json, "doc-1")]  # your documents

for gt_json, pred_json, doc_id in test_set:
    gt = Invoice(**gt_json)
    pred = Invoice(**pred_json)
    evaluator.update(gt, pred, doc_id)

result = evaluator.compute()
print(f"Weighted Score: {result.metrics['weighted_overall_score']:.3f}")
print(f"F1:             {result.metrics['cm_f1']:.3f}")
```

`weighted_overall_score` respects field weights; `cm_f1` counts every field equally. Report `weighted_overall_score` when weights differ. See [Bulk Evaluation](../Guides/Evaluation/bulk-evaluation.md#weighted-overall-score).

## Learn More

- [Installation](installation.md) — installation options and optional extras
- [Ultra Quick Start](ultra-quick-start.md) — evaluate a Pydantic model with zero configuration
- [Choosing a Configuration Path](choosing-a-configuration-path.md) — inference vs JSON Schema
- [Thresholds and Metrics](thresholds-and-metrics.md) — understand the four thresholds and how to read confusion-matrix metrics

