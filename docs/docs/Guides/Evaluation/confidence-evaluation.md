---
title: Confidence Evaluation
description: "Check whether your model's confidence scores can be trusted."
---

# Confidence Evaluation Guide

How to evaluate whether your model's confidence scores are trustworthy, using Stickler's pluggable confidence metrics.

## Rich Value Pattern

Predictions carry confidence via the Rich Value Pattern. Any JSON dict with a `"_value"` key is a rich value. Confidence is optional metadata:

```json
{
  "invoice_id": {"_value": "INV-001", "_confidence": 0.97},
  "vendor": {"_value": "Acme Corp"},
  "total": 1247.50
}
```

Build predictions with `Model.from_json(data)` so Stickler unwraps rich values and records `_confidence`. Passing a rich-value dict directly to `Model(**data)` raises `ValidationError`, and constructing `Model(**data)` with plain values gives AUROC `None` and coverage `0.0`. Fields without `_confidence` are skipped by the confidence module but still compared normally.

## Quick Start

```python
from stickler import ComparableField, ExactComparator, LevenshteinComparator, StructuredModel
from stickler import BulkStructuredModelEvaluator
from stickler.structured_object_evaluator.models.confidence import (
    AUROCMetric, BrierScoreMetric, ErrorCaptureAtBudgetMetric,
)


class Invoice(StructuredModel):
    invoice_id: str = ComparableField(comparator=ExactComparator(), threshold=1.0)
    vendor: str = ComparableField(comparator=LevenshteinComparator(), threshold=0.8)


dataset = [
    (
        Invoice(invoice_id="INV-001", vendor="Acme Corp"),
        Invoice.from_json({
            "invoice_id": {"_value": "INV-001", "_confidence": 0.97},
            "vendor": {"_value": "Acme Corp", "_confidence": 0.92},
        }),
    ),
    (
        Invoice(invoice_id="INV-002", vendor="Globex Inc"),
        Invoice.from_json({
            "invoice_id": {"_value": "INV-999", "_confidence": 0.35},
            "vendor": {"_value": "Globex", "_confidence": 0.45},
        }),
    ),
]

evaluator = BulkStructuredModelEvaluator(
    target_schema=Invoice,
    confidence_metrics=[
        AUROCMetric(),
        BrierScoreMetric(),
        ErrorCaptureAtBudgetMetric(budgets=[0.10, 0.30, 0.50]),
    ],
)

for gt, pred in dataset:
    evaluator.update(gt, pred)

results = evaluator.compute()

# Statistical: is confidence useful?
print(results.confidence_metrics["overall"]["auroc"]["value"])

# Practical: how useful?
ecab = results.confidence_metrics["overall"]["error_capture_at_budget"]
for budget, data in ecab["budgets"].items():
    print(f"Review {float(budget):.0%} of data: catch {data['pct_errors_caught']:.0%} of errors "
          f"({data['gain']:.1f}x vs random)")

# How much data has confidence?
print(results.confidence_metrics["coverage"])
```

For one document, `compare_with(add_confidence_metrics=True)` gives the same keys and warns that one document is only a sanity check.

## Available Metrics

| Metric | What it measures | Illustrative key output |
|--------|-----------------|-------------------------|
| `AUROCMetric` | Can confidence separate correct from incorrect? | `{"value": 0.85}` |
| `BrierScoreMetric` | Mean squared error between confidence and outcome | `{"value": 0.12}` |
| `ECEMetric` | Expected calibration error with bin data | `{"value": 0.08, "bins": [...]}` |
| `ErrorCaptureAtBudgetMetric` | Errors caught at X% review effort | `{"value": 3.2, "budgets": {...}}` |

## Error Capture at Review Budget

The business metric. Sort fields by confidence (lowest first), review the bottom X%, and count errors found (illustrative output):

```text
Review 10% of data: catch 55% of errors (5.5x vs random)
Review 30% of data: catch 89% of errors (3.0x vs random)
Review 50% of data: catch 97% of errors (1.9x vs random)
```

A gain of 5.5x at 10% means confidence-guided review finds 5.5 times more errors than random sampling at the same effort level.

## Per-Field Breakdown

All metrics are computed at both overall and per-field levels:

```python
for field, metrics in results.confidence_metrics["fields"].items():
    auroc = metrics["auroc"]["value"]
    print(f"{field}: AUROC={auroc}")
```

This tells you which field types benefit most from confidence-guided review.

## Coverage

Not every field has confidence. Coverage tells you how much of your data is being evaluated:

```python
cov = results.confidence_metrics["coverage"]
# Illustrative: {"fields_with_confidence": 200, "fields_total": 400, "ratio": 0.5}
```

## Adding Custom Metrics

Subclass `ConfidenceMetric` (see [Confidence Metrics (Advanced)](../../Advanced/confidence-metrics.md#adding-custom-metrics) for the full reference):

```python
from typing import Any, Dict

from stickler.structured_object_evaluator.models.confidence import ConfidenceMetric, ConfidencePairs

class MyMetric(ConfidenceMetric):
    @property
    def name(self) -> str:
        return "my_metric"

    def compute(self, pairs: ConfidencePairs) -> Dict[str, Any]:
        # pairs: list of ConfidencePair(is_match, confidence, similarity)
        return {"value": ...}
```

## JSONL Round-Trip (Map/Reduce Pattern)

Confidence metrics work through the JSONL serialization path. When predictions are created via `from_json()` with rich values, the original prediction JSON is automatically included in the `compare_with()` result as `prediction_raw`. This means you can:

1. Compare individual documents and save results to JSONL
2. Later aggregate those results via `update_from_comparison_result()`
3. Get identical confidence metrics as the direct `update()` path

See [Map/Reduce Evaluation](../../Advanced/map-reduce-evaluation.md) for the full pattern.

## Silencing the legacy AUROC deprecation warning

`compare_with(add_confidence_metrics=True)` also writes a legacy `auroc_confidence_metric` key and emits a `DeprecationWarning`, whether or not you read that key. Read `confidence_metrics["overall"]["auroc"]["value"]` instead, and silence the warning by its message:

```python
import warnings

warnings.filterwarnings(
    "ignore",
    message="The 'auroc_confidence_metric' result key is deprecated",
    category=DeprecationWarning,
)
```

Under pytest, a `warnings.filterwarnings(...)` call at module import time is overridden by pytest's per-test filters. Set the filter inside a test or a function-scoped fixture (pytest restores the filters after each test, so a session- or module-scoped fixture covers only the first test in its scope), or use the pytest configuration below (including the separate `UserWarning` filter explained next):

```toml
[tool.pytest.ini_options]
filterwarnings = [
    "ignore:The 'auroc_confidence_metric' result key is deprecated:DeprecationWarning",
    "ignore:Single-document confidence metrics are a quick sanity check:UserWarning",
]
```

The same call also emits a `UserWarning` ("Single-document confidence metrics are a quick sanity check..."). The AUROC Python filter above does not cover it; silence it with its own filter:

```python
warnings.filterwarnings(
    "ignore",
    message="Single-document confidence metrics are a quick sanity check",
    category=UserWarning,
)
```

Filtering by message keeps unrelated `DeprecationWarning`s from other libraries (or other parts of stickler) visible.

## Further Reading

- [Confidence Metrics (Advanced)](../../Advanced/confidence-metrics.md): full technical reference
- [Bulk Evaluation](bulk-evaluation.md): the bulk evaluator that powers dataset-level confidence metrics
- [Evaluating Decision Models](decision-models.md): Choice, Score and Noul answers from System One models such as Strands Decider
