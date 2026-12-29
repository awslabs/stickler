---
title: Map/Reduce Evaluation
description: "Compare documents in parallel, save the results, and combine them later."
---

# Map/Reduce Evaluation

In production pipelines, documents are often compared individually in a distributed map step, with results saved to JSONL. A separate reduce step aggregates those results into bulk metrics. This pattern supports all metric types including confidence (AUROC, ECE, etc.) and bounding box mAP.

## How It Works

1. **Map step**: For each document, call `compare_with()` on the ground truth and prediction. Save the result dict to JSONL.
2. **Reduce step**: Read the JSONL file, feed each result through `update_from_comparison_result()`, then call `compute()` for aggregate metrics.

The key mechanism: when predictions are created via `from_json()` with rich values (`_value`, `_confidence`, etc.), the original prediction JSON is automatically included in the comparison result as `prediction_raw`. This enables the reduce step to reconstruct confidence pairs without needing the original model instances.

## Map Step

```python
import json
from stickler import ComparableField, NumericComparator, StructuredModel

class Invoice(StructuredModel):
    invoice_number: str = ComparableField()
    total: float = ComparableField(comparator=NumericComparator())

dataset = [
    ("doc-1", {"invoice_number": "INV-1", "total": 100.0},
     {"invoice_number": {"_value": "INV-1", "_confidence": 0.95},
      "total": {"_value": 100.0, "_confidence": 0.9}}),
]

for doc_id, gt_json, pred_json in dataset:
    gt = Invoice(**gt_json)
    pred = Invoice.from_json(pred_json)  # from_json() preserves rich value metadata

    comparison = gt.compare_with(
        pred,
        include_confusion_matrix=True,
        document_field_comparisons=True,  # required for confidence metrics
    )

    # prediction_raw is included automatically when pred has rich values
    with open("results.jsonl", "a") as f:
        record = {"doc_id": doc_id, "comparison_result": comparison}
        f.write(json.dumps(record, default=str) + "\n")
```

## Reduce Step

```python
import json
from stickler import BulkStructuredModelEvaluator

evaluator = BulkStructuredModelEvaluator(target_schema=Invoice)

with open("results.jsonl") as f:
    for line in f:
        record = json.loads(line)
        evaluator.update_from_comparison_result(
            record["comparison_result"],
            doc_id=record["doc_id"],
        )

result = evaluator.compute()
print(f"F1: {result.f1:.3f}")
print(f"AUROC: {result.confidence_metrics['overall']['auroc']['value']}")
print(f"Coverage: {result.confidence_metrics['coverage']}")
```

## Requirements

For confidence metrics to survive the JSONL round-trip:

1. **Predictions must use `from_json()`** with rich values (`_value`, `_confidence`). Direct construction (`Invoice(invoice_number="INV-1", total=100.0)`) does not store raw JSON.
2. **`compare_with()` must include `document_field_comparisons=True`**. This provides the field-level comparison data needed to reconstruct confidence pairs.
3. **`compare_with()` must include `include_confusion_matrix=True`**. This is required by `update_from_comparison_result()`: passing a dict without a `confusion_matrix` key raises `ValueError` at the call site rather than being silently recorded as a per-doc error.

## Parity Guarantee

Both evaluation paths produce the same results:

| Path | How it works | Confidence support |
|------|-------------|-------------------|
| `update(gt, pred)` | Direct model comparison | Reads confidence from model instance |
| `update_from_comparison_result(result)` | From serialized comparison dict | Reconstructs confidence from `prediction_raw` |

`update()` and `update_from_comparison_result()` give identical metrics when the requirements above are met.

## Alternative: aggregate_from_comparisons()

For simpler cases where comparison results are already in memory:

```python
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
    aggregate_from_comparisons,
)

comparisons = [comparison]  # list of compare_with() outputs
evaluation = aggregate_from_comparisons(comparisons)
```

This also supports confidence metrics when the comparison results contain `prediction_raw`.

## Notebook

See [`Map_Reduce_Evaluation.ipynb`](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Map_Reduce_Evaluation.ipynb) for a runnable end-to-end example that demonstrates the full flow and verifies parity between direct and JSONL-replay paths.

## See Also

- [Rich Value Pattern](rich-value-pattern.md): the `_value`/`_confidence` convention that enables metadata round-tripping
- [Confidence Metrics](confidence-metrics.md): the metrics computed from confidence data
- [Bulk Evaluation Guide](../Guides/Evaluation/bulk-evaluation.md): the bulk evaluator that powers aggregation
