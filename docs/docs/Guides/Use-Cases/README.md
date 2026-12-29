---
title: Use Cases
description: "How to apply Stickler to different kinds of structured output, with a worked example."
---

# Use Cases

Most uses of Stickler have the same shape: describe the output as a model, give each field a comparator that fits what it holds, and score predictions against ground truth. What changes between use cases is the kinds of field, covered in the [table below](#by-use-case).

## A worked example

An invoice with line items. The prediction shortens the vendor name and returns the items in a different order:

```python
import datetime
from typing import List

import stickler
from pydantic import BaseModel


class LineItem(BaseModel):
    description: str
    quantity: int
    unit_price: float


class Invoice(BaseModel):
    invoice_id: str
    vendor_name: str
    invoice_date: datetime.date
    line_items: List[LineItem]


truth = {
    "invoice_id": "INV-0042",
    "vendor_name": "Acme Corporation",
    "invoice_date": "2024-03-15",
    "line_items": [
        {"description": "Wireless mouse", "quantity": 2, "unit_price": 29.99},
        {"description": "USB-C cable, 1 m", "quantity": 5, "unit_price": 12.99},
    ],
}
prediction = {
    **truth,
    "vendor_name": "Acme Corp",
    "line_items": truth["line_items"][::-1],
}

result = stickler.evaluate(Invoice(**truth), Invoice(**prediction))
print(result.field_scores)
# {'invoice_id': 1.0, 'vendor_name': 0.0, 'invoice_date': 1.0, 'line_items': 1.0}
print(round(result.f1, 3))  # 0.889
```

Stickler inferred every comparator. The reordered items cost nothing, and `vendor_name` missed the 0.85 threshold inferred for a name.

To choose the rules yourself, write the same model as a `StructuredModel`. This one accepts a shortened vendor name and weights the ID highest:

```python
from stickler import (
    ComparableField,
    DateComparator,
    ExactComparator,
    FuzzyComparator,
    LevenshteinComparator,
    NumericComparator,
    StructuredModel,
)


class LineItem(StructuredModel):
    description: str = ComparableField(comparator=FuzzyComparator(), threshold=0.7)
    quantity: int = ComparableField(comparator=NumericComparator())
    unit_price: float = ComparableField(comparator=NumericComparator(absolute_tolerance=0.01))


class Invoice(StructuredModel):
    invoice_id: str = ComparableField(comparator=ExactComparator(), weight=3.0)
    vendor_name: str = ComparableField(comparator=LevenshteinComparator(), threshold=0.5)
    invoice_date: datetime.date = ComparableField(comparator=DateComparator())
    line_items: List[LineItem] = ComparableField(weight=2.0)


result = stickler.evaluate(Invoice(**truth), Invoice(**prediction))
print(result.field_scores)
# {'invoice_id': 1.0, 'vendor_name': 0.5625, 'invoice_date': 1.0, 'line_items': 1.0}
print(result.f1)  # 1.0
```

To score a whole test set, use [`BulkStructuredModelEvaluator`](../Evaluation/bulk-evaluation.md).

## By use case

| Use case | Field kinds | Comparators | Watch out for |
|---|---|---|---|
| Document extraction | IDs, names, dates, amounts, line items | `ExactComparator`, `LevenshteinComparator`, `DateComparator`, `NumericComparator`, `FuzzyComparator` | Weight fields by what an error costs. See [IDP Accelerator](idp-accelerator.md) |
| OCR | Text blocks, page numbers, positions | `LevenshteinComparator`, `NumericComparator` | Set `absolute_tolerance` in the units of the coordinates. For boxes, see [Bounding Box mAP](../../Advanced/bbox-map-metrics.md) |
| Entity extraction | Entity name, entity type | `LevenshteinComparator`, `ExactComparator` | Model confidence is metadata, not a field to compare. See [Confidence Evaluation](../Evaluation/confidence-evaluation.md) |
| ML predictions | Labels, scores, regression values | `ExactComparator`, `NumericComparator` | `NumericComparator` scores 1.0 or 0.0, so the tolerance decides a match, not the threshold |
| Tool calls | Tool name and arguments | `ExactComparator` | Require exact arguments and optionally check order. See [Evaluating tool calls](evaluating-tool-calls.md) |
| Object detection | Class, position or box | `ExactComparator`, `NumericComparator`, `BBoxIoUComparator` | Stop a wrong class from pairing with `required_match=True`. See [Object Detections](object-detection.md) |
| ETL validation | Keys, categories, dates, computed totals | `ExactComparator`, `DateComparator`, `NumericComparator` | Output is deterministic, so keep tolerances tight |
| Data quality monitoring | IDs, names, status, balances | `ExactComparator`, `LevenshteinComparator`, `NumericComparator` | Keep the model fixed between runs, or scores are not comparable over time |
| Agent output | Whatever your agent returns | Inferred, or your own | See [Evaluating a Strands Agent](evaluate-strands-agent.md) |
| Document packet splitting | Page groups and page order | Its own metrics | See [Document Packet Splitting](document-packet-splitting.md) |

See [Comparators](../Comparators/README.md) for each comparator's options and [Best Practices](../Best-Practices/README.md) for thresholds and weights.
