---
title: Getting Started
description: "Describe your data, compare a prediction with the right answer, and read the result."
---

# Getting Started

Say your AI reads invoices and returns JSON. You know the right answers for some of them, and you want to know how well the AI did.

The hard part is deciding what counts as a mistake. A wrong total is a billing error. "USB Cord" where the invoice says "USB Cable" probably doesn't matter. Stickler lets you make that call for each field, then scores the output and shows you what went wrong.

On this page you'll describe an invoice, compare a prediction against the right answer, and read the result.

!!! tip "Already have a Pydantic model?"
    Start with the [Ultra Quick Start](ultra-quick-start.md) instead. Stickler can score your model as it is and choose the settings for you.

## Install

```bash
pip install stickler-eval
```

Some comparators need an extra package. See [Installation](installation.md).

## 1. Describe your data

Write a class for each kind of object, and tell Stickler how to compare each field:

```python
from typing import List

import stickler
from stickler import ComparableField, StructuredModel
from stickler import ExactComparator, LevenshteinComparator, NumericComparator

to_the_cent = NumericComparator(absolute_tolerance=0.01)


class LineItem(StructuredModel):
    product: str = ComparableField(comparator=LevenshteinComparator(), weight=1.0)
    quantity: int = ComparableField(comparator=NumericComparator(), weight=0.8)
    price: float = ComparableField(comparator=to_the_cent, weight=1.2)


class Invoice(StructuredModel):
    shipment_id: str = ComparableField(comparator=ExactComparator(), weight=3.0)
    amount: float = ComparableField(comparator=to_the_cent, weight=2.0)
    line_items: List[LineItem] = ComparableField(weight=2.0)
```

Each field has two settings here:

- The **comparator** decides how similar two values are. A shipment ID has to match exactly. A price can be off by a cent. A product name can have small spelling differences.
- The **weight** says how much the field matters. A wrong shipment ID sends a package to the wrong place, so it counts the most.

There are comparators for dates, phone numbers, free text and more. See [Choose a comparator](../Guides/Comparators/README.md).

## 2. Compare a prediction

Load the right answer and the AI's output, then call `evaluate()`:

```python
expected = Invoice(**{
    "shipment_id": "SHP-2024-001",
    "amount": 1247.50,
    "line_items": [
        {"product": "Wireless Mouse", "quantity": 2, "price": 29.99},
        {"product": "USB Cable", "quantity": 5, "price": 12.99},
    ],
})

predicted = Invoice(**{
    "shipment_id": "SHP-2024-001",
    "amount": 1274.50,  # two digits swapped
    "line_items": [
        {"product": "USB Cord", "quantity": 5, "price": 12.99},
        {"product": "Wireless Mouse", "quantity": 2, "price": 29.985},
    ],
})

result = stickler.evaluate(expected, predicted)
print(result)
```

```text
EvalResult: not matched
  overall_score 0.693 (match_threshold 0.7)
  precision 0.750  recall 1.000  f1 0.857  (tp 3, fd 1, fa 0, fn 0, tn 0)
  every value: precision 0.875  recall 1.000  f1 0.933  (tp 7, fd 1, fa 0, fn 0, tn 0)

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

## 3. Read the result

The invoice scored 0.693, just under the 0.7 it needs to count as a match. The `failures` section shows why: the AI swapped two digits in the total.

The prediction differs from the right answer in three other ways, and Stickler accepted all of them:

- **The line items are in a different order.** Stickler pairs up the most similar items, so order doesn't matter.
- **"USB Cord" should be "USB Cable".** The two names are similar enough to pass. The difference still lowers the `line_items` score a little, to 0.926.
- **The mouse costs $29.985, not $29.99.** That's within the one-cent tolerance you set.

The table counts how each value was judged:

| Count | Meaning |
|---|---|
| `tp` | The value is correct. |
| `fd` | The value is wrong. |
| `fn` | The value is missing. |
| `fa` | The AI filled in a value that should have been empty. |
| `tn` | The value was correctly left empty. |

The `line_items` row counts whole items. The indented rows below it count each field inside those items.

## Use the result in your code

Everything in the printout is also available as an attribute:

```python
result.matched                 # False
result.overall_score           # 0.693
result.field_scores            # {'shipment_id': 1.0, 'amount': 0.0, 'line_items': 0.926}
result["line_items.price"].f1  # 1.0, across every line item

for failure in result.failures:
    print(failure.expected_key, failure.expected_value, failure.actual_value)
```

```text
amount 1247.5 1274.5
```

[Result Objects](../API-Reference/results.md) lists everything else you can read from a result.

## Score a whole test set

One invoice doesn't tell you much. To score many, pass each pair to a `BulkStructuredModelEvaluator` and ask for the totals at the end:

```python
from stickler import BulkStructuredModelEvaluator

test_set = [("invoice-1", expected, predicted)]  # add the rest of your documents

evaluator = BulkStructuredModelEvaluator(target_schema=Invoice)
for doc_id, right_answer, prediction in test_set:
    evaluator.update(right_answer, prediction, doc_id)

run = evaluator.compute()
print(f"weighted score {run.metrics['weighted_overall_score']:.3f}")
print(f"f1 {run.f1:.3f}")
```

```text
weighted score 0.693
f1 0.857
```

The weighted score uses the weights you set, so important fields count for more. F1 treats every field the same. See [Bulk Evaluation](../Guides/Evaluation/bulk-evaluation.md) for large runs and per-field totals.

## Where to go next

- [Thresholds and Metrics](thresholds-and-metrics.md) explains how close is close enough, and how to change it.
- [Choosing a Configuration Path](choosing-a-configuration-path.md) covers keeping your settings in a JSON Schema instead of Python.
- [Best Practices](../Guides/Best-Practices/README.md) helps you pick thresholds and weights for real data.
