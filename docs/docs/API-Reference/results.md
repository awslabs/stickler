# Result Objects

`stickler.evaluate()` returns an [`EvalResult`](#stickler.auto.facade.EvalResult), a Pydantic model
with the same attributes for every document. This page is the reference for each one. To learn what
the numbers mean, read [Understanding Results](../Guides/Evaluation/understanding-results.md).

```text
EvalResult
├── overall_score, matched, precision, recall, f1, accuracy, field_scores
├── overall, aggregate      Counts
├── fields                  path -> FieldResult   (score, threshold, Counts)
└── field_comparisons       FieldComparison rows  (expected, actual, reason)
    └── failures            only the rows that did not match
```

## Example

```python
from typing import List, Optional

from pydantic import BaseModel

import stickler


class Address(BaseModel):
    street: str
    city: str


class Item(BaseModel):
    description: str
    quantity: int


class Invoice(BaseModel):
    vendor: str
    billing: Optional[Address] = None
    items: List[Item] = []


expected = Invoice(
    vendor="Acme Corporation",
    billing=Address(street="12 Main Street", city="Boston"),
    items=[Item(description="USB cable", quantity=5), Item(description="Desk lamp", quantity=1)],
)
predicted = Invoice(
    vendor="Acme Corporation",
    billing=Address(street="12 Main Street", city="Denver"),
    items=[Item(description="USB cable", quantity=5)],
)

result = stickler.evaluate(expected, predicted, doc_id="inv-001")
print(result)
```

```text
EvalResult inv-001: not matched
  overall_score 0.694 (match_threshold 0.7)
  precision 0.667  recall 0.667  f1 0.667  (tp 2, fd 1, fa 0, fn 1, tn 0)

  failures: 2
    billing.city: below threshold (0.167 < 0.8)
      expected 'Boston'
      got      'Denver'
    items[1]: false negative (unmatched ground truth)
      expected {'description': 'Desk lamp', 'quantity': 1}
      got      None

  field          score     f1   tp  fd  fa  fn  tn
  vendor         1.000  1.000    1   0   0   0   0
  billing        0.583  0.000    0   1   0   0   0
    street       1.000  1.000    1   0   0   0   0
    city         0.000  0.000    0   1   0   0   0
  items          0.500  0.667    1   0   0   1   0
    description      -  1.000    1   0   0   0   0
    quantity         -  1.000    1   0   0   0   0
```

`-` means the field has no score of its own: inside a list, read the counts.

## Recipes

**Look up one field.** A mistyped path raises `KeyError` and suggests the closest one.

```python
result["billing.city"].threshold_applied_score  # 0.0
result["items.description"].f1  # 1.0
result["billing"].aggregate.tp  # 1
```

**List what failed.**

```python
for row in result.failures:
    print(row.expected_key, row.expected_value, row.actual_value, row.reason)
```

**Gate a build.** `matched` is a verdict on the average score, so check the fields that must be right
yourself.

```python
passed = result.matched and result["vendor"].f1 == 1.0
```

**Save and reload.** The [JSON Schema](eval-result.schema.json) describes the saved form.

```python
saved = result.model_dump_json()
loaded = stickler.EvalResult.model_validate_json(saved)
assert loaded.fields == result.fields
```

**Load into pandas.**

```python
import pandas as pd

rows = pd.DataFrame([row.model_dump() for row in result.field_comparisons])
```

## Reference

::: stickler.auto.facade.EvalResult
    options:
      heading_level: 3
      show_source: false

::: stickler.results.FieldResult
    options:
      heading_level: 3
      show_source: false
      inherited_members: [precision, recall, f1, accuracy]

::: stickler.results.FieldComparison
    options:
      heading_level: 3
      show_source: false

::: stickler.results.Counts
    options:
      heading_level: 3
      show_source: false
      inherited_members: [precision, recall, f1, accuracy]
