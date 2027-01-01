---
description: "Every attribute on the results that evaluate() and the bulk evaluator return."
---

# Result Objects

`stickler.evaluate()` returns an [`EvalResult`](#stickler.auto.facade.EvalResult), a Pydantic model
with the same attributes for every document. The bulk evaluator returns a
[`ProcessEvaluation`](#bulk-results). This page is the reference for both. To learn what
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
  every value: precision 0.800  recall 0.667  f1 0.727  (tp 4, fd 1, fa 0, fn 2, tn 0)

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

`-` under `score` means the field has no score of its own: inside a list, read the counts. `-` in place
of precision, recall or F1 means there was nothing to measure, as when a field is correctly left empty
(`tn`). The attribute itself is still 0.0.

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
yourself, by counting the errors on each path. Name each list and nested object as well as its
leaves: a missing item counts on the list (`items`), and a missing object counts on its own path
(`billing`).

```python
def gate(document, must_be_right):
    """True when the document matched and no path in must_be_right has an error."""
    return document.matched and not any(
        document[p].overall.fd + document[p].overall.fa + document[p].overall.fn
        for p in must_be_right
    )


must_be_right = ["vendor", "billing", "billing.city", "items", "items.description"]
# With billing right, the only error left is the missing items[1].
document = stickler.evaluate(expected, predicted.model_copy(update={"billing": expected.billing}))
print(document.matched, gate(document, must_be_right))
```

```text
True False
```

An object's own path counts an error only when the object as a whole scores below its threshold, so
`billing` alone passes a document whose only error is `billing.city`. Name the leaves too.

Do not gate on a field's `f1`: a field null on both sides counts as `tn`, so its f1 is 0.0 on a
correct document. To gate a bulk run, see
[Bulk Evaluation](../Guides/Evaluation/bulk-evaluation.md#gate-a-run).

**Save and reload.** The [JSON Schema](eval-result.schema.json) describes the saved form.
A field's rates are saved in its counts: `result["vendor"].f1` is `fields.vendor.overall.f1`.
Loading recomputes them from the counts.

```python
saved = result.model_dump_json()
loaded = stickler.EvalResult.model_validate_json(saved)
assert loaded.fields == result.fields
```

A saved result records the release that scored it in `stickler_version`. Scores can move between
releases, so when two saved results differ, check that their versions match first. On a
`ProcessEvaluation` it is `None` when the documents were not all scored by one known release.

`schema_version` is the version of the saved shape, not of the scoring. It changes only when a field
is removed or changes meaning. Loading a result with a `schema_version` this release does not know
raises `ValidationError`: load it with the release in its `stickler_version`, or score the documents
again.

**Load into pandas.**

```python
import pandas as pd

rows = pd.DataFrame([row.model_dump() for row in result.field_comparisons])
```

## Bulk results

`BulkStructuredModelEvaluator.compute()` returns a `ProcessEvaluation`, which reads the same way:

```text
ProcessEvaluation
├── weighted_overall_score, precision, recall, f1, accuracy, document_count
├── overall                 Counts
├── fields                  path -> FieldMetrics  (Counts, mean_score)
└── documents               DocumentSummary rows, with keep_documents=True
```

`print(result)`, `result["billing.city"]` and `model_dump_json()` work as they do on an `EvalResult`,
and `stickler.ProcessEvaluation.model_validate_json(saved)` loads it back. The saved
rates are in each `overall`: `result.f1` is `overall.f1`, and `result["vendor"].f1` is
`fields.vendor.overall.f1`.
See [Bulk Evaluation](../Guides/Evaluation/bulk-evaluation.md) for examples and
[the reference below](#stickler.utils.process_evaluation.ProcessEvaluation) for every attribute. The
[JSON Schema](process-evaluation.schema.json) describes the saved form.

## Coming from `compare_with()`

`compare_with()` still works and returns the same numbers. With its dict in `raw`:

| `compare_with()` | `evaluate()` |
|---|---|
| `raw["overall_score"]` | `result.overall_score` |
| `raw["field_scores"]["vendor"]` | `result["vendor"].threshold_applied_score` |
| `raw["confusion_matrix"]["overall"]["derived"]["cm_f1"]` | `result.f1` |
| `raw["confusion_matrix"]["aggregate"]["derived"]["cm_f1"]` | `result.aggregate.f1` |
| `raw["confusion_matrix"]["fields"]["items"]["overall"]["fn"]` | `result["items"].overall.fn` |
| `raw["confusion_matrix"]["fields"]["billing"]["fields"]["city"]["overall"]["fd"]` | `result["billing.city"].overall.fd` |
| `raw["field_comparisons"][0]["expected_key"]` | `result.field_comparisons[0].expected_key` |

`failures` takes the place of `non_matches`, with different rows: `expected_key`, `expected_value`
and `actual_value` instead of `field_path`, `ground_truth_value` and `prediction_value`.

`evaluate()` takes none of the `compare_with()` options. [Which call do I use?](../Guides/Evaluation/README.md#which-call-do-i-use)
lists what still needs `compare_with()`.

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

::: stickler.utils.process_evaluation.ProcessEvaluation
    options:
      heading_level: 3
      show_source: false
      inherited_members: [precision, recall, f1, accuracy]

::: stickler.results.FieldMetrics
    options:
      heading_level: 3
      show_source: false
      inherited_members: [precision, recall, f1, accuracy]

::: stickler.results.DocumentSummary
    options:
      heading_level: 3
      show_source: false
      inherited_members: [precision, recall, f1, accuracy]
