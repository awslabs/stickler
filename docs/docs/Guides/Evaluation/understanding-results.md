---
title: Understanding Results
description: "Read a Stickler result: whether the document passed, what went wrong, and what each number means."
---

# Understanding Results

This page explains what each part of a result means, using one invoice as the example. For a list of every attribute, see [Result Objects](../../API-Reference/results.md).

The AI made three mistakes on this invoice. It invented a purchase order number, got one quantity wrong and missed the keyboard:

```python
from typing import List, Optional

import stickler
from pydantic import BaseModel


class LineItem(BaseModel):
    sku: str
    description: str
    quantity: int
    unit_price: float


class Invoice(BaseModel):
    invoice_id: str
    vendor: str
    po_number: Optional[str] = None
    line_items: List[LineItem]


def item(sku, description, quantity, unit_price):
    return LineItem(
        sku=sku, description=description, quantity=quantity, unit_price=unit_price
    )


mouse = item("WM-100", "Mouse", 2, 29.99)
cable = item("UC-050", "Cable", 5, 12.99)
keyboard = item("KB-200", "Keyboard", 1, 49.0)

expected = Invoice(
    invoice_id="INV-001",
    vendor="Acme Corp",
    line_items=[mouse, cable, keyboard],
)
predicted = Invoice(
    invoice_id="INV-001",
    vendor="Acme Corp",
    po_number="PO-77",  # invented
    line_items=[mouse, item("UC-050", "Cable", 6, 12.99)],  # 6, and no keyboard
)

result = stickler.evaluate(expected, predicted)
print(result)
```

```text
EvalResult: not matched
  overall_score 0.646 (match_threshold 0.7)
  precision 0.800  recall 0.800  f1 0.800  (tp 4, fd 0, fa 1, fn 1, tn 0)
  every value: precision 0.818  recall 0.692  f1 0.750  (tp 9, fd 1, fa 1, fn 4, tn 0)

  failures: 3
    po_number: false alarm (unmatched prediction)
      expected None
      got      'PO-77'
    line_items[1].quantity: below threshold (0.000 < 1.0)
      expected 5
      got      6
    line_items[2]: false negative (unmatched ground truth)
      expected {'sku': 'KB-200', 'description': 'Keyboard', 'quantity': ...
      got      None

  field          score     f1   tp  fd  fa  fn  tn
  invoice_id     1.000  1.000    1   0   0   0   0
  vendor         1.000  1.000    1   0   0   0   0
  po_number      0.000  0.000    0   0   1   0   0
  line_items     0.583  0.800    2   0   0   1   0
    sku              -  1.000    2   0   0   0   0
    description      -  1.000    2   0   0   0   0
    quantity         -  0.667    1   1   0   0   0
    unit_price       -  1.000    2   0   0   0   0
```

## Did the document pass?

`overall_score` is the average of the field scores, from 0 to 1. Fields with a higher weight count for more:

```text
overall_score = sum(field_score * field_weight) / sum(field_weights)
```

If no field could be scored, as when the ground truth answers none of the questions in a [decision model](decision-models.md), `overall_score` is `1.0` and `result.unscored` is `True`. Bulk evaluation leaves that document out of its average score.

`matched` is true when `overall_score` is at least `match_threshold`, which is 0.7 unless you change it. This invoice scored 0.646, so it didn't pass. A document can also pass and still have mistakes in it, so check `failures` too.

`field_scores` holds the score of each field:

- **A single value** scores how similar it is to the right answer. If it misses its threshold, it usually scores 0.
- **A nested object** scores the average of its own fields.
- **A list** scores the total of its paired items divided by the length of the longer list. Here the mouse scores 1, the cable 0.75 and the missing keyboard 0, so `line_items` scores 1.75 / 3 = 0.583.

Whether a value that misses its threshold keeps part of its score depends on `clip_under_threshold`. The defaults are different for [`StructuredModel`](README.md#how-each-parameter-affects-scoring), [JSON Schema](README.md#extension-reference), [plain Pydantic models](../../API-Reference/auto.md#inference) and [lists](../../Advanced/classification-logic.md#list-contract).

A field that is empty on both sides scores 1, because leaving it empty was correct. If most of your fields are usually empty, this makes `overall_score` look high. See [Sparse Objects](../Best-Practices/README.md#sparse-objects).

## What went wrong?

`failures` has one row for each mistake, with the expected value, the value the AI returned and the reason:

```python
for failure in result.failures:
    key = failure.expected_key or failure.actual_key
    print(f"{key}: {failure.reason}")
```

```text
po_number: false alarm (unmatched prediction)
line_items[1].quantity: below threshold (0.000 < 1.0)
line_items[2]: false negative (unmatched ground truth)
```

A number in brackets is the item's position in the list, starting at 0. `line_items[1].quantity` is the quantity of the cable.

`field_comparisons` has the same kind of row for every value, including the correct ones.

## How each value is counted

Stickler puts each value into one of five groups:

| Count | Right answer | AI's answer | What it tells you |
|---|---|---|---|
| `tp`, true positive | Has a value | Close enough | The AI got it right. |
| `fd`, false discovery | Has a value | Not close enough | The AI found the field but got the value wrong. |
| `fa`, false alarm | Empty | Has a value | The AI made something up. |
| `fn`, false negative | Has a value | Empty | The AI missed it. |
| `tn`, true negative | Empty | Empty | The AI was right to leave it empty. |

Many tools count `fd` and `fa` together as false positives. Stickler keeps them apart because they need different fixes: one is a reading mistake, and the other is an invented value. If you need the combined number, `fp` is `fd + fa`.

## Precision, recall, F1 and accuracy {: #derived-metrics }

These four numbers summarize the counts:

| Metric | Question it answers | Formula |
|---|---|---|
| Precision | Of the values the AI returned, how many were right? | `tp / (tp + fp)` |
| Recall | Of the values it should have found, how many did it get? | `tp / (tp + fn)` |
| F1 | How good are precision and recall together? | `2 * precision * recall / (precision + recall)` |
| Accuracy | How many values were right, including the ones left empty? | `(tp + tn) / (tp + tn + fp + fn)` |

You can read them for the document or for one field:

```python
# The document
print(f"{result.f1:.3f}")

# One field, across every matched item
print(f"{result['line_items.quantity'].f1:.3f}")
```

```text
0.800
0.667
```

None of these numbers use your weights. `overall_score` does.

Recall doesn't go down when the AI returns a wrong value instead of an empty one, because a wrong value is an `fd` and not an `fn`. So recall can go up when an empty answer becomes a wrong one. To count wrong values as missed too, call [`compare_with()`](#the-compare_with-dictionary) with `recall_with_fd=True`. [Hungarian Matching](../../Advanced/hungarian-matching.md#two-moves-that-push-recall-in-opposite-directions) has an example.

## `overall` vs `aggregate`

When your data has lists or nested objects, there are two ways to count it:

- **`overall`** counts the fields of the document itself. Each item in a list counts once, as a whole.
- **`aggregate`** counts every single value in the document, including the values inside those items.

```python
for name in ("overall", "aggregate"):
    c = getattr(result, name)
    print(f"{name:10} tp {c.tp}  fd {c.fd}  fa {c.fa}  fn {c.fn}")
```

```text
overall    tp 4  fd 0  fa 1  fn 1
aggregate  tp 9  fd 1  fa 1  fn 4
```

The three mistakes count differently:

- **The invented PO number** is an `fa` in both, because it's a single value on the document.
- **The wrong quantity** is only in `aggregate`. Three of the cable's four fields are right, so the item as a whole passes, and `overall` counts it as correct.
- **The missing keyboard** is one `fn` in `overall`, because it's one item. It's four in `aggregate`, because it has four values.

`result.precision`, `result.recall`, `result.f1` and `result.accuracy` all come from `overall`. For the same numbers per value, use `result.aggregate.f1` and so on. `print(result)` shows them on the `every value` line when the two differ. A [bulk result](bulk-evaluation.md#output) has both too, summed over its documents.

### How `aggregate` counts values

`aggregate` counts every value once. A list of text or numbers has one value per element, and a field that's empty on both sides isn't a mistake.

How the values in a list item are counted depends on whether the item found a match:

| List item | How its values count |
|---|---|
| Matched | Each field is compared: right is a `tp`, wrong is an `fd`, missing is an `fn`, invented is an `fa` |
| Paired, but below `match_threshold` | None are right, including values in its own lists. Each is an `fd`, and if one side has more values, the extras are `fn` or `fa` |
| Missing from the prediction | Each expected value is an `fn` |
| Extra in the prediction | Each predicted value is an `fa` |

**Why does a rejected item get no credit?** Below the threshold, Stickler treats the two as different items. Two different products can both have a quantity of 1, but that doesn't mean the AI read the quantity correctly.

!!! note "If too many items are being rejected"

    There are two settings to adjust:

    - **`match_threshold`:** lower it to accept looser matches. On a `StructuredModel`, set it on the item's class. On a plain Pydantic model, pass it to `evaluate()`, which also lowers the score the whole document needs: at 0.6, this invoice would match. If you set it too low, items that really are different start to match, and values that agree by chance earn credit.
    - **Field weights:** give more weight to the fields that identify an item, such as `sku`, and less to the ones that don't, such as `quantity`. Items then match when their key fields agree, even if other details are wrong. On a `StructuredModel`, set `weight` on each field. On a plain Pydantic model, pass `weight_hints=True` to `evaluate()`, and Stickler picks the weights from the field names.

    Weights also change `overall_score`, because the same weights are used to score the document.

A nested object that isn't in a list is different. There's only one it could be compared with, so its fields are always compared, whatever the object scores. If one side is missing the object, its values are all `fn` or all `fa`.

The invoice shows how this adds up. You can check the totals yourself:

- `tp + fd + fn` is the number of values you expected: 9 + 1 + 4 = 14.
- `tp + fd + fa` is the number of values the AI returned: 9 + 1 + 1 = 11.

By default, recall leaves out `fd`, so it doesn't count a rejected item's wrong values as missed. It can still drop, because none of the item's values count as right. To count them as missed too, use `compare_with()` with `recall_with_fd=True`.

### Which node answers which question

Every field has its own `overall` and `aggregate`:

| Question | Where to look |
|---|---|
| How many list items did the AI find? | `result["line_items"].overall` |
| How many values in the list are right? | `result["line_items"].aggregate` |
| How often is one field right, across all matched items? | `result["line_items.quantity"].f1` |
| Is anything wrong anywhere? | Both `result.overall` and `result.aggregate` |

To count list items, use the list's own `overall`. The document's `overall` also includes its other fields.

A field inside a list, such as `line_items.quantity`, only counts matched items. The values of missing, extra and rejected items are added to the list as a whole, so its fields can add up to less than its `aggregate`.

### Asking whether anything failed

Check both. `overall` misses a wrong value inside an item that matched, and `aggregate` misses an object that fails as a whole while each of its fields passes:

```python
mistakes = (
    result.overall.fp + result.overall.fn
    + result.aggregate.fp + result.aggregate.fn
)
print("clean" if mistakes == 0 else "has mistakes")
```

```text
has mistakes
```

Use this as a yes or no answer. A mistake that shows up in both is counted twice. An item with every field empty has no values to count, so if one goes missing from a list inside another list, only that inner list's `overall` shows it.

## The `compare_with()` dictionary

`expected.compare_with(predicted)` is the older way to score a `StructuredModel`. It returns the same numbers as a dictionary. You need it for a few options, such as `recall_with_fd` and confidence metrics. [Which call do I use?](README.md#which-call-do-i-use) lists them, and [Coming from `compare_with()`](../../API-Reference/results.md#coming-from-compare_with) shows where each key went in `evaluate()`.

By default, the dictionary has `overall_score` and `field_scores`. If the prediction was built with `from_json()`, it also has `prediction_raw`, the JSON you passed in. Each of these arguments adds a key:

| Argument | Adds |
|---|---|
| `include_confusion_matrix=True` | [`confusion_matrix`](#confusion_matrix), with the counts and metrics |
| `document_non_matches=True` | [`non_matches`](#non_matches), with a record of each mistake |
| `document_field_comparisons=True` | [`field_comparisons`](#field_comparisons), with a row for every value |

### `confusion_matrix`

```python
Model = stickler.StructuredModel.from_pydantic(Invoice)
gt = Model.from_json(expected.model_dump())
pred = Model.from_json(predicted.model_dump())

raw = gt.compare_with(pred, include_confusion_matrix=True)
cm = raw["confusion_matrix"]

print(f"{cm['overall']['derived']['cm_f1']:.3f}")
print(cm["fields"]["line_items"]["overall"]["fn"])
```

```text
0.800
1
```

- **`overall`** and **`aggregate`** hold the counts [described above](#overall-vs-aggregate). Each has a `derived` key with `cm_precision`, `cm_recall`, `cm_f1` and `cm_accuracy`.
- **`fields`** holds the same structure for each field.
- **`non_matches`** is always an empty list. The records are in the top-level `non_matches`.

This is the check for whether anything failed, using the dictionary:

```python
clean = (
    cm['aggregate']['fp'] + cm['aggregate']['fn'] == 0
    and cm['overall']['fp'] + cm['overall']['fn'] == 0
)
```

#### Rank fields by errors

This prints the F1 and the number of wrong values for each field:

```python
print(f"Total F1: {cm['aggregate']['derived']['cm_f1']:.3f}")

for section, data in cm['fields'].items():
    if 'aggregate' in data:
        f1 = data['aggregate']['derived']['cm_f1']
        errors = data['aggregate']['fp'] + data['aggregate']['fn']
        print(f"  {section}: F1={f1:.3f}, Errors={errors}")
```

```text
Total F1: 0.750
  invoice_id: F1=1.000, Errors=0
  vendor: F1=1.000, Errors=0
  po_number: F1=0.000, Errors=1
  line_items: F1=0.737, Errors=5
```

### `non_matches`

Each mistake has a record. Which keys it has depends on the kind of field and the kind of mistake:

| Field | Type | Description |
|-------|------|-------------|
| `field_path` | string | Path to the field (`"contact.phone"`, `"products[0]"`, `"products[0].name"`). |
| `non_match_type` | string | `"false_discovery"`, `"false_alarm"` or `"false_negative"`. |
| `ground_truth_value` | any | The expected value (null for false alarms). |
| `prediction_value` | any | The predicted value (null for false negatives). |
| `similarity_score` | float | False discoveries only. |
| `details` | dict | Scalar and nested fields: holds `"reason"` (e.g., `"below threshold (0.300 < 1.0)"`). |
| `reason` | string | List records: the reason, in place of `details`. |
| `similarity` | float | Whole list-item false discoveries: the same value as `similarity_score`. |
| `required_match_failed` | list of string | Unmatched list items vetoed against every present candidate on the other side: the first failing `required_match` field per candidate, deduplicated in encounter order. Also appended to `reason`. |

A list item that matches overall but has a sub-field below its threshold produces a record at the sub-field (`"products[0].name"`), not at the item. That record has `reason` (currently always `"field mismatch"`) and `similarity_score`, with no `similarity` and no `details`.

### `field_comparisons`

For a list of simple values, dicts or plain models, there's one row for each item. For a list of `StructuredModel` objects, there's one row for each field of an item that matched, and one row for the whole item if it didn't. The [list contract](../../Advanced/classification-logic.md#list-contract) has the exact rules.

Each row has these keys:

| Field | Type | Description |
|-------|------|-------------|
| `expected_key` | string | Field path in ground truth. |
| `expected_value` | any | The ground truth value. |
| `actual_key` | string | Field path in prediction (may differ for list items due to Hungarian matching). |
| `actual_value` | any | The predicted value. |
| `match` | bool | Whether the row's own classification is TP or TN: a value or object row met its threshold, except a top-level or nested-model pair that cannot be compared, which is `false` whatever the threshold ([Reports](../../Advanced/classification-logic.md#list-contract)). |
| `score` | float | Raw similarity score. |
| `weighted_score` | float | For a value row, the clipped score multiplied by the field's weight. A list element row ignores the list field's weight: a primitive element row carries its raw, unclipped similarity, an object row carries its score, and a leaf of a TP item uses the leaf's own weight. |
| `reason` | string | Human-readable explanation. |
