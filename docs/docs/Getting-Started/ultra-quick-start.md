---
title: Ultra Quick Start
description: "Score a Pydantic model you already have, with no setup."
---

# Ultra Quick Start

If your AI already returns a [Pydantic](https://docs.pydantic.dev/) model, you can score it without any setup. Give Stickler the right answer and the AI's output. It decides how to compare each field, and you can see and change what it decided.

```python
# pip install stickler-eval
import stickler

result = stickler.evaluate(ground_truth, prediction)

print(result)                 # verdict, what failed and why, every field

result.overall_score          # weighted similarity in [0, 1]
result.f1                     # precision, recall and accuracy too
result.failures               # each wrong value: expected, predicted, reason
```

Here `ground_truth` is the right answer and `prediction` is what the AI returned. Both are ordinary instances of your Pydantic model.

## The full example

This invoice has some of the types that are awkward to compare by hand: an enum, a date, an optional field and a list of items. You can paste it into a file and run it.

```python
import datetime
import enum
from typing import List, Optional

from pydantic import BaseModel

import stickler


class Priority(str, enum.Enum):
    LOW = "low"
    HIGH = "high"


class LineItem(BaseModel):
    sku: str
    description: str
    quantity: int
    unit_price: float


class Invoice(BaseModel):
    invoice_id: str
    vendor_name: str
    invoice_date: datetime.date
    total_amount: float
    priority: Priority
    notes: Optional[str] = None
    line_items: List[LineItem] = []


ground_truth = Invoice(
    invoice_id="INV-2024-0042",
    vendor_name="Acme Corporation",
    invoice_date=datetime.date(2024, 3, 15),
    total_amount=1247.50,
    priority=Priority.HIGH,
    notes="Net 30 payment terms",
    line_items=[
        LineItem(
            sku="WM-100", description="Wireless Mouse",
            quantity=2, unit_price=29.99,
        ),
        LineItem(
            sku="UC-050", description="USB-C Cable 1m",
            quantity=5, unit_price=12.99,
        ),
    ],
)

# What the AI returned: small differences, and the items in another order.
prediction = Invoice(
    invoice_id="INV-2024-0042",
    vendor_name="Acme Corp",                       # abbreviated
    invoice_date=datetime.date(2024, 3, 15),
    total_amount=1247.50,
    priority=Priority.HIGH,
    notes="net 30 terms",                          # reworded
    line_items=[
        LineItem(
            sku="UC-050", description="USB-C Cable 1 m",
            quantity=5, unit_price=12.99,
        ),
        LineItem(
            sku="WM-100", description="Wireless Mouse",
            quantity=2, unit_price=29.99,
        ),
    ],
)

result = stickler.evaluate(ground_truth, prediction)

print(result)
```

```text
EvalResult: matched
  overall_score 0.857 (match_threshold 0.7)
  precision 0.875  recall 1.000  f1 0.933  (tp 7, fd 1, fa 0, fn 0, tn 0)
  every value: precision 0.929  recall 1.000  f1 0.963  (tp 13, fd 1, fa 0, fn 0, tn 0)

  failures: 1
    vendor_name: below threshold (0.562 < 0.85)
      expected 'Acme Corporation'
      got      'Acme Corp'

  field          score     f1   tp  fd  fa  fn  tn
  invoice_id     1.000  1.000    1   0   0   0   0
  vendor_name    0.000  0.000    0   1   0   0   0
  invoice_date   1.000  1.000    1   0   0   0   0
  total_amount   1.000  1.000    1   0   0   0   0
  priority       1.000  1.000    1   0   0   0   0
  notes          1.000  1.000    1   0   0   0   0
  line_items     0.996  1.000    2   0   0   0   0
    sku              -  1.000    2   0   0   0   0
    description      -  1.000    2   0   0   0   0
    quantity         -  1.000    2   0   0   0   0
    unit_price       -  1.000    2   0   0   0   0
```

The counts show how each value was judged: `tp` is correct, `fd` is wrong, `fn` is missing, `fa` was filled in when it should have been empty, and `tn` was correctly left empty. Fields inside a list have counts but no score, so `score` shows `-`.

You didn't configure anything, and Stickler still treated each field differently:

- `invoice_id` had to match exactly, because an ID with a typo is a different ID.
- `total_amount` was compared as a number, with a small tolerance.
- `invoice_date` was compared as a date, not as text.
- `priority` is an enum, so it had to match exactly.
- `notes` was compared as free text, so "net 30 terms" is close enough to "Net 30 payment terms".
- `line_items` scored 0.996 even though the items came back in another order. Stickler pairs up the most similar items instead of comparing by position.
- `vendor_name` failed. "Acme Corp" wasn't close enough to "Acme Corporation" for a name. [Why did a field fail?](#why-did-a-field-fail) explains how that was decided.

## Use the result in code

Everything in the printout is also available as an attribute:

```python
result.matched                       # True: overall_score is at least 0.7
result["vendor_name"].threshold_applied_score   # 0.0
result["line_items.sku"].f1          # 1.0, one field across every list item

for row in result.failures:
    print(row.expected_key, row.expected_value, row.actual_value, row.reason)

# Save it. stickler.EvalResult.model_validate_json(saved) loads it again.
saved = result.model_dump_json()
```

[Result Objects](../API-Reference/results.md) lists every attribute, and shows how to fail a build on a low score or load results into pandas.

## Why did a field fail?

Call `explain()` to see how Stickler compared each field:

```python
for field, info in result.explain().items():
    print(f"{field:22} {info['comparator'][:22]:22}",
          info["threshold"], info["source"], sep="  ")
```

```text
invoice_id             ExactComparator         1.0  name-token
vendor_name            LevenshteinComparator   0.85  name-token
invoice_date           DateComparator          0.95  name-token
total_amount           NumericComparator       0.95  name-token
priority               ExactComparator         1.0  type
notes                  FuzzyComparator         0.6  name-token
line_items             Hungarian (per-element  0.7  type
line_items.sku         ExactComparator         1.0  name-token
line_items.description FuzzyComparator         0.6  name-token
line_items.quantity    NumericComparator       1.0  name-token
line_items.unit_price  NumericComparator       0.95  name-token
```

The comparator measures how similar two values are, from 0 to 1. The threshold is how similar they need to be to count as correct. Fields inside a list are named with a dot, as in `line_items.sku`.

For one field, `verdict` says what happened to this pair of values:

```python
result.explain()["vendor_name"]["verdict"]
# 'raw 0.56 < threshold 0.85 -> clipped to 0.0'
```

The two names are 56% similar, and Stickler asks for 85% on a name. A value that misses its threshold scores 0. If 56% is good enough for you, [change that field](#change-one-decision).

The last column says what each choice was based on:

- **`type`**: the field's Python type. `priority` is an enum, so it has to match exactly.
- **`name-token`**: a word in the field's name. `invoice_id` contains `id`, so it has to match exactly too.

## Change one decision

To change how one field is compared, create a subclass and declare only that field. The other fields stay as they were:

```python
from stickler import ComparableField, LevenshteinComparator, StructuredModel

class InvoiceEval(StructuredModel.from_pydantic(Invoice)):
    vendor_name: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.5
    )

result = stickler.evaluate(
    InvoiceEval.from_json(ground_truth.model_dump(by_alias=False)),
    InvoiceEval.from_json(prediction.model_dump(by_alias=False)),
)
print(f"{result.overall_score:.3f}, failures: {len(result.failures)}")
```

```text
0.937, failures: 0
```

"Acme Corp" now passes, and the score goes from 0.857 to 0.937.

A few things to know:

- Always choose a comparator. Without one, a field is compared as text, even if it holds a number.
- Keep `by_alias=False` if your model uses aliases, because `InvoiceEval` reads field names.
- `InvoiceEval` also compares fields marked `Field(exclude=True)`, which `evaluate()` [leaves out](../API-Reference/auto.md#excluded-fields) when you give it the plain model.

To keep these settings in a file instead of in code, see [Model Export](../Advanced/model-export.md).

## How Stickler chooses

| Your field looks like | Stickler uses | Why |
|---|---|---|
| `bool`, `Enum`, `Literal` | `ExactComparator` | it has to be the same value |
| `int` | `NumericComparator` (exact) | counts are exact |
| `float` | `NumericComparator` (small tolerance) | `1247.50` is close enough to `1247.5001` |
| `date` / `datetime` | `DateComparator` | compares dates, not text |
| `str` | `LevenshteinComparator` | tolerate typos |
| a field named `*_id`, `sku`, `code` | `ExactComparator` | IDs must be exact |
| a field named `*amount`, `price`, `total` | `NumericComparator` | money |
| a field named `notes`, `description` | `FuzzyComparator` | free text, reworded is fine |
| a field named `address`, `addr`, `street`, `city`, `location` | `FuzzyComparator` (word order ignored), threshold 0.8 | `12 Main St` and `Main St 12` match |
| name and type disagree (`amount: str`) | the type wins | a number comparator can't read every string |
| a nested model | each field inside it, separately | you can see which part was wrong |
| a `List[Model]` | the most similar items, paired up | order doesn't matter |
| `Field(exclude=True)` | nothing, it is left out | outside the model's output ([details](../API-Reference/auto.md#excluded-fields)) |

Two things to watch with addresses:

- One wrong letter can still pass. `Austin` and `Austix` are 83% similar, which is above the 0.8 threshold.
- If the field name also contains a word like `vendor`, `name` or `email`, that word decides. `vendor_address`, `street_name` and `city_name` use `LevenshteinComparator` at 0.85, and `email_address` uses `ExactComparator`.

`LevenshteinComparator` and `FuzzyComparator` ignore case and surrounding whitespace, so `ACME SUPPLY` matches `Acme Supply`. `ExactComparator` is case-sensitive, except on a field named `email`, `url` or `uri`.

The full rules are in [`src/stickler/auto/README.md`](https://github.com/awslabs/stickler/blob/main/src/stickler/auto/README.md).

## Options

`evaluate()` takes two options, and `eval_for()` is faster when you have many pairs to score:

```python
# Reuse across many pairs (faster than evaluate() per pair):
spec = stickler.eval_for(Invoice)
result = spec.evaluate(ground_truth, prediction)

# Set the bar for result.matched and for pairing list items:
result = stickler.evaluate(ground_truth, prediction, match_threshold=0.8)

# Let field names hint at business importance (id/amount weigh more):
result = stickler.evaluate(ground_truth, prediction, weight_hints=True)
```

Every field counts the same unless you say otherwise. With `weight_hints=True`, Stickler guesses which fields matter most from their names: `invoice_id` counts 3 times as much as usual, and `total_amount` 2.5 times. `explain()` shows the weight of each field.

To score a whole dataset, use the [bulk evaluator](../Guides/Evaluation/bulk-evaluation.md). It chooses the same settings as `evaluate()`:

```python
from stickler import BulkStructuredModelEvaluator

evaluator = BulkStructuredModelEvaluator(target_schema=Invoice)
for gt, pred in [(ground_truth, prediction)]:   # your dataset
    evaluator.update(gt, pred)
print(evaluator.compute().metrics["cm_f1"])   # corpus-level F1
```

If you [changed a field](#change-one-decision), pass `InvoiceEval` as `target_schema`. The loop stays the same.

!!! tip "Want to set every field yourself?"
    [Getting Started](README.md) shows how to choose the comparator, threshold and weight for each field in Python. To keep them in a JSON Schema instead, see [Choosing a Configuration Path](choosing-a-configuration-path.md).

## From an LLM JSON string

If you have the AI's raw text instead of a Pydantic object, parse it with `json.loads()` and pass the result to `from_json()`. Use `from_json()` rather than Pydantic's own `model_validate_json()`, which rejects a date written as `"03/15/2024"`. Stickler can read that date.

```python
import json

from stickler import BulkStructuredModelEvaluator, StructuredModel

InvoiceEval = StructuredModel.from_pydantic(Invoice)


def parse(text):
    """The prediction, or None if the text did not parse."""
    try:
        data = json.loads(text)
        return InvoiceEval.from_json(data) if isinstance(data, dict) else None
    except ValueError:  # json.JSONDecodeError and pydantic's ValidationError
        return None


outputs = {
    "inv-1": '{"invoice_id": "INV-2024-0042", "vendor_name": "Acme Corporation", '
    '"invoice_date": "03/15/2024", "total_amount": 1247.5, "priority": "high"}',
    "inv-2": "Sorry, I can't read this invoice.",
}
expected = InvoiceEval.from_json(ground_truth.model_dump())

evaluator = BulkStructuredModelEvaluator(target_schema=InvoiceEval)
unparsed = []
for doc_id, text in outputs.items():
    predicted = parse(text)
    if predicted is None:
        unparsed.append(doc_id)
    else:
        evaluator.update(expected, predicted, doc_id=doc_id)

run = evaluator.compute()
print(f"f1 {run.f1:.3f}, documents {run.document_count}, unparsed {unparsed}")
```

```text
f1 0.769, documents 1, unparsed ['inv-2']
```

Always report `unparsed` next to the score. Documents that failed to parse aren't in the score, so without that number the run looks better than it was.

Some details about what fails to parse:

- `json.loads()` raises `json.JSONDecodeError` on text that is not JSON, including JSON inside a Markdown code fence.
- `from_json()` raises pydantic's `ValidationError` when a required key is missing or null, or a value does not convert, such as `"1,247.50"` for a `float` or a string for a list. Check for a dict first, as `parse()` does: a JSON list, number or `null` is not a valid input.
- A string the field cannot read, such as `"next week"` for a date, does not raise an error. It counts as a wrong value.
- On a hand-written `StructuredModel`, a missing required top-level key does not raise. It becomes `None` and counts as `fn`.

## Next steps

- [Thresholds and Metrics](thresholds-and-metrics.md) explains how close is close enough, and what the scores mean.
- [Bulk Evaluation](../Guides/Evaluation/bulk-evaluation.md) covers scoring a whole test set.
- [Evaluating a Strands Agent](../Guides/Use-Cases/evaluate-strands-agent.md) scores an agent's output from start to finish.
- [Getting Started](README.md) shows how to set up every field yourself.
