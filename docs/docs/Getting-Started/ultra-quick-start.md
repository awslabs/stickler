---
title: Ultra Quick Start
---

# Ultra Quick Start

**Already have a Pydantic model? You can evaluate with it as-is, with no configuration required.**

If you have a [Pydantic](https://docs.pydantic.dev/) model (say, the `response_model` your agent produces structured output with) you do **not** need to define a `StructuredModel`, pick comparators, choose thresholds, or write a JSON schema. Hand Stickler your two objects and it picks sensible defaults for you, then shows you exactly what it chose.

```python
# pip install stickler-eval
import stickler

result = stickler.evaluate(ground_truth, prediction)

print(result)                 # verdict, what failed and why, every field

result.overall_score          # weighted similarity in [0, 1]
result.f1                     # precision, recall and accuracy too
result.failures               # each wrong value: expected, predicted, reason
```

That's the whole integration. `ground_truth` and `prediction` are ordinary Pydantic instances of the same model.

## The full example

Here is a realistic model with the types that usually make evaluation annoying: an enum, a date, an optional field, and a nested list. You configure none of it.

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
        LineItem(sku="WM-100", description="Wireless Mouse", quantity=2, unit_price=29.99),
        LineItem(sku="UC-050", description="USB-C Cable 1m", quantity=5, unit_price=12.99),
    ],
)

# What the model actually produced: minor variations, reordered list.
prediction = Invoice(
    invoice_id="INV-2024-0042",
    vendor_name="Acme Corp",                       # abbreviated
    invoice_date=datetime.date(2024, 3, 15),
    total_amount=1247.50,
    priority=Priority.HIGH,
    notes="net 30 terms",                          # reworded
    line_items=[
        LineItem(sku="UC-050", description="USB-C Cable 1 m", quantity=5, unit_price=12.99),
        LineItem(sku="WM-100", description="Wireless Mouse", quantity=2, unit_price=29.99),
    ],
)

result = stickler.evaluate(ground_truth, prediction)

print(result)
```

```text
EvalResult: matched
  overall_score 0.857 (match_threshold 0.7)
  precision 0.875  recall 1.000  f1 0.933  (tp 7, fd 1, fa 0, fn 0, tn 0)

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

`tp` is a correct value and `tn` one rightly left empty. `fd` is a wrong value, `fn` a missing one, and `fa` one that should not be there. Inside a list, a field has counts but no score of its own, so `score` shows `-`.

Notice what happened with **zero configuration**:

- `invoice_id` was matched **exactly** (an ID typo is never "close enough").
- `total_amount` matched despite being a float, using a small numeric tolerance.
- `invoice_date` matched as a real date, not string edit-distance.
- `priority` (an enum) matched exactly.
- `notes` ("Net 30 payment terms" vs "net 30 terms") matched with **fuzzy** text matching, so reworded free text still counts.
- `line_items` scored **0.996** even though the list was reordered. Stickler pairs list elements optimally (Hungarian matching) rather than comparing by position.
- `vendor_name` scored **0.0**, and that's the interesting one. Read on.

## Use the result in code

`print` is for reading. Everything it shows is a typed attribute, and the shape is the same for every document:

```python
result.matched                       # True: overall_score is at least 0.7
result["vendor_name"].threshold_applied_score   # 0.0
result["line_items.sku"].f1          # 1.0, one field across every list item

for row in result.failures:
    print(row.expected_key, row.expected_value, row.actual_value, row.reason)

saved = result.model_dump_json()     # stickler.EvalResult.model_validate_json(saved) loads it
```

See [Result Objects](../API-Reference/results.md) for every attribute, and for recipes such as gating a build or loading results into pandas.

## Every decision is inspectable

You didn't make any of these choices, so you shouldn't have to defend them from memory. `.explain()` tells you exactly what Stickler decided and why, for when a reviewer (or future you) asks:

```python
for field, info in result.explain().items():
    print(f"{field:22} {info['comparator']:40} threshold={info['threshold']} src={info['source']}")
```

```text
invoice_id             ExactComparator                          threshold=1.0 src=name-token
vendor_name            LevenshteinComparator                    threshold=0.85 src=name-token
invoice_date           DateComparator                           threshold=0.95 src=name-token
total_amount           NumericComparator                        threshold=0.95 src=name-token
priority               ExactComparator                          threshold=1.0 src=type
notes                  FuzzyComparator                          threshold=0.6 src=name-token
line_items             Hungarian (per-element StructuredModel)  threshold=0.7 src=type
line_items.sku         ExactComparator                          threshold=1.0 src=name-token
line_items.description FuzzyComparator                          threshold=0.6 src=name-token
line_items.quantity    NumericComparator                        threshold=1.0 src=name-token
line_items.unit_price  NumericComparator                        threshold=0.95 src=name-token
```

Nested fields appear under dotted paths (`line_items.sku`), so every decision at every depth is auditable.

And the answer to "why did `vendor_name` score 0.0 for *this* pair?" is right in the result:

```python
result.explain()["vendor_name"]["verdict"]
# 'raw 0.56 < threshold 0.85 -> clipped to 0.0'
```

"Acme Corporation" vs "Acme Corp" was 56% similar, **below** the `0.85` similarity threshold Stickler picked for a name field, and by default scores under the threshold are clipped to zero. A near-miss and a total mismatch are distinguishable at a glance. If you disagree with a decision, [change it](#change-one-decision).

`src` tells you where each decision came from:

- **`type`**: inferred from the Python type. For example, `priority: Priority` is an enum, so it gets `ExactComparator`.
- **`name-token`**: sharpened by the field name. A field named `..._id` gets `ExactComparator`, `..._amount` gets `NumericComparator`, and `notes` gets `FuzzyComparator`.

## Change one decision

Subclass the inferred model and declare only the field you want to change. Every other field keeps what Stickler inferred:

```python
from stickler import ComparableField, LevenshteinComparator, StructuredModel

class InvoiceEval(StructuredModel.from_pydantic(Invoice)):
    vendor_name: str = ComparableField(comparator=LevenshteinComparator(), threshold=0.5)

result = stickler.evaluate(
    InvoiceEval.from_json(ground_truth.model_dump(by_alias=False)),
    InvoiceEval.from_json(prediction.model_dump(by_alias=False)),
)
print(f"{result.overall_score:.3f}, failures: {len(result.failures)}")
```

```text
0.937, failures: 0
```

`InvoiceEval` reads field names, so keep `by_alias=False` if your model has aliases. It also compares `Field(exclude=True)` fields, which `evaluate(Invoice)` [leaves out](../API-Reference/auto.md#excluded-fields).

Always name a comparator: a field declared without one is compared as text, even a number. To keep the settings in a file instead, see [Model Export](../Advanced/model-export.md).

## How it decides (the 10-second version)

| Your field looks like | Stickler uses | Why |
|---|---|---|
| `bool`, `Enum`, `Literal` | `ExactComparator` | must match exactly |
| `int` | `NumericComparator` (exact) | counts are exact |
| `float` | `NumericComparator` (small tolerance) | `1247.50` is close enough to `1247.5001` |
| `date` / `datetime` | `DateComparator` | real date semantics, not text |
| `str` | `LevenshteinComparator` | tolerate typos |
| a field named `*_id`, `sku`, `code` | `ExactComparator` | IDs must be exact |
| a field named `*amount`, `price`, `total` | `NumericComparator` | money |
| a field named `notes`, `description` | `FuzzyComparator` | free text, reworded is fine |
| a field named `address`, `addr`, `street`, `city`, `location` | `FuzzyComparator` (word order ignored), threshold 0.8 | `12 Main St` and `Main St 12` match. A name or email token is checked first: `vendor_address`, `street_name` and `city_name` use `LevenshteinComparator` at 0.85, and `email_address` uses `ExactComparator`. Beware: `Austin` and `Austix` also match (0.83) |
| name and type disagree (`amount: str`) | the type wins | a comparator that cannot parse the type would mis-score |
| a nested model | recurse into it | field-by-field |
| a `List[Model]` | Hungarian matching | order-independent |
| `Field(exclude=True)` | nothing, it is left out | outside the model's output ([details](../API-Reference/auto.md#excluded-fields)) |

`LevenshteinComparator` and `FuzzyComparator` ignore case and surrounding whitespace, so `ACME SUPPLY` matches `Acme Supply`. `ExactComparator` is case-sensitive, except on a field named `email`, `url` or `uri`.

Full rules and rationale live in [`src/stickler/auto/README.md`](https://github.com/awslabs/stickler/blob/main/src/stickler/auto/README.md).

## Options

The defaults are meant to be enough, but if you want a little more control without defining a `StructuredModel`:

```python
# Reuse across many pairs (faster than evaluate() per pair):
spec = stickler.eval_for(Invoice)
result = spec.evaluate(ground_truth, prediction)

# Set the bar for result.matched and for pairing list items:
result = stickler.evaluate(ground_truth, prediction, match_threshold=0.8)

# Let field names hint at business importance (id/amount weigh more):
result = stickler.evaluate(ground_truth, prediction, weight_hints=True)
```

By default every field weighs the same (`weight=1.0`), because business-criticality is not something a plain model encodes and we would rather not guess it silently. `weight_hints=True` turns on name-based weighting (for example, `invoice_id` at 3x and `total_amount` at 2.5x), and, as always, `.explain()` shows you exactly what changed.

Scoring a whole dataset? The same inference is available as a regular
`StructuredModel` constructor, so the standard
[Bulk Evaluation](../Guides/Evaluation/bulk-evaluation.md) pattern applies
exactly as documented:

```python
from stickler import BulkStructuredModelEvaluator, StructuredModel

InvoiceEval = StructuredModel.from_pydantic(Invoice)   # same inference as evaluate()
dataset = [(ground_truth, prediction)]                  # your (ground truth, prediction) pairs

evaluator = BulkStructuredModelEvaluator(target_schema=InvoiceEval)
for gt, pred in dataset:
    evaluator.update(
        InvoiceEval.from_json(gt.model_dump()),
        InvoiceEval.from_json(pred.model_dump()),
    )
print(evaluator.compute().metrics["cm_f1"])   # corpus-level F1
```

If `Invoice` sets `serialize_by_alias=True`, use `model_dump(by_alias=False)`: `InvoiceEval` reads field names.

!!! tip "Want full control?"
    When you outgrow inference, move to [Getting Started: configure fields by hand](README.md) with explicit `ComparableField` comparators, thresholds, and weights. `stickler.evaluate` is the on-ramp, not a ceiling.

    Configuring from a file instead? See [Choosing a Configuration Path](choosing-a-configuration-path.md).

## From an LLM JSON string

Parse the text with `json.loads()` and build the prediction with `from_json()`. `Invoice.model_validate_json(text)` is stricter: it rejects `"03/15/2024"` for a `date`, which `DateComparator` reads as a date.

```python
import json

from stickler import BulkStructuredModelEvaluator, StructuredModel

InvoiceEval = StructuredModel.from_pydantic(Invoice)


def parse(text):
    """The prediction, or None when the text is not a JSON object the model accepts."""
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

- `json.loads()` raises `json.JSONDecodeError` on text that is not JSON, including JSON inside a Markdown code fence.
- `from_json()` raises pydantic's `ValidationError` when a required key is missing or null, or a value does not convert, such as `"1,247.50"` for a `float` or a string for a list. Check for a dict first, as `parse()` does: a JSON list, number or `null` is not a valid input.
- A string the field cannot read, such as `"next week"` for a date, does not raise. It is kept and scores as a wrong value.
- On a hand-written `StructuredModel`, a missing required top-level key does not raise. It becomes `None` and counts as `fn` ([#189](https://github.com/awslabs/stickler/issues/189)).

Stickler never sees a document that did not parse, so report `unparsed` beside the scores. Left out, it makes the run look better than it is.

## Next steps

- **Deciding between inference and JSON Schema?** See [Choosing a Configuration Path](choosing-a-configuration-path.md).
- **Reading or saving a result?** See [Result Objects](../API-Reference/results.md).
- **Understanding thresholds and metrics?** See [Thresholds and Metrics](thresholds-and-metrics.md).
- **Evaluating a Strands agent?** See [Evaluating a Strands Agent](../Guides/Use-Cases/evaluate-strands-agent.md).
- **Scoring a whole test set?** See [Bulk Evaluation](../Guides/Evaluation/bulk-evaluation.md).
- **Want to tune comparators by hand?** See [Getting Started: configure fields by hand](README.md).
