---
title: Stickler Documentation
hide:
  - toc
---

# Stickler Documentation

Stickler is a Python library for checking structured AI output against the right answer. It compares each field in a way that suits its type, so a wrong total counts as a mistake and a small spelling difference doesn't have to. You get a score, and a list of exactly what went wrong.

If you have a Pydantic model, you can start right away. Pass in the right answer and the AI's output:

```python
from pydantic import BaseModel
import stickler

class Invoice(BaseModel):
    invoice_id: str
    vendor: str
    total: float

expected = Invoice(invoice_id="INV-001", vendor="Acme Corp", total=1250.00)
predicted = Invoice(invoice_id="INV-001", vendor="Acme Corp", total=1520.00)

print(stickler.evaluate(expected, predicted))
```

```text
EvalResult: not matched
  overall_score 0.667 (match_threshold 0.7)
  precision 0.667  recall 1.000  f1 0.800  (tp 2, fd 1, fa 0, fn 0, tn 0)

  failures: 1
    total: below threshold (0.000 < 0.95)
      expected 1250.0
      got      1520.0

  field       score     f1   tp  fd  fa  fn  tn
  invoice_id  1.000  1.000    1   0   0   0   0
  vendor      1.000  1.000    1   0   0   0   0
  total       0.000  0.000    0   1   0   0   0
```

The counts show how each value was judged: `tp` is correct, `fd` is wrong, `fn` is missing, `fa` was filled in when it should have been empty, and `tn` was correctly left empty.

See the [Ultra Quick Start](Getting-Started/ultra-quick-start.md) for the walkthrough and [Result Objects](API-Reference/results.md) for everything the result holds.

To choose each field's comparator, threshold and weight yourself, see [Getting Started](Getting-Started/README.md).

---

To learn by running something, pick a notebook or script from the [examples](Examples.md).

---

## How Stickler Works

Stickler has four main parts, and each one builds on the part above it. The numbers in the code match the diagram:

<div class="grid" markdown>

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
graph TD
    A["<b>1. Comparator</b><br/>Measures how similar two values are,<br/>from 0 to 1"]
    B["<b>2. ComparableField</b><br/>Describes one field: how to compare it,<br/>how similar is close enough,<br/>and how much it counts"]
    C["<b>3. StructuredModel</b><br/>Describes one document. Its score is<br/>the weighted average of its fields"]
    D["<b>4. BulkStructuredModelEvaluator</b><br/>Scores a whole test set<br/>and adds up the results"]
    A -->|compares the values of| B
    B -->|is part of| C
    C -->|is scored in bulk by| D
```

```python
from stickler import (
    BulkStructuredModelEvaluator,
    ComparableField,
    ExactComparator,
    NumericComparator,
    StructuredModel,
)

# 1. Comparators
exact = ExactComparator()
cents = NumericComparator(absolute_tolerance=0.01)

class Invoice(StructuredModel):  # 3. Model
    # 2. Fields
    invoice_id: str = ComparableField(
        comparator=exact, weight=3.0
    )
    total: float = ComparableField(
        comparator=cents, threshold=0.95
    )

# 4. Evaluator
evaluator = BulkStructuredModelEvaluator(Invoice)

test_set = []  # your (expected, predicted) pairs
for expected, predicted in test_set:
    evaluator.update(expected, predicted)
```

</div>

You only need to write this code to control the details. If you pass a plain Pydantic model, Stickler sets up the fields and comparators for you.

---

<div class="grid cards" markdown>

-   **Getting Started**

    ---

    Score a Pydantic model with no configuration, in 30 seconds.

    [:octicons-arrow-right-24: Get started](Getting-Started/ultra-quick-start.md)

-   **Comparators**

    ---

    Exact, numeric, fuzzy, semantic, LLM-based, and bounding-box (IoU) comparison algorithms.

    [:octicons-arrow-right-24: Choose a comparator](Guides/Comparators/README.md)

-   **Evaluation**

    ---

    Thresholds, weights, clipping, JSON Schema config, and bulk evaluation.

    [:octicons-arrow-right-24: Customize evaluation](Guides/Evaluation/README.md)

-   **Use Cases**

    ---

    Document extraction, OCR, entity extraction, ML evaluation, and ETL validation.

    [:octicons-arrow-right-24: See patterns](Guides/Use-Cases/README.md)

-   **Best Practices**

    ---

    Threshold tuning, SME calibration, weight assignment, and performance.

    [:octicons-arrow-right-24: Learn more](Guides/Best-Practices/README.md)

-   **Advanced**

    ---

    Hungarian algorithm internals, recursive engine, and custom comparators.

    [:octicons-arrow-right-24: Go deeper](Advanced/README.md)

-   **API Reference**

    ---

    Complete documentation for all classes, methods, and configuration.

    [:octicons-arrow-right-24: Browse API](API-Reference/README.md)

-   **Contributing**

    ---

    Report issues, submit pull requests, and development setup.

    [:octicons-arrow-right-24: Contribute](Getting-Started/Contributing/README.md)

</div>
