---
title: Stickler Documentation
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

See the [ordered examples index](Examples.md) for all notebooks and runnable scripts, their requirements, and whether they need credentials.

---

## How Stickler Works

Stickler has four main parts, and each one uses the part below it:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
graph TD
    A["<b>BulkStructuredModelEvaluator</b><br/>Scores a whole test set and adds up the results"]
    B["<b>StructuredModel</b><br/>Describes one document, such as an invoice.<br/>Its score is the weighted average of its fields"]
    C["<b>ComparableField</b><br/>Describes one field, such as the total: how to compare it,<br/>how similar is close enough, and how much it counts"]
    D["<b>Comparator</b><br/>Measures how similar two values are, from 0 to 1.<br/>There are comparators for IDs, numbers, dates, text and more"]
    A -->|for each document| B
    B -->|for each field| C
    C -->|for each pair of values| D
```

If you pass a plain Pydantic model, Stickler sets up the fields and comparators for you.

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
