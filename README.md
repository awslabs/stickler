# Stickler

[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/awslabs/stickler)

Stickler is a Python library for checking structured AI output against the right answer. It compares each field in a way that suits its type, so a wrong total counts as a mistake and a small spelling difference doesn't have to. You get a score, and a list of exactly what went wrong.

[Documentation](https://awslabs.github.io/stickler/) · [Ultra Quick Start](https://awslabs.github.io/stickler/Getting-Started/ultra-quick-start/) · [Examples](https://awslabs.github.io/stickler/Examples/)

## Install

```bash
pip install stickler-eval
```

You need Python 3.10 or later.

## Score a Pydantic model

If your AI already returns a [Pydantic](https://docs.pydantic.dev/) model, you can score it without any setup. Pass in the right answer and the AI's output:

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

Everything in the printout is also available as an attribute, such as `result.f1` or `result.failures`. The [Ultra Quick Start](https://awslabs.github.io/stickler/Getting-Started/ultra-quick-start/) shows how to see why a field failed and how to change the way it's compared.

## Choose how each field is compared

Some mistakes matter more than others. A wrong shipment ID sends a package to the wrong place, but a reworded delivery note changes nothing. To tell Stickler which is which, describe your data with a `StructuredModel`:

```python
from stickler import (
    ComparableField,
    ExactComparator,
    FuzzyComparator,
    NumericComparator,
    StructuredModel,
)


class Shipment(StructuredModel):
    shipment_id: str = ComparableField(comparator=ExactComparator(), weight=3.0)
    cost: float = ComparableField(comparator=NumericComparator(absolute_tolerance=0.01))
    note: str = ComparableField(comparator=FuzzyComparator(), threshold=0.6, weight=0.5)


result = stickler.evaluate(
    Shipment(shipment_id="SHP-001", cost=12.50, note="Left at the front door"),
    Shipment(shipment_id="SHP-001", cost=12.50, note="Left at front door"),
)
print(f"{result.overall_score:.3f}")
```

```text
0.989
```

- The **comparator** decides how similar two values are. There are comparators for IDs, numbers, dates, phone numbers, text, positions and more.
- The **threshold** is how similar they need to be to count as correct.
- The **weight** says how much the field matters.

[Getting Started](https://awslabs.github.io/stickler/Getting-Started/) builds a complete example step by step, and [Comparators](https://awslabs.github.io/stickler/Guides/Comparators/) helps you pick one for each field. You can also keep these settings in a [JSON Schema](https://awslabs.github.io/stickler/Advanced/dynamic-models/#method-2-json-schema) instead of in Python.

## What else it does

- **Lists:** items are paired with their closest match, so a different order doesn't count as a mistake.
- **Nested data:** objects inside objects are scored field by field.
- **[Whole test sets](https://awslabs.github.io/stickler/Guides/Evaluation/bulk-evaluation/):** score many documents and get totals for each field, as numbers or as an HTML report.
- **[Confidence scores](https://awslabs.github.io/stickler/Guides/Evaluation/confidence-evaluation/):** check whether your AI is right when it says it's sure.
- **[Agents](https://awslabs.github.io/stickler/Guides/Use-Cases/evaluate-strands-agent/) and [tool calls](https://awslabs.github.io/stickler/Guides/Use-Cases/evaluating-tool-calls/):** score what an agent returns and which tools it called.
- **[Decision models](https://awslabs.github.io/stickler/Guides/Evaluation/decision-models/)** (experimental): find the confidence at which you can accept a model's answers without a review.
- **[Bounding boxes](https://awslabs.github.io/stickler/Advanced/bbox-map-metrics/):** measure how accurately a model locates values on a page.

## Optional extras

A few features need another package. Install the extra by name, as in `pip install "stickler-eval[llm]"`:

| Extra | What it's for |
|---|---|
| `semantic` | `SemanticComparator`, which compares meaning using Amazon Bedrock embeddings |
| `llm` | `LLMComparator`, which asks an LLM to compare two values |
| `bert` | `BERTComparator`, which compares meaning using a model on your machine |
| `docsplit` | Scoring how a document packet was split |
| `reporting` | Passing a pandas DataFrame as `ProcessEvaluation.matrix`. HTML reports don't need it. |
| `mlflow` | `SticklerScorer`, for [MLflow](https://awslabs.github.io/stickler/Guides/Integrations/mlflow/) evaluations |
| `all` | Everything except `bert` and `mlflow` |

## Contributing

To work on Stickler, clone the repository and run the tests with [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
git clone https://github.com/awslabs/stickler.git
cd stickler
uv sync
uv run pytest tests/
```

See [CONTRIBUTING.md](https://github.com/awslabs/stickler/blob/main/CONTRIBUTING.md) for the rest. If you use an AI coding assistant, have it read [AGENTS.md](https://github.com/awslabs/stickler/blob/main/AGENTS.md) first, then the `README.md` in the directory it's changing.

## License

Stickler is licensed under the [Apache License 2.0](https://github.com/awslabs/stickler/blob/main/LICENSE).
