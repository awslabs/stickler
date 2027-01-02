---
title: Langfuse
description: "Use Stickler as an evaluator in Langfuse experiments."
---

# Langfuse

`stickler_evaluator` scores structured output field by field in
[Langfuse](https://langfuse.com/), so you can see which field is wrong.
It needs no LLM judge.

## Install

```bash
pip install stickler-eval "langfuse>=4,<6"
```

## Score an experiment

```python
from langfuse import get_client
from pydantic import BaseModel
from stickler.integrations.langfuse import stickler_evaluator


class Invoice(BaseModel):
    shipment_id: str
    amount: float


def extract_invoice(*, item, **kwargs):
    # Call your model here.
    return {"shipment_id": "SHP-1", "amount": 99.0}


result = get_client().run_experiment(
    name="invoices",
    data=[
        {
            "input": "invoice-1.png",
            "expected_output": {"shipment_id": "SHP-1", "amount": 10.0},
        }
    ],
    task=extract_invoice,
    evaluators=[stickler_evaluator(Invoice)],
)
print(result.format(include_item_results=True))
```

Pass a plain pydantic model, or a `StructuredModel` to use your own
comparators and weights.

## Scores

Each row gets one score per top-level field, such as `stickler.amount`, plus
`stickler.overall`, `stickler.precision`, `stickler.recall` and `stickler.f1`.
The overall score's metadata holds the confusion-matrix counts.

To use several evaluators at once, give each its own prefix:
`stickler_evaluator(Invoice, prefix="invoice")`.

A prediction that fails validation scores 0 everywhere, and the overall
score's comment says why. This includes a JSON string, so parse the output
before returning it from your task. A missing `expected_output` raises, and
so does an invalid one when the prediction is valid. Langfuse logs the error
and saves no scores for that row.

## Score existing traces

`run_batched_evaluation` takes the same evaluator. Your mapper supplies the
right answer. Langfuse 5 goes through every observation in a trace, so filter
to the one that holds the extraction. Its output is a JSON string, so parse it:

```python
import json

from langfuse.batch_evaluation import EvaluatorInputs


def mapper(*, item, **kwargs):
    return EvaluatorInputs(
        input=item.input,
        output=json.loads(item.output),
        expected_output=answers[item.trace_id],  # your own lookup
    )


get_client().run_batched_evaluation(
    mapper=mapper,
    evaluators=[stickler_evaluator(Invoice)],
    filter=json.dumps(
        [
            {
                "type": "string",
                "column": "name",
                "operator": "=",
                "value": "extract-invoice",  # your observation's name
            }
        ]
    ),
)
```

On Langfuse 4, pass `scope="traces"`, use `item.output` directly and look up
the answer by `item.id`. The filter then matches trace names.

## Limits

- **Client side only.** The evaluator runs in your Python process, not in
  Langfuse's server-side evaluators.
- **Top-level fields only.** A nested `address` scores as `stickler.address`,
  not `stickler.address.city`
  ([#249](https://github.com/awslabs/stickler/issues/249)).
- **Reserved field names.** A model with a field named `overall`, `precision`,
  `recall` or `f1` is rejected. Rename the field; a pydantic alias keeps the
  JSON name.
