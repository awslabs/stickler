---
title: Strands Evals
description: "Use Stickler to score structured output in Strands Evals."
---

# Strands Evals

[Strands Evals](https://github.com/strands-agents/evals) ships a `StructuredOutputSimilarity` evaluator that scores an agent's structured output field by field, with stickler as its scoring engine. Its other option for structured output, `Equals`, scores a prediction that differs only in capitalisation 0.0, the same as one that is wrong throughout.

Scoring an agent without an `Experiment`? See [Evaluating a Strands Agent](../Use-Cases/evaluate-strands-agent.md).

## Install

```bash
pip install "strands-agents-evals[stickler]>=1.6.0"
```

## Example

This runs offline: the task returns a fixed output where your agent call would go.

```python
from pydantic import BaseModel
from strands_evals import Case, Experiment, eval_task
from strands_evals.evaluators import StructuredOutputReport, StructuredOutputSimilarity


class Invoice(BaseModel):
    invoice_id: str
    vendor_name: str
    total_amount: float


@eval_task()
def extract(case):
    # With an agent: output = agent(case.input, structured_output_model=Invoice).structured_output
    output = Invoice(invoice_id="INV-0042", vendor_name="Acme Corp", total_amount=1247.50)
    # Return a dict: any other return value is converted to a string.
    return {"output": output}


truth = Invoice(invoice_id="INV-0042", vendor_name="Acme Corporation", total_amount=1247.50)
report = Experiment[str, Invoice](
    cases=[Case[str, Invoice](name="doc-1", input="document text", expected_output=truth)],
    evaluators=[StructuredOutputSimilarity(Invoice)],
    report_cls=StructuredOutputReport,  # adds per_case() and metrics()
).run_evaluations(extract)

print(report.reasons)
# ['weakest fields: vendor_name=0.00']
print(report.per_case()[0]["field_scores"])
# {'invoice_id': 1.0, 'vendor_name': 0.0, 'total_amount': 1.0}
```

## Reading the report

| Read | For |
|---|---|
| `report.overall_score` | Mean score across cases |
| `report.scores` | One weighted score per case |
| `report.per_case()` | Field scores per document, in case order |
| `report.metrics().field_metrics` | Confusion matrix per field path, including nested paths |
| `report.display()` | A table in the terminal |

The counts in `field_metrics` separate failures that need different fixes: `fn` is a value the agent missed, `fa` one it invented and `fd` one it got wrong.

Give each output type its own `Experiment`, because a rollup covers one schema. An output that does not validate as the model scores 0 and fails; it appears in `report.scores` but not in `per_case()` or `metrics()`.

To roll up a saved report, load it with `StructuredOutputReport.from_file(path)`. Two limits of the harness to know:

- `Experiment.to_dict` and the `strands-evals run` CLI drop `report_cls`, so load their report JSON through `StructuredOutputReport` too.
- `report.to_file()` raises on a model with a `datetime.date` field, so write `path.write_text(report.model_dump_json())` instead. Do not change the field to `str`: it would lose `DateComparator`, and a date wrong by a month would pass.

## A sharp edge worth knowing

`test_pass` is a **document** verdict, not a per-field one. Fields are weighted
uniformly by default, so on a five-field invoice one entirely wrong field costs only
0.2 and the document still clears the 0.7 default.

Separately, a field absent on both sides scores `1.0`, because a value the model
correctly left blank is a value it got right. On a sparse extraction schema those
uninformative fields outvote the informative ones, and taken to its conclusion a
prediction that found *nothing* can clear the threshold on score alone. The evaluator
therefore requires both the weighted score **and** `recall` to clear
`match_threshold`; recall counts only fields that had a value to find, so it reads
`0.0` for a blank extraction. Measured, on a 10-field schema with 2 populated:

| prediction | score | recall | `test_pass` |
|---|---|---|---|
| found nothing | 0.800 | 0.000 | `False` |
| both correct | 1.000 | 1.000 | `True` |
| vendor wrong | 0.900 | 1.000 | `True` |

For a stricter check than the default: raise `match_threshold`, gate on named fields
from `report.per_case()`, read `fd` from `report.metrics()`, or raise `weight` on the
fields you expect to be populated, which is usually cleanest because it makes the score
itself reflect what you care about. See
[Sparse Objects](../Best-Practices/README.md#sparse-objects).

## Reading nested rows

Rows under a list, such as `line_items.sku`, count matched pairs of elements rather than documents, so they can total more than the number of cases. A pair scoring below the match threshold (the evaluator's `match_threshold` for a plain model, the element class's own for a `StructuredModel`) counts as one `fd` on the list and adds nothing to the rows under it, so read those rows with `.get()`.

## Compatibility

The `stickler` extra accepts any stickler 1.x, so the parts of stickler the evaluator reads are part of stickler's 1.x public contract:

- `eval_for` and `aggregate_from_comparisons`, imported from `stickler`, and `ProcessEvaluation`, from `stickler.utils.process_evaluation`
- `eval_for()` with its `match_threshold` and `weight_hints` keywords, and `evaluate()` and `explain()` on the spec it returns
- `EvalResult`: `overall_score`, `matched`, `precision`, `recall`, `f1`, `field_scores` and `raw`
- `raw["confusion_matrix"]["overall"]`: the `tp`, `fn`, `fd` and `fa` counts
- `raw` without `prediction_raw` is plain JSON, so it can be saved and loaded
- `aggregate_from_comparisons()` on those `raw` results without `prediction_raw`, and the `field_metrics` it returns

Changing any of these needs a major version of stickler, or a release coordinated with Strands Evals. The [contract tests](https://github.com/awslabs/stickler/tree/dev/tests/integrations) enforce this.

## Notebooks

- [`Strands_Evals_Evaluator.ipynb`](https://github.com/awslabs/stickler/blob/dev/examples/notebooks/Strands_Evals_Evaluator.ipynb): every feature above, offline, on six invoices broken six ways.
- [`Strands_Evals_Offline_Agent.ipynb`](https://github.com/awslabs/stickler/blob/dev/examples/notebooks/Strands_Evals_Offline_Agent.ipynb): from an agent's stored response to its score, offline. Start here if you have not seen an agent response before.
- [`Strands_Evals_FCC_Live_Agent.ipynb`](https://github.com/awslabs/stickler/blob/dev/examples/notebooks/Strands_Evals_FCC_Live_Agent.ipynb): a live agent on five real invoices. Needs Bedrock access.
