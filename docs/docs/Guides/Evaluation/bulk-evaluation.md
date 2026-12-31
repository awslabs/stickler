---
title: Bulk Evaluation
description: "Score a whole test set and get totals for each field."
---

# Bulk Evaluation

`BulkStructuredModelEvaluator` scores a whole test set. You pass it one document at a time and ask for the totals at the end. It keeps the counts and a record of each mismatch, but not the documents themselves, so it works for large test sets.

You get precision, recall and F1 for the whole set and for each field. You can also save a result for each document to a JSONL file and find the documents that scored worst.

For a single document, use [`stickler.evaluate()`](README.md#which-call-do-i-use).

---

## Basic Setup

The examples on this page share this setup. `dataset` holds the right answer, the prediction and an ID for each document. `json_dataset` holds the same kind of data as plain JSON, with confidence scores:

```python
from stickler import (
    BulkStructuredModelEvaluator,
    ComparableField,
    ExactComparator,
    LevenshteinComparator,
    StructuredModel,
)


class Invoice(StructuredModel):
    invoice_id: str = ComparableField(
        comparator=ExactComparator(), threshold=1.0, weight=2.0
    )
    vendor: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.8, weight=1.0
    )


dataset = [
    (
        Invoice(invoice_id="INV-001", vendor="Acme Corp"),
        Invoice(invoice_id="INV-001", vendor="Acme Corp"),
        "doc_001",
    ),
    (
        Invoice(invoice_id="INV-002", vendor="Globex Inc"),
        Invoice(invoice_id="INV-002", vendor="Globex"),
        "doc_002",
    ),
]

json_dataset = [
    (
        "doc_001",
        {"invoice_id": "INV-001", "vendor": "Acme Corp"},
        {
            "invoice_id": {"_value": "INV-001", "_confidence": 0.97},
            "vendor": {"_value": "Acme Corp", "_confidence": 0.92},
        },
    ),
    (
        "doc_002",
        {"invoice_id": "INV-002", "vendor": "Globex Inc"},
        {
            "invoice_id": {"_value": "INV-999", "_confidence": 0.35},
            "vendor": {"_value": "Globex", "_confidence": 0.45},
        },
    ),
]

evaluator = BulkStructuredModelEvaluator(target_schema=Invoice)
```

The `target_schema` argument accepts a `StructuredModel` subclass or a plain Pydantic class. For a plain class, comparators and thresholds are inferred as [`stickler.evaluate()`](../../Getting-Started/ultra-quick-start.md) infers them, and you pass your ordinary instances to `update()`.

Passing anything else to `update()`, such as a dict or an instance of an unrelated class, raises `TypeError`. Against a hand-written `StructuredModel`, a plain class is unrelated when it shares no field name with it.

---

## The Update / Compute Pattern

There are two steps:

1. **`update()`**: Call this once for each document. It scores the pair, adds its counts to the totals and returns that document's [`EvalResult`](../../API-Reference/results.md).
2. **`compute()`**: Call this at the end to get the totals.

```python
# Accumulate results one pair at a time
for gt_model, pred_model, doc_id in dataset:
    evaluator.update(gt_model, pred_model, doc_id=doc_id)

# Compute final metrics
result = evaluator.compute()
print(result)
```

```text
ProcessEvaluation: 2 documents
  weighted_overall_score 0.833
  precision 0.750  recall 1.000  f1 0.857  (tp 3, fd 1, fa 0, fn 0, tn 0)

  field        mean     f1   tp  fd  fa  fn  tn
  invoice_id  1.000  1.000    2   0   0   0   0
  vendor      0.500  0.667    1   1   0   0   0
```

`mean` is the field's average score, or `-` where it has none. The counts are summed over the documents.

If your documents have lists or nested objects, an `every value` line can follow the first. Read it too: the first line's F1 can be 1.000 with rows missing inside a list item. See [`overall` vs `aggregate`](understanding-results.md#overall-vs-aggregate).

### Use the result in code

```python
result.weighted_overall_score   # average document score, respecting field weights
result.f1                       # also precision, recall and accuracy
result.aggregate.f1             # the same rates, over every value
result["vendor"].f1             # one field across every document; a typo suggests the closest
result["vendor"].mean_score
saved = result.model_dump_json()  # stickler.ProcessEvaluation.model_validate_json(saved) loads it
```

In `saved`, `result.f1` is `overall.f1` and `result["vendor"].f1` is `fields.vendor.overall.f1`.

`update()` returns `None` for a document that raised. Use its return value to act on a document as it is scored:

```python
for gt_model, pred_model, doc_id in dataset:
    document = evaluator.update(gt_model, pred_model, doc_id=doc_id)
    if document is not None and not document.matched:
        print(document)
```

### Find the worst documents

Pass `keep_documents=True` to keep a summary of each document. `print(result)` then lists the lowest scores, and `result.documents` holds them all:

```python
evaluator = BulkStructuredModelEvaluator(target_schema=Invoice, keep_documents=True)
evaluator.update_batch(dataset)

for document in evaluator.compute().documents:
    print(document.doc_id, document.overall_score, document.matched, document.f1)
```

It is off by default because memory and `get_state()` then grow with the number of documents. When merging states, set it on every evaluator.

`update()` accepts an optional `doc_id` for tracking errors and labeling per-document output. For legacy pandas workflows, `evaluator.evaluate_dataframe(df)` evaluates a DataFrame directly.

### Gate a run

Check each document as it is scored, with the same `gate()` as [Gate a build](../../API-Reference/results.md#recipes). `None` means the document raised or was rejected, and `compute().errors` lists it unless `elide_errors=True`:

```python
def gate(document, must_be_right):
    """True when the document matched and no path in must_be_right has an error."""
    return document.matched and not any(
        document[p].overall.fd + document[p].overall.fa + document[p].overall.fn
        for p in must_be_right
    )


must_be_right = ["invoice_id", "vendor"]
failed_docs = []

evaluator = BulkStructuredModelEvaluator(target_schema=Invoice)
for gt_model, pred_model, doc_id in dataset:
    document = evaluator.update(gt_model, pred_model, doc_id=doc_id)
    if document is None or not gate(document, must_be_right):
        failed_docs.append(doc_id)

print(failed_docs)
```

```text
['doc_002']
```

### Find the weakest fields

Sort by error count, not by `f1` as `pretty_print_metrics()` does:

```python
evaluator = BulkStructuredModelEvaluator(target_schema=Invoice)
evaluator.update_batch(dataset)
result = evaluator.compute()


def field_errors(field):
    return field.overall.fd + field.overall.fa + field.overall.fn


for field in sorted(result.fields.values(), key=field_errors, reverse=True):
    print(f"{field.path:12} errors {field_errors(field)}  f1 {field.f1:.3f}")
```

```text
vendor       errors 1  f1 0.667
invoice_id   errors 0  f1 1.000
```

Each field's `f1` has its own denominator, so it does not compare across fields: a value counts once per document, and a leaf inside a list once per matched item. Items that are missing, extra or below the match threshold count only on the list's own row.

### Compare two runs

Compare runs on the same documents, by error count for the reason above. Check that `stickler_version` matches too: scores can move between releases. Here the ground truth stands in for a second model's predictions:

```python
from stickler.utils.process_evaluation import ProcessEvaluation

saved = result.model_dump_json()  # the earlier run, as saved

evaluator = BulkStructuredModelEvaluator(target_schema=Invoice)
evaluator.update_batch([(gt_model, gt_model, doc_id) for gt_model, _, doc_id in dataset])

before = ProcessEvaluation.model_validate_json(saved)
after = evaluator.compute()
assert (before.document_count, len(before.errors)) == (after.document_count, len(after.errors))

for path in before.fields:
    print(f"{path:12} errors {field_errors(before[path])} -> {field_errors(after[path])}")
```

```text
invoice_id   errors 0 -> 0
vendor       errors 1 -> 0
```

---

## Constructor Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `target_schema` | `Type[BaseModel]` | `None` | The `StructuredModel` or plain Pydantic class to score. Required when using `update()`. |
| `verbose` | `bool` | `False` | Print progress information (every 1,000 documents and at completion). |
| `document_non_matches` | `bool` | `True` | Track detailed non-match information for every failed field. |
| `elide_errors` | `bool` | `False` | When `True`, skip documents that raise errors silently. When `False`, record the error and count a false negative. |
| `individual_results_jsonl` | `str` | `None` | File path for appending per-document comparison results as JSONL. |
| `confidence_metrics` | `List[ConfidenceMetric]` | `None` | Confidence metrics to compute (defaults to `[AUROCMetric()]`). Pass one of `confidence_metrics` or `accumulators`, not both. |
| `accumulators` | `List[PostComparisonAccumulator]` | `None` | Custom post-comparison accumulators (defaults to `[ConfidenceAccumulator()]`). Pass one of `accumulators` or `confidence_metrics`, not both. |
| `keep_documents` | `bool` | `False` | Keep one summary per document on `result.documents`. |

---

## Batch Processing

For processing multiple pairs in a single call, use `update_batch()`:

```python
# Pass a list of (ground_truth, prediction, doc_id) tuples
evaluator.update_batch(dataset)
```

This calls `update()` for each tuple and triggers garbage collection for batches of 1,000 or more items.

---

## Monitoring Progress

You can check intermediate metrics at any point without resetting the evaluator state:

```python
evaluator = BulkStructuredModelEvaluator(target_schema=Invoice)
evaluator.update_batch(dataset[:1])

# After processing some documents...
current = evaluator.get_current_metrics()
print(f"Documents so far: {current.document_count}")
print(f"Current F1: {current.f1:.3f}")

# Continue processing more documents...
evaluator.update_batch(dataset[1:])

# Final computation
final = evaluator.compute()
```

---

## Output

`compute()` returns a [`ProcessEvaluation`](../../API-Reference/results.md#bulk-results). The main attributes:

| Attribute | Description |
|-----------|-------------|
| `document_count` | Documents counted. |
| `overall` | Counts over the top-level fields. `precision`, `recall`, `f1` and `accuracy` read it. |
| `aggregate` | Counts over [every value](understanding-results.md#overall-vs-aggregate), including those inside lists and nested objects. `None` if a loaded state or a saved comparison came without it. |
| `weighted_overall_score` | See [below](#weighted-overall-score). |
| `fields` | Dotted path to that field's `overall` counts and `mean_score`. |
| `documents` | One summary per document, with `keep_documents=True`. |
| `errors` | One record for each document that raised, each accumulator failure, and each failed JSONL write. |
| `non_matches` | Every failure record, each with its `doc_id`, when `document_non_matches=True`. `None` after a load or merge of state ([below](#checkpointing-and-distributed-processing)). |
| `confidence_metrics` | See [Confidence Evaluation](confidence-evaluation.md). |
| `metrics`, `field_metrics` | The same numbers as `overall` and `fields`, as dicts: `metrics["cm_f1"]` is `f1`, and `field_metrics["vendor"]["cm_f1"]` is `result["vendor"].f1`. |

---

### Weighted Overall Score

`weighted_overall_score` is the mean of per-document `overall_score`; use it instead of `f1` when weights differ. The denominator is the count of documents with a finite `overall_score` (`0.0` when none are eligible). A document marked `unscored`, because its ground truth answers none of the decision questions, is left out even though its `overall_score` is `1.0`.

`mean_score` is the mean field score over documents where the field was scored. Where it was not, it is `None`, and absent from `field_metrics`. For a value inside a list element, `mean_score` is `None`; for an object or list inside a list, each document contributes the mean over its matched items.

---

## JSONL Output

When you provide the `individual_results_jsonl` parameter, each counted call to `update()`, so not a rejected repeat, appends a JSON line to the specified file:

```python
evaluator = BulkStructuredModelEvaluator(
    target_schema=Invoice,
    individual_results_jsonl="results.jsonl",
)

for gt_model, pred_model, doc_id in dataset:
    evaluator.update(gt_model, pred_model, doc_id)

evaluator.close()
```

With `individual_results_jsonl`, call `evaluator.close()` (or `compute()`) to release the file. Each line in `results.jsonl` contains:

```json
{"doc_id": "doc_001", "comparison_result": {"field_scores": {...}, "overall_score": 0.92, ...}}
```

Each line holds `doc_id` and `comparison_result`, the full `compare_with()` output: `confusion_matrix`, `field_comparisons`, and `non_matches` included (when `document_non_matches=True`). Every line is strict JSON: NaN and infinite numbers are written as `null`, except a `doc_id`, a confidence (`_confidence`, `prediction_confidences`), or a box-map value (`ground_truth_bboxes`, `prediction_bboxes`), which is written as the string `"nan"`, `"inf"` or `"-inf"`. Strings keep replay matching `update()`: a string confidence is still rejected, while a string box is still present but fails box parsing and scores zero IoU; `null` would read either value as absent.

Lines are appended only after the comparison has been successfully accumulated into the bulk evaluator's state, so the JSONL reflects "successfully accumulated" outcomes rather than "attempted" ones. Documents that error inside `update()` are recorded in the in-memory error list and do not produce a JSONL row. If the write itself fails, for example on a full disk, the document still counts once: `errors` gets a record with the file path under `jsonl`, and no false negative is added.

---

## Saving and Loading Metrics

Save aggregate metrics to JSON for reporting or later analysis:

```python
evaluator.save_metrics("evaluation_metrics.json")
```

The output file includes overall metrics, the same metrics over every value (`aggregate_metrics`), field-level metrics, processing statistics, error summaries, evaluator configuration, and the `stickler_version` that computed the scores (under `metadata`).

---

## Checkpointing and Distributed Processing

For long-running jobs, you can checkpoint the evaluator state and restore it later:

```python
# Save checkpoint
state = evaluator.get_state()

# Later, restore and continue
evaluator.load_state(state)
```

To combine results from multiple evaluator instances (e.g., parallel workers processing different data shards):

```python
# Worker 1
worker1 = BulkStructuredModelEvaluator(target_schema=Invoice)
# ... process shard 1 ...
state1 = worker1.get_state()

# Worker 2
worker2 = BulkStructuredModelEvaluator(target_schema=Invoice)
# ... process shard 2 ...
state2 = worker2.get_state()

# Merge into a single evaluator
combined = BulkStructuredModelEvaluator(target_schema=Invoice)
combined.load_state(state1)
combined.merge_state(state2)

final_result = combined.compute()
```

The state does not carry non-match rows, so `non_matches` is `None` after `load_state()` or `merge_state()` brings in documents. To keep the rows from each worker, set `individual_results_jsonl`. `stickler_version` is kept when every worker ran the same release, and is `None` otherwise.

---

## Map/Reduce: Single-Doc Compare, Bulk Aggregate

Compare documents individually in a map step, save results to JSONL (`prediction_raw` is preserved automatically for `from_json()` rich values), and aggregate later via `update_from_comparison_result()` or `aggregate_from_comparisons()`. See [Map/Reduce Evaluation](../../Advanced/map-reduce-evaluation.md) for the full pattern and requirements.

---

## Pretty Printing

For quick terminal output of accumulated metrics, use:

```python
evaluator.pretty_print_metrics()
```

This displays a formatted summary including overall confusion matrix counts, derived metrics, field-level performance sorted by F1 score, error summaries, and processing statistics.

For single-document or custom result dictionaries (standard `compare_with()` output, evaluator format, or `ProcessEvaluation`), Stickler also provides `print_confusion_matrix()`:

```python
from stickler.structured_object_evaluator.utils.pretty_print import print_confusion_matrix

gt_model, pred_model, _ = dataset[1]
comparison = gt_model.compare_with(pred_model, include_confusion_matrix=True)
print_confusion_matrix(comparison, show_details=True)
```

It supports color output, visual progress bars, field filtering with regex patterns, and sorting by name, precision, recall, or F1.

---

## HTML Reports

Stickler includes an `EvaluationHTMLReporter` that generates interactive HTML reports from evaluation results. The reporter supports `ProcessEvaluation` objects from `BulkStructuredModelEvaluator`, an `EvalResult` from `stickler.evaluate()`, and individual comparison results.

```python
from stickler.reporting.html.html_reporter import EvaluationHTMLReporter

reporter = EvaluationHTMLReporter()
reporter.generate_report(
    evaluation_results=result,
    output_path="report.html",
    title="Invoice Extraction Evaluation",
)
```

The reporter accepts `ProcessEvaluation` objects from bulk evaluation, an `EvalResult` for one document (not one loaded from JSON, which has no comparison to report), individual comparison result dictionaries, optional document file mappings for linking source documents, a `model_schema` parameter that shows each field's threshold beside its F1 score, and a path to a JSONL file of individual results for per-document drill-down.

The threshold shown is the similarity one value needs to count as a match, not a target for F1. For a `List[StructuredModel]` field it is the element class's `match_threshold`.

To limit the width of document images, set `image_thumbnail_size` (pixels) on the `ReportConfig` you pass as `config`.

With a JSONL file of individual results, a source document appears when you select it in the report. Without one, the report shows every image in `document_files`, or a link to every PDF.

---

## Complete Example

```python
evaluator = BulkStructuredModelEvaluator(
    target_schema=Invoice,
    verbose=True,
    document_non_matches=True,
    individual_results_jsonl="invoice_results.jsonl",
)

for gt_model, pred_model, doc_id in dataset:
    evaluator.update(gt_model, pred_model, doc_id=doc_id)

result = evaluator.compute()
evaluator.pretty_print_metrics()
evaluator.save_metrics("metrics.json")
```
