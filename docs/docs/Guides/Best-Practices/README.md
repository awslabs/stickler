---
title: Best Practices
---
# Best Practices

This section covers practical guidance for getting the most out of Stickler: tuning thresholds, assigning weights, optimizing performance, debugging evaluation results, and designing effective models.

---

## Threshold Tuning

The threshold determines the minimum similarity score required for a field comparison to be classified as a match. Choosing the right threshold depends on the field's role in your business process.

**Start with defaults, then adjust based on your data.** Run an initial evaluation with default thresholds, inspect the field-level scores, and tune from there.

| Field Category               | Threshold Range | Examples                                |
| ---------------------------- | --------------- | --------------------------------------- |
| Critical identifiers         | 0.95 -- 1.0     | Invoice IDs, PO numbers, account codes  |
| Important operational fields | 0.8 -- 0.9      | Names, dates, addresses                 |
| Flexible text fields         | 0.5 -- 0.7      | Descriptions, notes, comments, metadata |

**Guidelines:**

- **IDs and codes** should use `threshold=1.0` with `ExactComparator`. A partial match on an ID is effectively a mismatch.
- **Monetary amounts**: use `NumericComparator(absolute_tolerance=0.01)` (or `relative_tolerance`). It scores 1.0 or 0.0, so the tolerance decides a match, not the threshold.
- **Names and addresses** work well at `threshold=0.8` with `LevenshteinComparator`. This tolerates minor typos while catching significant errors.
- **Free-form text** can use `threshold=0.5-0.7` with `FuzzyComparator`. Variations in phrasing are expected and acceptable.

Use `clip_under_threshold=True` for binary pass/fail fields where partial similarity scores are meaningless:

```python
class Order(StructuredModel):
    order_id: str = ComparableField(
        comparator=ExactComparator(),
        threshold=1.0,
        clip_under_threshold=True,  # Score is 1.0 or 0.0, nothing in between
        weight=3.0,
    )
```

---

## Calibrating Comparators with SMEs

Before deploying, calibrate your comparator thresholds with subject matter experts (SMEs). The process:

1. **Assemble calibration pairs.** Collect 30–50 pairs of (ground truth, prediction) values for each field type.
2. **Get SME labels.** Have an SME label each pair as "match" or "non-match" based on business rules.
3. **Run the comparator.** Compute similarity scores for each pair.
4. **Find the optimal threshold.** Choose the threshold that best separates SME-labeled matches from non-matches (maximize F1 or use ROC analysis).

Once you have calibrated thresholds, encode them as pytest unit tests so they don't regress:

```python
import pytest
from stickler import LevenshteinComparator

@pytest.mark.parametrize("gt,pred,expected_match", [
    ("Acme Corporation", "Acme Corporaton", True),   # 0.94
    ("Acme Corporation", "Beta Industries", False),  # 0.13
    ("Jon Smith", "John Smith", True),               # 0.90
    ("123 Main St", "456 Oak Ave", False),           # 0.18
])
def test_calibration(gt, pred, expected_match):
    score = LevenshteinComparator().compare(gt, pred)
    assert (score >= 0.75) == expected_match
```

This ensures that future changes to comparators or normalization logic don't silently break your calibrated thresholds.

---

## Weight Assignment

Weights reflect **business importance**, not data complexity. A simple string field that drives logistics routing should be weighted higher than a complex nested object that serves as supplementary metadata.

| Priority | Weight Range | Use When                                                       |
| -------- | ------------ | -------------------------------------------------------------- |
| Critical | 2.5 -- 3.0   | Errors cause operational failures (IDs, amounts, status codes) |
| High     | 1.5 -- 2.0   | Errors require manual correction (names, dates, addresses)     |
| Normal   | 1.0          | Standard fields with moderate impact                           |
| Low      | 0.5 -- 0.8   | Nice-to-have fields, secondary information                     |
| Minimal  | 0.1 -- 0.3   | Metadata, debug info, internal notes                           |

**How the weighted average works:**

```
overall_score = sum(field_score * weight) / sum(weight)
```

A field with `weight=3.0` has three times the influence on the overall score compared to a field with `weight=1.0`. This means a perfect score on a critical field compensates for imperfections in lower-priority fields.

**Example: Invoice with business-aligned weights**

```python
from typing import List
from stickler import (
    StructuredModel, ComparableField,
    ExactComparator, NumericComparator, LevenshteinComparator, FuzzyComparator,
)

class LineItem(StructuredModel):
    description: str = ComparableField(comparator=FuzzyComparator(), weight=1.0)
    quantity: int = ComparableField(comparator=ExactComparator(), weight=1.2)
    unit_price: float = ComparableField(
        comparator=NumericComparator(absolute_tolerance=0.01), weight=1.5
    )

class Invoice(StructuredModel):
    invoice_id: str = ComparableField(comparator=ExactComparator(), weight=3.0)
    total_amount: float = ComparableField(
        comparator=NumericComparator(absolute_tolerance=0.01), weight=2.5
    )
    vendor_name: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.8, weight=1.5
    )
    line_items: List[LineItem] = ComparableField(weight=1.0)
    internal_notes: str = ComparableField(comparator=FuzzyComparator(), weight=0.2)
```

!!! tip "Dataset-level headline: use `weighted_overall_score`"
    When evaluating a corpus with `BulkStructuredModelEvaluator`, read the headline number from `result.metrics["weighted_overall_score"]` -- it preserves your declared weights across the dataset. `cm_f1` ignores weights and treats every field-match equally, so a high-weight field being wrong can look identical to a low-weight field being wrong in that single number. See [Weighted Overall Score](../Evaluation/bulk-evaluation.md#weighted-overall-score).

---

## Sparse Objects

Worth knowing if your objects are mostly empty most of the time.

A field absent on **both** sides scores `1.0` and carries its full weight. That is the right call on its own terms: a value the model correctly left blank is a value it got right. But it means the fields carrying no information still vote, so on a sparse object they can outvote the ones that do.

The practical effect is on `matched`, which is just `overall_score >= match_threshold`. Ten optional fields, one populated on the page, prediction returns nothing:

```python
result = stickler.evaluate(gt, pred)
# overall_score 0.9   matched True   <-- nine fields correctly left blank
# f1            0.0                  <-- nothing was actually found
```

So on sparse objects do not lean on `matched` alone. `recall` tells you whether the values that exist were found, `precision` whether anything was invented, and `f1` both. None of the three count correct absence, which is what you want here.

**Set weights higher on the fields you actually expect to be populated.** This is the real fix and it is already in your hands. Same case as above, three fields expected populated and seven rare, prediction still returns nothing:

| Weight on the expected-populated fields | `overall_score` | `matched` |
|---|---|---|
| 1.0 (default) | 0.700 | `True` |
| 2.0 | 0.538 | `False` |
| 3.0 | 0.438 | `False` |
| 5.0 | 0.318 | `False` |

Weighting by what you expect to see makes `overall_score` mean what you wanted it to mean, and `matched` follows.

One related asymmetry: the object similarity used for list matching **excludes** absent-on-both instead of crediting it, because a field blank on every candidate gives the Hungarian cost matrix nothing to discriminate with. The same pair can therefore score `0.0` through `compare()` and `0.9` through `evaluate()`. See [Hungarian Matching](../../Advanced/hungarian-matching.md).

---

## Performance Optimization

### Comparator speed ranking

Comparators vary significantly in computational cost. Choose the simplest comparator that meets your accuracy needs.

| Comparator                | Relative Speed | When to Use                                |
| ------------------------- | -------------- | ------------------------------------------ |
| `ExactComparator`       | Fastest        | IDs, codes, booleans, enums                |
| `NumericComparator`     | Fast           | Prices, quantities, measurements           |
| `LevenshteinComparator` | Fast           | Names, addresses, short text               |
| `FuzzyComparator`       | Moderate       | Descriptions, token-order-independent text |
| `BERTComparator`        | Slow           | Deep semantic similarity                   |
| `SemanticComparator`    | Slow           | Embedding-based semantic comparison        |
| `LLMComparator`         | Slowest        | Complex semantic evaluation with reasoning |

### Use bulk evaluation for large datasets

`BulkStructuredModelEvaluator` is designed for evaluating hundreds or thousands of document pairs. It avoids repeated model creation overhead and provides streaming progress metrics.

```python
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import BulkStructuredModelEvaluator

evaluator = BulkStructuredModelEvaluator(target_schema=MyModel, verbose=True)

for gt, pred, doc_id in dataset:
    evaluator.update(gt, pred, doc_id)

result = evaluator.compute()
```

For very large datasets, use `update_batch()` to process groups of document pairs at once.

!!! tip "Recommended for production"
    **`BulkStructuredModelEvaluator` is the recommended default for evaluating test sets in production.** It handles streaming aggregation, progress reporting, and metrics export. See the [Bulk Evaluation](../Evaluation/bulk-evaluation.md) guide for the full reference.

### General tips

- Avoid `LLMComparator` and `SemanticComparator` unless you genuinely need semantic understanding. `LevenshteinComparator` and `FuzzyComparator` handle most text comparison needs at a fraction of the cost.
- Use `BERTComparator` or `SemanticComparator` only for fields where meaning matters more than surface-level similarity.
- Profile your evaluation pipeline if performance is a concern. Field-level timing can reveal which comparators dominate execution time.

---

## Debugging Tips

### Enable detailed output flags

Stickler provides several flags to expose what is happening during evaluation:

- **`document_non_matches=True`** -- Shows which objects in a list could not be matched. Essential for diagnosing why list-level scores are low.
- **`document_field_comparisons=True`** -- Shows individual field comparison results for each pair. Reveals which specific fields are dragging scores down.
- **`include_confusion_matrix=True`** -- Produces TP/FP/FN/TN counts for classification analysis.

```python
result = ground_truth.compare_with(
    prediction,
    document_non_matches=True,
    document_field_comparisons=True,
    include_confusion_matrix=True,
)
```

### Debugging workflow

1. **Check overall score first.** If it is unexpectedly low, proceed to field-level analysis.
2. **Inspect `field_scores`** to find which fields have low scores.
3. **Enable `document_field_comparisons`** to see the raw similarity values for problem fields.
4. **For list fields**, enable `document_non_matches` to see which items were not paired.
5. **Check comparator and threshold** for the problem field. A common mistake is using `ExactComparator` where `LevenshteinComparator` would be appropriate, or setting a threshold too high for the natural variation in your data.

### Common mistakes

| Mistake                            | Symptom                                        | Fix                                                                                                                                                                                                    |
| ---------------------------------- | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Wrong comparator for field type    | Unexpectedly low scores on text fields         | Use `LevenshteinComparator` or `FuzzyComparator` instead of `ExactComparator`                                                                                                                    |
| Threshold too high                 | Many fields classified as non-matches          | Lower the threshold to match acceptable variation                                                                                                                                                      |
| Threshold too low                  | Poor matches classified as matches             | Raise the threshold to enforce stricter matching                                                                                                                                                       |
| Missing weights on critical fields | Overall score does not reflect business impact | Add weights proportional to field importance                                                                                                                                                           |
| Expecting list order to matter     | `[a, b]` vs `[b, a]` scores 1.0            | A list field's elements are Hungarian-paired regardless of order ([list contract](../../Advanced/classification-logic.md#list-contract)); put the position in the data, such as a `line_number` field |

---

## Model Design Patterns

### Keep models flat when possible

Flat models are easier to debug and reason about. Every field appears directly in the evaluation output.

```python
class FlatInvoice(StructuredModel):
    invoice_id: str = ComparableField(comparator=ExactComparator(), weight=3.0)
    vendor_name: str = ComparableField(comparator=LevenshteinComparator(), weight=1.5)
    vendor_address: str = ComparableField(comparator=LevenshteinComparator(), weight=1.0)
    total_amount: float = ComparableField(comparator=NumericComparator(tolerance=0.01), weight=2.5)
```

### Use nested models for naturally hierarchical data

When data is genuinely hierarchical (e.g., an invoice with line items, an order with products), nested models with list fields use Hungarian matching to find optimal pairings.

```python
class LineItem(StructuredModel):
    match_threshold = 0.7  # Minimum similarity for Hungarian pairing

    description: str = ComparableField(comparator=FuzzyComparator(), weight=1.0)
    amount: float = ComparableField(comparator=NumericComparator(tolerance=0.01), weight=1.5)

class Invoice(StructuredModel):
    invoice_id: str = ComparableField(comparator=ExactComparator(), weight=3.0)
    line_items: List[LineItem] = ComparableField(weight=2.0)
```

### Use JSON Schema for configuration-driven evaluation

When your evaluation criteria need to change without code modifications -- for example, across document types or during A/B testing of field configurations -- use JSON Schema with `x-aws-stickler-*` extensions.

```python
import json
from stickler import StructuredModel

with open("invoice_schema.json") as f:
    schema = json.load(f)

InvoiceModel = StructuredModel.from_json_schema(schema)

gt = InvoiceModel(**ground_truth_data)
pred = InvoiceModel(**prediction_data)
result = gt.compare_with(pred)
```

This pattern is particularly useful for:

- Supporting multiple document types with different evaluation criteria
- Allowing non-developers to adjust evaluation parameters
- Runtime configuration changes without redeployment
- Automated pipelines where schemas are generated programmatically

Note that this is the other of Stickler's two configuration paths, not a refinement of the ones
above: `from_json_schema` takes a schema dict, reads structure rather than field names, and
thresholds the four primitives at `0.5`. See [Choosing a Configuration
Path](../../Getting-Started/choosing-a-configuration-path.md).

See the [Evaluation](../Evaluation/README.md) documentation for the complete extension reference.
