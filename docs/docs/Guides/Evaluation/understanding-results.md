---
title: Understanding Results
---

# Understanding Results

This guide explains how to read and interpret the output of Stickler evaluations -- from single-document comparisons to bulk evaluation aggregates.

---

## Result Structure

`stickler.evaluate()` returns a typed [`EvalResult`](../../API-Reference/results.md), the easiest way to read one document:

```python
result = stickler.evaluate(ground_truth, prediction)

print(result)                         # verdict, what failed, every field
result.failures                       # rows with expected, actual and reason
result["billing.city"].f1             # one field, by path
```

`compare_with()` returns the same numbers as a dictionary, whose keys depend on the arguments ([key by key](../../API-Reference/results.md#coming-from-compare_with)). The rest of this page explains those numbers and shows the dictionary form.

A default call returns two keys:

```python
result = ground_truth.compare_with(prediction)
```

```json
{
  "field_scores": {
    "invoice_id": 1.0,
    "customer_name": 0.85,
    "total_amount": 1.0,
    "notes": 0.62
  },
  "overall_score": 0.92
}
```

### `overall_score` (float)

A weighted average of all field scores, ranging from 0.0 to 1.0 (`1.0` with `unscored=True` when no field was scored, such as a decision model whose gold fields are all unasked `None`). Calculated as:

```
overall_score = sum(field_score * field_weight) / sum(field_weights)
```

Fields with `clip_under_threshold=True` contribute 0.0 if they score below their threshold, rather than their partial similarity. On a `StructuredModel` declared in Python that is the default, except on dict and plain-model fields. JSON Schema and the zero-config path have their own defaults ([JSON Schema](README.md#extension-reference), [zero-config](../../API-Reference/auto.md#inference)). A list field follows the [Score](../../Advanced/classification-logic.md#list-contract) rule of the list contract instead.

A field absent on both sides scores `1.0` and carries its full weight: a value the model correctly left blank is a value it got right. On a schema where most fields are usually empty this makes `overall_score` behave more like accuracy than like a hit rate. See [Sparse Objects](../../Getting-Started/thresholds-and-metrics.md#sparse-objects) for which metric answers which question.

### `field_scores` (dict)

Maps each field name to its similarity score (0.0 to 1.0). For nested objects, the value is the weighted average of the sub-fields, clipped to 0.0 when it falls below the field's threshold. For lists, it is the sum of the Hungarian pair scores divided by the longer list's length ([Score](../../Advanced/classification-logic.md#list-contract)): the [Transaction example](../../Advanced/hungarian-matching.md#step-4-list-score) scores (0.667 + 0.5 + 0.0) / 3 = 0.3889.

---

## Confusion Matrix

When you pass `include_confusion_matrix=True`, the result gains a `confusion_matrix` key with detailed classification counts.

```python
result = ground_truth.compare_with(prediction, include_confusion_matrix=True)
cm = result['confusion_matrix']
```

### Classification Categories

Stickler uses five categories -- not the standard four. The False Positive category is split into two subcategories to distinguish between fundamentally different error types:

| Category | Abbreviation | When It Applies |
|----------|--------------|-----------------|
| True Positive | TP | Ground truth has a value, prediction has a value, and they match (similarity >= threshold). |
| False Alarm | FA | Ground truth is null/empty, but prediction has a value. The model hallucinated a field. |
| False Discovery | FD | Both ground truth and prediction have values, but they do not match (similarity < threshold). The model found the field but got the value wrong. |
| False Negative | FN | Ground truth has a value, but prediction is null/empty. The model missed the field entirely. |
| True Negative | TN | Both ground truth and prediction are null/empty. Correctly identified absence. |

False Positive (FP) is computed as the sum of FA and FD:

```
FP = FA + FD
```

The distinction between FA and FD is important for debugging:

- **FA (False Alarm)** points to hallucination problems -- the model is producing values where none should exist.
- **FD (False Discovery)** points to accuracy problems -- the model found the right field but extracted the wrong value.

### Confusion Matrix Structure

The `confusion_matrix` object has four keys:

- **`overall`** -- Metrics for this node's direct children. Where the field is a list, those children are item pairings rather than leaves.
- **`fields`** -- Field-by-field breakdown, with nested structure for objects and lists.
- **`non_matches`** -- Always `[]`, a placeholder, also in evaluator-format output. With `document_non_matches=True` the records are in the result's top-level `non_matches`.
- **`aggregate`** -- Leaf classifications summed recursively below this node. See [`overall` vs `aggregate`](#overall-vs-aggregate).

### `overall` vs `aggregate`

Every node in `confusion_matrix` has two counts. `overall` classifies the node's direct children: each field, and each list element. `aggregate` sums the leaf classifications below the node.

In a `List[StructuredModel]`, only accepted (TP) items contribute leaves to `aggregate`. An item below the element class's `match_threshold`, or one with no partner, shows only on `overall`. If no item in a list was accepted, that list's `aggregate` repeats its `overall`, so it counts items, not leaves. A single nested `StructuredModel` field is never gated: its leaves are always in `aggregate`. To get leaf detail for a marginal list item, lower `match_threshold`.

#### Worked examples

On a document with header fields beside a list, the root `overall` counts the root's own fields, mixing header leaves and item pairings in one number. Read the list field's own `overall` for an item count:

```python
class Doc(StructuredModel):
    invoice_id: str = ComparableField(...)
    vendor: str = ComparableField(...)
    date: str = ComparableField(...)
    lines: List[Line] = ComparableField(...)      # Line has 6 leaves
```

Five items, everything correct:

```
cm['overall']                    tp=8     3 header leaves + 5 item pairings
cm['fields']['lines']['overall'] tp=5     the item count
```

Drop the header fields so `cm['overall']` at the root is the list's own count. Five line items of six fields each, one field of one item wrong. That item scores 5/6, clears a 0.7 `match_threshold`, and is accepted:

```
overall_score   0.9667

cm['overall']     tp=5   fd=0   P=1.0000  R=1.0000  F1=1.0000
cm['aggregate']   tp=29  fd=1   P=0.9667  R=1.0000  F1=0.9831
```

`overall` reports five accepted items and no spurious matches; `aggregate` shows the one wrong leaf out of 30.

!!! note "`EvalResult.precision` comes from the root `overall`"

    `EvalResult.precision`, `.recall`, `.f1`, and `.accuracy` from `stickler.evaluate()` read `cm['overall']['derived']` at the root, so they classify the root's direct children. Every other example on this page calls `compare_with()`, which returns a plain `dict`. For the five-item, one-wrong-leaf example above:

    ```python
    import stickler

    result = stickler.evaluate(ground_truth, prediction)

    result.precision                                                 # 1.0
    result.overall_score                                             # 0.9667
    result.aggregate.precision                                       # 0.9667, per leaf
    ```

#### Which node answers which question

| Question | Node |
|---|---|
| Were the objects comparable, and how many were spurious? | that list field's own `overall`, e.g. `cm['fields']['lines']['overall']` -- not the root's, which also counts the root's own fields |
| Among comparable objects, which leaves landed? | that same field's `aggregate`, e.g. `cm['fields']['lines']['aggregate']` |
| How many list items did the model find? | the list field's `overall` again, `cm['fields']['lines']['overall']` |
| Did anything at all fail? | both `overall` and `aggregate`, on whichever node you are reading, see below |

#### Getting leaf detail for a marginal list item

Lowering `match_threshold` on the element class lets a marginal **list item** qualify as comparable so its leaves appear in `aggregate` (it has no effect on a single nested `StructuredModel` field, whose leaves are always reported and whose `overall` verdict comes from the field's own `threshold`). On two items of six fields where one item has two wrong fields (4/6):

```
match_threshold   comparable?   overall            aggregate
0.70              no            tp=1 fd=1          tp=6  fd=0
0.66              yes           tp=2 fd=0          tp=10 fd=2
```

At `0.66`, the marginal item qualifies as comparable and its six leaves join the first item's in `aggregate`.

#### Asking whether anything failed

Because the two nodes scope different things, a complete "did anything fail" check reads both:

```python
clean = (
    cm['aggregate']['fp'] + cm['aggregate']['fn'] == 0
    and cm['overall']['fp'] + cm['overall']['fn'] == 0
)
```

Sum `fp` rather than `fa + fd`, since `FP = FA + FD` by construction and `fp` cannot go stale if a class is ever added. Both nodes carry `fa` for different kinds of invention: a leaf invented inside a paired item (`total=None` vs `total="INVENTED"`) rolls into `aggregate` while `overall` stays clean, whereas an item invented wholesale is `fa` on `overall`.

#### When a list's items are all rejected {: #aggregate-counts-objects-for-an-all-rejected-list }

When no item in a `List[StructuredModel]` is accepted, the list node has no child field entries, so its `aggregate` repeats its `overall` and counts object rows rather than leaves. This propagates upward: even with correct header fields beside the list, the list contributes object rows to the root's `aggregate`.

The unit cannot be derived from the confusion matrix, because the matrix does not record which fields are `List[StructuredModel]`: a list of primitives with one wrong element and an object list whose only item was rejected both have `fields == {}` with non-zero `aggregate` counts. Supply the object-list field names from your model, and treat `overall['tp'] == 0` as meaning every item was rejected:

```python
result = ground_truth.compare_with(prediction, include_confusion_matrix=True)
cm = result['confusion_matrix']

OBJECT_LISTS = {'lines'}

print(f"Total F1: {cm['aggregate']['derived']['cm_f1']:.3f}")

for section, data in cm['fields'].items():
    if 'aggregate' in data:
        f1 = data['aggregate']['derived']['cm_f1']
        errors = data['aggregate']['fp'] + data['aggregate']['fn']
        counts_objects = section in OBJECT_LISTS and data['overall']['tp'] == 0
        unit = 'object rows' if counts_objects else 'leaves'
        print(f"  {section}: F1={f1:.3f}, Errors={errors} ({unit})")
```

---

## Derived Metrics

When the confusion matrix is included, each node automatically contains a `derived` object with four computed metrics:

### Precision

```
Precision = TP / (TP + FP)
```

Of all the values the model predicted, what fraction were correct? High precision means few false alarms and false discoveries.

### Recall

```
Recall = TP / (TP + FN)
```

Of all the values that should have been found, what fraction did the model find correctly? High recall means few missed fields.

Note: When `recall_with_fd=True` is passed to `compare_with()`, the formula changes to `TP / (TP + FN + FD)`, penalizing incorrect values in addition to missing ones.

Under the default (`recall_with_fd=False`), be aware that a pair *becoming* an FD moves recall in opposite directions depending on what it was before: a TP that becomes an FD lowers recall, while an FN that becomes an FD **raises** it. See [Two moves that push recall in opposite directions](../../Getting-Started/thresholds-and-metrics.md#two-moves-that-push-recall-in-opposite-directions) before comparing recall across releases or threshold changes.

### F1 Score

```
F1 = 2 * (Precision * Recall) / (Precision + Recall)
```

The harmonic mean of precision and recall. This is typically the single best metric for overall extraction quality.

### Accuracy

```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

Overall correctness, including correct identification of absent fields.

### Accessing Derived Metrics

From `stickler.evaluate()`:

```python
result = stickler.evaluate(ground_truth, prediction)

print(result.f1)                       # overall
print(result.aggregate.f1)             # aggregate
print(result["line_items.price"].f1)   # one field
```

From `compare_with()`:

```python
result = ground_truth.compare_with(prediction, include_confusion_matrix=True)

# Aggregate derived metrics
overall = result['confusion_matrix']['aggregate']['derived']
print(f"Precision: {overall['cm_precision']:.3f}")
print(f"Recall:    {overall['cm_recall']:.3f}")
print(f"F1:        {overall['cm_f1']:.3f}")
print(f"Accuracy:  {overall['cm_accuracy']:.3f}")

# Field-level derived metrics
for field_name, field_data in result['confusion_matrix']['fields'].items():
    if 'aggregate' in field_data and 'derived' in field_data['aggregate']:
        f1 = field_data['aggregate']['derived']['cm_f1']
        print(f"  {field_name}: F1 = {f1:.3f}")
```

For dataset-level weighted aggregation across many documents (`weighted_overall_score` and `mean_score`), see [Bulk Evaluation](bulk-evaluation.md#weighted-overall-score).

---

## Non-Match Analysis

From `stickler.evaluate()`, start with `result.failures`: typed rows with the same keys for every failure. This section covers the `compare_with()` records, which `result.non_matches` also returns.

When you pass `document_non_matches=True`, the result includes a `non_matches` list containing detailed information about every field that failed to match. This is the primary tool for debugging extraction errors.

```python
result = ground_truth.compare_with(prediction, document_non_matches=True)
```

### Non-Match Entry Structure

Which keys an entry has depends on the field and the non-match type:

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

A list item that matches overall but has a sub-field below its threshold produces a record at the sub-field (`"products[0].name"`), not at the item. That record has `reason` (currently always `"field mismatch"`) and `similarity_score`, with no `similarity` and no `details`.

### Non-Match Types

- **`false_discovery`** -- Both values exist but the similarity is below threshold. The most common type; indicates the model found something but got the value wrong.
- **`false_alarm`** -- The prediction has a value but the ground truth is null. Indicates hallucination.
- **`false_negative`** -- The ground truth has a value but the prediction is null. Indicates the model missed the field.

### Debugging with Non-Matches

```python
result = ground_truth.compare_with(prediction, document_non_matches=True)

non_matches = result.get('non_matches', [])

# Group by type
false_discoveries = [nm for nm in non_matches if nm['non_match_type'] == 'false_discovery']
false_alarms = [nm for nm in non_matches if nm['non_match_type'] == 'false_alarm']
false_negatives = [nm for nm in non_matches if nm['non_match_type'] == 'false_negative']

print(f"False Discoveries: {len(false_discoveries)} (wrong values)")
print(f"False Alarms:      {len(false_alarms)} (hallucinated fields)")
print(f"False Negatives:   {len(false_negatives)} (missed fields)")

# Inspect the worst false discoveries
for nm in sorted(false_discoveries, key=lambda x: x['similarity_score']):
    reason = nm.get('details', {}).get('reason') or nm.get('reason')
    print(f"  {nm['field_path']}: "
          f"expected={nm['ground_truth_value']!r}, "
          f"got={nm['prediction_value']!r}, "
          f"similarity={nm['similarity_score']:.3f}, "
          f"reason={reason}")
```

For list fields (e.g., products, line items), non-match entries can be at the object level. The `ground_truth_value` and `prediction_value` will be dictionaries representing the full object, allowing you to inspect which specific sub-fields caused the mismatch.

---

## Field Comparisons

`stickler.evaluate()` always includes these as typed rows in `result.field_comparisons`, with `schema_path` added.

When you pass `document_field_comparisons=True`, the result includes a `field_comparisons` list documenting every individual field comparison -- both matches and non-matches. For a list there is one row per element of a primitive, dict or plain-model list, one row per leaf of a TP `StructuredModel` item, and one object row per FD, FN or FA item ([Reports](../../Advanced/classification-logic.md#list-contract)). Inside a list item, a nested list or object gets one row instead of being expanded, a [known gap](../../Advanced/classification-logic.md#list-contract).

```python
result = ground_truth.compare_with(prediction, document_field_comparisons=True)

for fc in result['field_comparisons']:
    status = "MATCH" if fc['match'] else "MISS"
    print(f"  [{status}] {fc['expected_key']}: {fc['score']:.3f} ({fc['reason']})")
```

Each entry contains:

| Field | Type | Description |
|-------|------|-------------|
| `expected_key` | string | Field path in ground truth. |
| `expected_value` | any | The ground truth value. |
| `actual_key` | string | Field path in prediction (may differ for list items due to Hungarian matching). |
| `actual_value` | any | The predicted value. |
| `match` | bool | Whether the row's own classification is TP or TN: a value or object row met its threshold, except a top-level or nested-model pair that cannot be compared, which is `false` whatever the threshold; a list row had every element paired as a TP ([Reports](../../Advanced/classification-logic.md#list-contract)). |
| `score` | float | Raw similarity score. Inside a list item it is the clipped score, a [known gap](../../Advanced/classification-logic.md#list-contract). |
| `weighted_score` | float | For a value row, the clipped score multiplied by the field's weight. A list element row ignores the list field's weight: a primitive element row carries its raw, unclipped similarity, an object row carries its score, and a leaf of a TP item uses the leaf's own weight. |
| `reason` | string | Human-readable explanation. |

This is useful for comprehensive auditing of all comparisons, not just failures.
