---
title: Hungarian Matching
---

# Hungarian Matching

When Stickler compares `List[StructuredModel]` fields, it uses the Hungarian algorithm to find the optimal one-to-one pairing between ground-truth (GT) and prediction (Pred) elements. This page walks through the algorithm and a concrete example.

## Overview

The algorithm has four phases:

1. **Pairwise similarity** -- Compute a similarity score for every GT/Pred combination.
2. **Exclusion** -- Remove every pair that a `required_match` field vetoes. A no-op when no field sets it.
3. **Optimal assignment** -- Use the Hungarian algorithm to find the pairing that maximizes total similarity among the allowed pairs.
4. **Threshold-gated classification** -- Classify each pair as TP or FD based on `match_threshold`, then handle unmatched items.

## Algorithm Steps

### 1. Pairwise Similarity

For each (GT[i], Pred[j]) pair, Stickler calls `GT[i].compare(Pred[j])` to obtain a raw weighted similarity score. Fields absent on both sides are excluded because a true negative is not match evidence. If every field is absent, the score is `1.0`. The result is an N x M cost matrix.

### 2. Exclusion

A pair is excluded when a field marked `required_match` is null on one side only, or scores below its threshold, on either object's class. The assignment then keeps as many allowed pairs as it can, even at lower similarity. See `required_match` in [Evaluation](../Guides/Evaluation/README.md).

### 3. Hungarian Assignment

The Hungarian algorithm solves the assignment problem in O(n^3) time, producing a one-to-one mapping that maximizes total similarity over the allowed pairs. When lists differ in length, or pairs were excluded, some items remain unmatched. When two pairings have the same total, the one with more pairs meeting the element class's `match_threshold` wins, then the one where those pairs are more similar.

### 4. Threshold-Gated Classification

Each matched pair is classified using `StructuredModel.match_threshold`, with `>=` as described in [Meeting a Threshold](../Getting-Started/thresholds-and-metrics.md#meeting-a-threshold):

| Condition | Classification | Nested analysis? |
|-----------|---------------|-----------------|
| similarity >= match_threshold | **TP** | Yes -- recurse into fields |
| similarity < match_threshold | **FD** | No -- treated as atomic |
| GT item unmatched | **FN** | No |
| Pred item unmatched | **FA** | No |

The threshold splits matched pairs into TP and FD; it does not un-match them.
A pair the algorithm assigned is a match, so **similarity magnitude never
changes the classification** -- a pair at similarity `0.0` is still an assigned
pair and is therefore FD, not FN + FA. Only items with no partner at all
become FN or FA. An excluded pair is never assigned, so an item left with no
allowed partner is an FN or an FA, never an FD. Both items of an excluded pair
can still be paired with someone else. This holds identically for a one-item list and a hundred-item
one; see `tests/common/algorithms/test_hungarian_path_parity.py`.

`HungarianMatcher.calculate_metrics` returns these same four counts if you call
it directly (matching the contract in
`tests/common/algorithms/test_hungarian_fd_contract.py`). Its `recall` key,
however, follows the `recall_with_fd=True` row of the table below rather than
the default, so do not recompute it from the `fn` in the same dict.

### FD and recall

Whether an FD counts against recall is a separate decision, controlled by
`recall_with_fd` (see
[Understanding Results](../Guides/Evaluation/understanding-results.md)).

This is worth understanding before comparing recall across versions or
thresholds, because **the default excludes FD from the recall denominator**:

| `recall_with_fd` | recall | effect |
|---|---|---|
| `False` (default) | `TP / (TP + FN)` | an FD is invisible to recall |
| `True` | `TP / (TP + FN + FD)` | an FD counts as a miss |

A wrong-but-paired prediction is an FD, not an FN, so under the default it is
absent from the recall denominator entirely. The effect shows up when a
document mixes right and wrong fields: three single-item list fields with one
wholly wrong scores recall `0.667` if that field is FN + FA, but `1.000` if it
is an FD, because the FD leaves both numerator and denominator untouched.
Precision is unaffected either way, since FD is part of FP.

Two different moves are easy to conflate here, and they push recall in
opposite directions:

| move | numerator | denominator | default recall |
|---|---|---|---|
| TP → FD (raise `match_threshold`) | `-1` | `-1` | falls, or stays equal |
| FN → FD (reclassify unmatched as below-threshold pair) | unchanged | `-1` | **rises** |

Raising `match_threshold` moves pairs from TP to FD, which lowers both default
recall and precision. The move that *raises* default recall is reclassifying an
unmatched item (FN) as a matched-but-below-threshold pair (FD), because that
drops a denominator term while leaving the numerator alone.

Either way an FD is invisible to default recall, which is the reason to set
`recall_with_fd=True` if you track recall over time.

## Concrete Example: Transaction Matching

### Model Definition

```python
class Transaction(StructuredModel):
    transaction_id: str = ComparableField(
        comparator=ExactComparator(), threshold=1.0, weight=3.0
    )
    description: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.7, weight=2.0
    )
    amount: float = ComparableField(
        comparator=NumericComparator(), threshold=0.9, weight=1.0
    )

    match_threshold = 0.8  # Controls Hungarian recursion gating

class Account(StructuredModel):
    account_id: str = ComparableField(
        comparator=ExactComparator(), threshold=1.0, weight=2.0
    )
    transactions: List[Transaction] = ComparableField(weight=3.0)
```

### Test Data

**Ground Truth:**

| Index | transaction_id | description | amount |
|-------|---------------|-------------|--------|
| 0 | TXN-001 | Coffee shop payment | 4.95 |
| 1 | TXN-002 | Grocery store | 127.43 |
| 2 | TXN-003 | Gas station | 45.67 |

**Prediction:**

| Index | transaction_id | description | amount |
|-------|---------------|-------------|--------|
| 0 | TXN-001 | Coffee shop | 4.95 |
| 1 | TXN-002 | Online purchase | 89.99 |
| 2 | TXN-004 | Restaurant | 23.45 |

### Step 1: Pairwise Similarity

| GT | Pred | Similarity | >= 0.8? |
|----|------|-----------|---------|
| GT[0] | Pred[0] | 0.860 | Yes |
| GT[0] | Pred[1] | 0.070 | No |
| GT[0] | Pred[2] | 0.088 | No |
| GT[1] | Pred[0] | 0.103 | No |
| GT[1] | Pred[1] | 0.544 | No |
| GT[1] | Pred[2] | 0.051 | No |
| GT[2] | Pred[0] | 0.030 | No |
| GT[2] | Pred[1] | 0.022 | No |
| GT[2] | Pred[2] | 0.091 | No |

### Step 2: Optimal Assignment

The Hungarian algorithm produces:

- GT[0] -> Pred[0]: 0.860
- GT[1] -> Pred[1]: 0.544
- GT[2] -> Pred[2]: 0.091

### Step 3: Classification

| Pair | Similarity | vs. threshold (0.8) | Classification | Nested analysis |
|------|-----------|---------------------|---------------|----------------|
| GT[0] -> Pred[0] | 0.860 | Above | **TP** | Yes |
| GT[1] -> Pred[1] | 0.544 | Below | **FD** | No |
| GT[2] -> Pred[2] | 0.091 | Below | **FD** | No |

**Result:** TP=1, FD=2, FN=0, FA=0

Because the lists are equal length, every element gets paired. Only the TP pair (GT[0] -> Pred[0]) receives field-level analysis; the FD pairs are treated as atomic mismatches.

### Step 4: List Score

The list's score is the sum of the pair scores over the longer list's length ([Score](classification-logic.md#list-contract)). For `List[StructuredModel]` a pair's score is `GT[i].compare_with(Pred[j])["overall_score"]`, which applies each field's threshold, so it can differ from the pairing similarity in Step 1:

| Pair | Pairing similarity | Pair score |
|------|-------------------|-----------|
| GT[0] -> Pred[0] | 0.860 | 0.667 (`description` 0.579 is below 0.7, so it contributes 0.0) |
| GT[1] -> Pred[1] | 0.544 | 0.500 |
| GT[2] -> Pred[2] | 0.091 | 0.000 |

`field_scores["transactions"]` = (0.667 + 0.5 + 0.0) / 3 = **0.3889**, and the account scores (2 x 1.0 + 3 x 0.3889) / 5 = 0.6333.

### Result Structure

```python
gt = Account(account_id="ACC-1", transactions=[
    Transaction(transaction_id="TXN-001", description="Coffee shop payment", amount=4.95),
    Transaction(transaction_id="TXN-002", description="Grocery store", amount=127.43),
    Transaction(transaction_id="TXN-003", description="Gas station", amount=45.67),
])
pred = Account(account_id="ACC-1", transactions=[
    Transaction(transaction_id="TXN-001", description="Coffee shop", amount=4.95),
    Transaction(transaction_id="TXN-002", description="Online purchase", amount=89.99),
    Transaction(transaction_id="TXN-004", description="Restaurant", amount=23.45),
])
result = stickler.evaluate(gt, pred)
for path in ("transactions", "transactions.transaction_id", "transactions.description", "transactions.amount"):
    counts = result[path].overall
    print(f"{path:28}", {k: getattr(counts, k) for k in ("tp", "fd", "fa", "fn")})
```

```text
transactions                 {'tp': 1, 'fd': 2, 'fa': 0, 'fn': 0}
transactions.transaction_id  {'tp': 1, 'fd': 0, 'fa': 0, 'fn': 0}
transactions.description     {'tp': 0, 'fd': 1, 'fa': 0, 'fn': 0}
transactions.amount          {'tp': 1, 'fd': 0, 'fa': 0, 'fn': 0}
```

The field counts come only from the TP pair (GT[0] -> Pred[0]). A TP pair can still hold a failing leaf: the pair cleared `match_threshold`, and its `description` (0.579) did not clear its own `threshold` of 0.7.

## Key Architectural Principles

### Threshold Source

The threshold for Hungarian classification comes from the element model's `match_threshold` class attribute (default 0.7). It is **not** taken from the `ComparableField` on the parent list field: `ComparableField(threshold=...)` on a `List[StructuredModel]` raises `ValueError` in Python, and `x-aws-stickler-threshold` on an array of models is ignored.

### Metric Separation

- **Object-level metrics** count whole objects (TP=1 means one matched object, not three matched fields).
- **Field-level metrics** count individual field comparisons within TP-matched objects only.

### Recursion Gating

```
IF object_similarity meets match_threshold:
    classification = TP
    recurse into nested field analysis
ELSE:
    classification = FD
    stop (treat as atomic)
```

### Equal vs. Unequal Length Lists

- **Equal length** -- Every element gets paired. Only TP and FD are possible.
- **Unequal length** -- Extra GT items become FN; extra Pred items become FA.
- **`None` elements** -- Left out before matching, so they are never paired or counted, and lengths are counted without them. See [`None` elements in a list](classification-logic.md#none-elements-in-a-list).

## See Also

- [Classification Logic](classification-logic.md) -- full definitions of TP, FD, FA, FN, TN
- [How Below-Threshold Pairs Are Classified](threshold-gated-evaluation.md) -- the recursive evaluation model in detail
