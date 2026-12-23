---
title: Thresholds and Metrics
---

# Thresholds and Metrics

This guide explains the four thresholds in Stickler, how they interact, and provides a glossary of confusion-matrix metrics with worked examples.

## The Four Thresholds

Stickler has four distinct thresholds that control different aspects of evaluation. Understanding what each one does—and which takes precedence—is essential for interpreting results correctly.

### 1. Comparator Threshold

**What it is:** The threshold built into a comparator instance.

```python
comparator = LevenshteinComparator(threshold=0.8)
```

**What it gates:** TP vs FD classification for every field that names this comparator and does not set a threshold of its own. It also drives `binary_compare()`, which returns `(1, 0)` for TP or `(0, 1)` for FP.

**When it applies:** Whenever the field itself is silent. A threshold is only meaningful beside the metric that produced the score (0.85 means one thing on edit distance and another on a semantic embedding), so a threshold you put on the comparator is read as a statement about the field.

A threshold on the field always wins. And only a threshold you *named* is adopted: a comparator's own default is not, because those defaults were never chosen as classification cutoffs. `LevenshteinComparator(threshold=0.8)` gives the field 0.8; a bare `LevenshteinComparator()` leaves it at a `ComparableField` field's default of 0.5, not the comparator's 0.7. A JSON Schema property that names a comparator keeps its type's default threshold instead; see [Dynamic Model Creation](../Advanced/dynamic-models.md).

An adopted comparator threshold must be a [valid threshold](#valid-threshold-values), as the field's own must.

### 2. Field Threshold

**What it is:** The threshold set on a `ComparableField`.

```python
class Invoice(StructuredModel):
    vendor_name: str = ComparableField(
        comparator=LevenshteinComparator(),
        threshold=0.85,  # <-- Field threshold
    )
```

**What it gates:**

- **TP vs FD classification:** If `similarity >= threshold` (see [Meeting a Threshold](#meeting-a-threshold)), the field is a True Positive. Otherwise, it's a False Discovery.
- **Score clipping:** When `clip_under_threshold=True` (the default, except on dict and plain-model fields and `List[StructuredModel]`), scores below the threshold are zeroed out in the weighted average. A list field follows the [Score](../Advanced/classification-logic.md#list-contract) rule of the list contract instead.
- **Object pairing:** When the field sets `required_match=True`, a value that is null on one side only, or a score that does not meet the threshold, vetoes the object pair itself inside a `List[StructuredModel]` field, however well the other fields agree. A vetoed pair is never paired, and the assignment pairs as many of the remaining pairs as it can. See [`required_match`](../Guides/Evaluation/README.md#comparablefield-parameters) and [Hungarian Matching](../Advanced/hungarian-matching.md).

**Default:** `0.5`

**Valid values:** a number from 0.0 to 1.0. See [Valid Threshold Values](#valid-threshold-values).

### 3. Model Match Threshold

**What it is:** A class-level attribute on a `StructuredModel`.

```python
class LineItem(StructuredModel):
    match_threshold = 0.8  # <-- Model match threshold

    sku: str = ComparableField(comparator=ExactComparator())
    description: str = ComparableField(threshold=0.7)
```

**What it gates:**

- **Hungarian matching classification:** When comparing `List[StructuredModel]`, the Hungarian algorithm pairs ground-truth and prediction objects. Each pair's overall similarity is compared against `match_threshold` to classify as TP or FD.
- **Recursive evaluation:** Only pairs meeting the threshold get field-by-field breakdown. Below-threshold pairs are treated as atomic FD.
- **Bare-annotated fields:** A field declared without `ComparableField` (`name: str`) takes `match_threshold` as its field threshold, unless it holds a `StructuredModel` ([precedence](#precedence-in-one-line)).

**Default:** `0.7`

**Valid values:** a number from 0.0 to 1.0, checked when the class is defined. `None` is not checked and does not read as unset: the class keeps it, and a comparison that reads it, such as of a list of the class, a bare-annotated field or `evaluate()`, raises `TypeError`. Leave `match_threshold` out instead. See [Valid Threshold Values](#valid-threshold-values).

### 4. Runtime Match Threshold

**What it is:** The `match_threshold` parameter passed to `evaluate()` or `eval_for()`.

```python
result = stickler.evaluate(gt, pred, match_threshold=0.8)

# Or compile a reusable EvalSpec
spec = stickler.eval_for(Invoice, match_threshold=0.8)
```

**What it gates:** The document-level `EvalResult.matched` verdict (`overall_score >= match_threshold`). On a `StructuredModel` class that is all it does: field thresholds, list element pairing and every score keep their class values. On a plain pydantic class (the zero-config path) it also decides TP vs FD for `List[Model]` and `List[dict]` elements at every nesting level, and sets the field threshold of nested plain-model and `dict` fields. A `List[StructuredModel]` field keeps the element class's `match_threshold`, and a primitive list keeps the threshold inferred from its element type and field name (`0.7` for `tags: List[str]`, `0.6` for `notes: List[str]`). It never changes a similarity score or `overall_score`.

**Default:** the class's `match_threshold` on a `StructuredModel`, else `0.7`

**Valid values:** a number from 0.0 to 1.0. This value is outside the rule in [Valid Threshold Values](#valid-threshold-values). For a `StructuredModel` it is not checked, so pass one in range. For a plain pydantic model, a number in range of any real type, including a `Decimal`, a `Fraction` or a numpy number, is converted with `float()`, and `True` and `False` count as 1.0 and 0.0. A string, a numpy boolean, NaN, infinity or a number outside 0.0 to 1.0 raises `ValueError: match_threshold must be a number between 0.0 and 1.0`.

## Threshold Precedence

When multiple thresholds could apply, here's which one wins:

| Situation | Which threshold applies |
|-----------|------------------------|
| **Primitive field comparison** (str, int, float, and date, datetime, time, timedelta, Decimal, UUID, Enum) | Field threshold (`ComparableField(threshold=...)`), else a threshold named on the comparator |
| **Nested object comparison** | Recurses into fields; each field uses its own field threshold |
| **List element pairing** (`List[StructuredModel]`) | The element class's `match_threshold`; a runtime value does not override it |
| **List element pairing** (zero-config `List[BaseModel]` and `List[dict]`) | Runtime match threshold if provided, else `0.7` |
| **List element pairing** (primitive, dict, plain-model lists on a `StructuredModel`) | Field threshold, else a threshold named on the comparator, else `0.5` with `ComparableField()` or the class `match_threshold` without it ([Bar](../Advanced/classification-logic.md#list-contract)) |
| **Score clipping** | Field threshold (when `clip_under_threshold=True`); lists follow the [Score](../Advanced/classification-logic.md#list-contract) rule |
| **Binary classification (TP/FD)** for primitives | Field threshold |
| **Binary classification (TP/FD)** for list pairs | The list element pairing bar above |
| **Document `matched` verdict** | Runtime match threshold if provided, else the class's `match_threshold` on a `StructuredModel`, else `0.7` |

### Key Rules

1. **Field threshold** controls primitive-level TP/FD classification and score clipping.
2. **Match threshold** on the element class controls object-level TP/FD classification for `List[StructuredModel]` matching. Other lists use the pairing bars in the table above.
3. **Runtime match threshold** sets the `matched` verdict. On a `StructuredModel` it reaches nothing else. On the zero-config path it also sets the `List[Model]` and `List[dict]` pairing bar and the threshold of nested plain-model and `dict` fields, but a `List[StructuredModel]` field still pairs at the element class's own `match_threshold`.
4. **Comparator threshold** fills in for the field threshold when the field does not set one. A threshold on the field always wins, and a comparator's own default is never adopted.

### Example: All Four in Action

```python
from typing import List

import stickler
from stickler import StructuredModel, ComparableField, LevenshteinComparator

class Product(StructuredModel):
    match_threshold = 0.75  # (3) Model match threshold

    name: str = ComparableField(
        comparator=LevenshteinComparator(threshold=0.5),  # (1) Comparator threshold
        threshold=0.8,  # (2) Field threshold - wins over (1)
    )

class Order(StructuredModel):
    products: List[Product] = ComparableField(weight=2.0)

gt_order = Order(products=[Product(name="Wireless Mouse")])
pred_order = Order(products=[Product(name="Wireless Mice")])  # similarity 0.786

# (4) Runtime match threshold - gates result.matched only
result = stickler.evaluate(gt_order, pred_order, match_threshold=0.8)
```

In this example:

- `name` (0.786) is compared against **0.8** (field threshold): FD
- The Product pair (0.786) is compared against **0.75** (`Product.match_threshold`): TP. The runtime 0.8 does not replace it.
- `result.matched` is `overall_score >= 0.8` (runtime threshold). `overall_score` is `0.0`, because `name` is clipped below its 0.8, so `matched` is `False`.
- The comparator's **0.5** is overridden by the field's **0.8**. Drop `threshold=0.8` from the field and the comparator's 0.5 governs instead.

### Precedence, in one line

Field threshold, then a threshold named on the comparator, then a default that depends on how the field is declared:

| Declaration on a `StructuredModel` | Default threshold |
|---|---|
| `name: str = ComparableField()` | 0.5 |
| `name: str` (bare annotation, including `int`, `List[str]`, `dict` and a plain pydantic `BaseModel`) | the class `match_threshold` (0.7 unless set) |
| `addr: Address` (bare `StructuredModel`) | 0.9 |
| `addrs: List[Address]` (bare list of `StructuredModel`) | none: each element pair is classified against `Address.match_threshold` (0.7 unless set), as in [list element pairing](#threshold-precedence) |

Bare `dict`, list-of-dict, plain `BaseModel` and list-of-plain-model fields are scored by ANLS* and do not zero low scores (`clip_under_threshold=False`): at a raw 0.6 they score 0.6 but still count as a false discovery against the 0.7 threshold. A bare `addr: Address` does clip: at 0.875 it scores 0.0 and is a false discovery, while the same pair in `addrs: List[Address]` is a TP scoring 0.875. A bare `List[Address]` does not zero an FD item either (`clip_under_threshold=False`), unless declared with `ComparableField(clip_under_threshold=True)`.

A bare `int` or `float` field is compared as text by `LevenshteinComparator`, not as a number. For a `float`, `inf` against `-inf` scores 0.75 and `1000` against `-1000` scores 0.857, and both clear the 0.7 default threshold; a bare `int` pair of `1000` and `-1000` scores 0.8. Declare `ComparableField(comparator=NumericComparator())` to compare numbers as numbers.

On the zero-config path, `stickler.evaluate` infers a threshold per field; `result.explain()` shows each one. For JSON Schema and Stickler config defaults, see [Dynamic Model Creation](../Advanced/dynamic-models.md).

A comparator's *default* threshold is not part of that chain. `LevenshteinComparator()` does not contribute its 0.7, because those defaults were chosen for `binary_compare()` and were never audited as classification cutoffs. `DateComparator` is the clearest case: it defaults to `1.0` while awarding `0.7` partial credit for a match with no year, so adopting its default would clip its own feature to zero.

## Valid Threshold Values

A threshold is a number from 0.0 to 1.0, inclusive: the minimum similarity score for a match. An `int` or `float` is used as given, and a `Decimal`, `Fraction`, numpy number or 0-d numpy array is converted with `float()`. Booleans (numpy's too), strings, NaN and infinity are not valid. The rule applies to the threshold the field ends up with, whether you set it on the field or the field adopts it from the comparator, and to `match_threshold`, on the class, the Stickler config and the JSON Schema:

| Path | Field threshold | Adopted comparator threshold | Match threshold |
|---|---|---|---|
| Python | `ComparableField(threshold=...)`, also inside `Annotated[...]` | `LevenshteinComparator(threshold=...)` | `match_threshold = ...` |
| Stickler config | `"threshold"` | `"comparator_config": {"threshold": ...}` | `"match_threshold"` |
| JSON Schema | `"x-aws-stickler-threshold"` | `"x-aws-stickler-comparator-config": {"threshold": ...}` | `"x-aws-stickler-match-threshold"` |

Anything else, such as `85`, `1.5`, `-1`, `"0.9"`, `true`, NaN or infinity, raises `ValueError` when the class is defined or the config or schema is loaded. On the Python path `None` is not checked: `ComparableField(threshold=None)` reads as unset, and a class `match_threshold = None` loads, then raises `TypeError` where it is read (see [Model Match Threshold](#3-model-match-threshold)). Each path gives the same message, quoting the value as you wrote it. It names the model, the field, why the value fails, and the fix, and on the Python path where it was set (for a class `match_threshold` under a base class that overrides `__init_subclass__`, the line of that override):

```text
ValueError: Invalid threshold for field 'vendor' of model 'Invoice': ComparableField sets no threshold, so the field adopts its comparator's: LevenshteinComparator(threshold=85). A threshold is the minimum similarity score for a match, from 0.0 to 1.0. 85 is above 1.0, so even identical values would not match. If 85 is a percentage, write LevenshteinComparator(threshold=0.85), or ComparableField(threshold=0.85), which wins over the comparator's. (Set at invoice_models.py:6.)
```

A comparator threshold the field does not adopt is not checked: when the field sets its own, the comparator's is not read, and on a `List[StructuredModel]` field (an array of objects in a schema) it is never used, since its items are matched up using `match_threshold`, so it warns instead. On the Python path the warning needs an annotation that is already a list when the class is defined, written out (`items: List[Item] = ComparableField(...)`) or through an assigned alias (`ItemList = List[Item]`): inside `Annotated[...]`, through a `type` alias, or as a string, which includes every annotation under `from __future__ import annotations`, the field loads with no warning. A field threshold on a list of models that breaks the rule raises, and the message says to remove it and use `match_threshold`. A comparator's constructor never checks its threshold, since a custom comparator may use `threshold` for something else, and the comparator keeps the value you passed. The runtime `match_threshold` of `evaluate()` and `eval_for()` is outside this rule; see [Runtime Match Threshold](#4-runtime-match-threshold).

A field whose type is defined further down the module is checked when the class is defined, before that type exists, so stickler reads the field as adopting its comparator's threshold. Only a list of models does not, so there, and on a bare name for a list of models (`items: "ItemList"`, with `ItemList = List[Item]` below), an invalid comparator threshold raises, though the field would ignore it once resolved. When the annotation is visibly a list (`List["Item"]`), the message says to remove the comparator if the element is a model. An invalid field threshold on such a field, or on a bare name, gets a fix for each case: a list of models, and anything else. An `Annotated` field that names something defined further down, its type or a value in its `ComparableField(...)`, is not yet checked at class definition when its annotation is a string, as every annotation is under `from __future__ import annotations`: pydantic builds its `ComparableField` only on `model_rebuild()`, so an invalid threshold there loads.

## Meeting a Threshold

A score meets its threshold when it is at or above it, or less than `1e-10` under it. The allowance absorbs floating-point rounding: `0.7 + 0.1` is `0.7999999999999999`, which meets `0.8`, while `0.8 - 1e-9` does not. Field, list element and list pair classification, score clipping, recursion into a list pair, `EvalResult.matched`, `binary_compare()` and the [`required_match`](../Guides/Evaluation/README.md#comparablefield-parameters) veto all use this one test, `ThresholdHelper.is_above_threshold`, so wherever these docs write `similarity >= threshold` they mean it. `ANLSStarComparator`'s `leaf_threshold` and the bounding-box `iou_thresholds` are separate metrics and keep their exact comparison.

---

## Metrics Glossary

Stickler uses a five-category confusion matrix that splits False Positives into two meaningful subcategories.

### Base Categories

| Category | Abbr | Definition | Intuition |
|----------|------|------------|-----------|
| **True Positive** | TP | Both GT and Pred are non-null and match above threshold | Correct prediction |
| **True Negative** | TN | Both GT and Pred are null | Correctly absent |
| **False Negative** | FN | GT is non-null, Pred is null | Missing prediction |
| **False Alarm** | FA | GT is null, Pred is non-null | Spurious prediction |
| **False Discovery** | FD | Both non-null but similarity < threshold | Wrong prediction |

### The FP Split

Traditional confusion matrices have a single False Positive (FP) category. Stickler splits this into **FA** (False Alarm) and **FD** (False Discovery):

```
FP = FA + FD
```

**Why the split?** FA and FD represent different failure modes:

- **FA** (False Alarm): The model hallucinated a value where none should exist.
- **FD** (False Discovery): The model produced a value, but it was wrong.

These require different remediation strategies, so Stickler tracks them separately.

### Derived Metrics

| Metric | Formula | Meaning |
|--------|---------|---------|
| **Precision** | `TP / (TP + FA + FD)` | Of all predictions made, how many were correct? |
| **Recall** | `TP / (TP + FN)` | Of all ground-truth values, how many were found? |
| **F1 Score** | `2 × P × R / (P + R)` | Harmonic mean of precision and recall |
| **Accuracy** | `(TP + TN) / Total` | Overall correctness rate |

### The `recall_with_fd` Option

Standard recall only penalizes missing predictions (FN). But what if the model produces a value that's *wrong* (FD)? Should that count against recall?

**`recall_with_fd=True`** changes the recall formula:

```
Standard:      Recall = TP / (TP + FN)
With FD:       Recall = TP / (TP + FN + FD)
```

**When to use it:**

- **Use standard recall** when you want to measure coverage—did the model attempt to extract the field?
- **Use `recall_with_fd=True`** when wrong values are as bad as missing values for your use case.

```python
result = gt.compare_with(pred, recall_with_fd=True)
```

#### Two moves that push recall in opposite directions

Because the default excludes FD from the recall denominator, *becoming* an FD
affects recall differently depending on what the pair was before. These two are
easy to conflate, and they go opposite ways:

| move | numerator | denominator | default recall |
|---|---|---|---|
| TP → FD (you raised `match_threshold`) | `-1` | `-1` | falls, or stays equal |
| FN → FD (the pair got matched instead of missed) | unchanged | `-1` | **rises** |

A TP that becomes an FD loses a correct answer, so recall falls. An FN that
becomes an FD was never in the numerator to begin with, so removing it from the
denominator only makes the remaining hits look better.

The practical consequence: **raising `match_threshold` does not reliably lower
reported recall.** Checked exhaustively over `tp ∈ 1..4` and `fn ∈ 0..3`, a
TP → FD move raised recall in 0 cases, left it equal in 6, and lowered it in 34.
But an FN → FD move raises it. If you track recall across releases or across
threshold changes, set `recall_with_fd=True` so both moves count against you and
the number means one thing.

---

## The Zero-Threshold Trap

Setting a `threshold` or `match_threshold` to exactly `0.0` reports perfect
scores for wholly incorrect output. Stickler emits a `UserWarning` when it sees
one.

The threshold test is `>=`, so `0.0` is satisfied by **every** score, including
`0.0` itself. Every compared pair becomes a true positive:

```python
class Doc(StructuredModel):
    match_threshold = 0.0          # UserWarning
    name: str

gt   = Doc(name="Acme Corporation")
pred = Doc(name="totally wrong")

result = gt.compare_with(pred, include_confusion_matrix=True)
# precision 1.0, recall 1.0, f1 1.0 -- for an answer that is entirely wrong
```

Nothing errors and the numbers look ideal, which makes this the hardest
misconfiguration to notice.

**It is a cliff, not a slope.** `0.01` classifies correctly; only exactly `0.0`
misbehaves. This is one broken value rather than a "low thresholds are risky"
heuristic, which is why the warning fires only for `0.0`.

What is genuinely invariant at `0.0` is that **no compared pair can be a
false discovery**, since FD means "compared and scored below threshold" and
nothing scores below `0.0`. One kind of pair is still an FD at `0.0`, as at
every threshold: a pair the field cannot compare, such as a scalar against
a list or a dict, or two objects the field cannot score as one. The confusion
matrix counts one FD without applying the threshold. For a top-level or
nested-model field, the `field_comparisons` row reports `match: False` with
reason `not comparable`, except for empty or all-`None` lists, which follow
the separate unmatched-item reporting path.
Perfect precision and recall are *not* invariant either, and it is worth
knowing why, because it is easy to over-claim here. Unmatched items are not
subject to any threshold, so:

- 2 ground-truth objects against 3 predictions still yields an FA, giving
  precision `0.667`
- 2 against 1 still yields an FN, giving recall `0.5`

**`match_threshold = 0.0` warns on every model, list or not.** Besides pairing
list elements, it becomes the threshold of every bare-annotated field that does
not hold a `StructuredModel` ([precedence](#precedence-in-one-line)), so on a
model with no list every such field passes. That is why the `Doc` above reports precision, recall and F1 of
`1.0`, although `name` scores only `0.125`. A `ComparableField()` field keeps
its own `0.5` default, which `match_threshold` never reaches: declared that way,
the same pair is a false discovery with precision `0.0`. That is why the value
can look inert when probed with `ComparableField()` fields.

**Fix:** use a small positive value.

```python
match_threshold = 0.01    # accepts weak matches, still classifies correctly
```

The warning fires once per configured site, so a bulk run over many documents
does not emit one per document.

---

## Sparse Objects

Worth knowing if your objects are mostly empty most of the time.

!!! warning "Changes in 1.3.0"

    From 1.3.0, a field absent on both sides carries no weight in `overall_score`.
    The first comparison this would affect emits a `FutureWarning`. Before
    upgrading, re-check any threshold you apply to `overall_score`, `matched` or
    `weighted_overall_score`: in the ten-field example below, `overall_score` goes
    from `0.9` to `0.0` and `matched` becomes `False`. A perfect extraction still
    scores `1.0`, and `accuracy` still credits correct absence.

A field absent on **both** sides scores `1.0` and carries its full weight. That is
the right call on its own terms: a value the model correctly left blank is a value
it got right. But it means the fields carrying no information still vote, so on a
sparse object they can outvote the ones that do.

The practical effect is on `matched`, which is just `overall_score >=
match_threshold`. Ten optional fields, one populated on the page, prediction
returns nothing:

```python
result = stickler.evaluate(gt, pred)
# overall_score 0.9   matched True   <-- nine fields correctly left blank
# f1            0.0                  <-- nothing was actually found
```

So on sparse objects do not lean on `matched` alone. `recall` tells you whether
the values that exist were found, `precision` whether anything was invented, and
`f1` both. None of the three count correct absence, which is what you want here.

**Set weights higher on the fields you actually expect to be populated.** This is
the real fix and it is already in your hands. Same case as above, three fields
expected populated and seven rare, prediction still returns nothing:

| Weight on the expected-populated fields | `overall_score` | `matched` |
|---|---|---|
| 1.0 (default) | 0.700 | `True` |
| 2.0 | 0.538 | `False` |
| 3.0 | 0.438 | `False` |
| 5.0 | 0.318 | `False` |

Weighting by what you expect to see makes `overall_score` mean what you wanted it
to mean, and `matched` follows.

One related asymmetry: the object similarity used for list matching **excludes**
absent-on-both instead of crediting it, because a field blank on every candidate
gives the Hungarian cost matrix nothing to discriminate with. The same pair can
therefore score `0.0` through `compare()` and `0.9` through `evaluate()`. See
[Hungarian Matching](../Advanced/hungarian-matching.md).

---

## Worked Example

Let's trace through a complete evaluation to see how thresholds and metrics interact.

### Setup

```python
from typing import List, Optional
from stickler import StructuredModel, ComparableField, ExactComparator, LevenshteinComparator

class LineItem(StructuredModel):
    match_threshold = 0.7

    sku: str = ComparableField(comparator=ExactComparator(), threshold=1.0, weight=2.0)
    description: str = ComparableField(comparator=LevenshteinComparator(), threshold=0.6)

class Invoice(StructuredModel):
    invoice_id: str = ComparableField(comparator=ExactComparator(), threshold=1.0)
    vendor: str = ComparableField(comparator=LevenshteinComparator(), threshold=0.8)
    notes: Optional[str] = ComparableField(threshold=0.6, default=None)
    line_items: List[LineItem] = ComparableField(weight=2.0)
```

### Data

```python
gt = Invoice(
    invoice_id="INV-001",
    vendor="Acme Corporation",
    notes="Net 30",
    line_items=[
        LineItem(sku="SKU-A", description="Widget Alpha"),
        LineItem(sku="SKU-B", description="Widget Beta"),
        LineItem(sku="SKU-C", description="Widget Gamma"),
    ]
)

pred = Invoice(
    invoice_id="INV-001",           # Exact match
    vendor="Acme Corp",             # 0.5625 similarity (below 0.8 threshold)
    notes=None,                     # Missing
    line_items=[
        LineItem(sku="SKU-A", description="Widget Alpha"),  # Match
        LineItem(sku="SKU-B", description="Widget Bet"),    # SKU match, desc ~0.9
        LineItem(sku="SKU-X", description="New Item"),      # Pairs with SKU-C, far below threshold
    ]
)
```

### Field-by-Field Analysis

| Field | GT Value | Pred Value | Similarity | Threshold | Classification |
|-------|----------|------------|------------|-----------|----------------|
| `invoice_id` | "INV-001" | "INV-001" | 1.0 | 1.0 | **TP** |
| `vendor` | "Acme Corporation" | "Acme Corp" | 0.5625 | 0.8 | **FD** |
| `notes` | "Net 30" | null | — | 0.6 | **FN** |

### List Matching (line_items)

Hungarian algorithm pairs:

| GT Item | Pred Item | Overall Similarity | vs `match_threshold=0.7` | Result |
|---------|-----------|-------------------|--------------------------|--------|
| SKU-A, "Widget Alpha" | SKU-A, "Widget Alpha" | 1.0 | ≥ 0.7 | **TP** → recurse |
| SKU-B, "Widget Beta" | SKU-B, "Widget Bet" | ~0.97 | ≥ 0.7 | **TP** → recurse |
| SKU-C, "Widget Gamma" | SKU-X, "New Item" | 0.083 | < 0.7 | **FD** → atomic |

Both lists hold three items, so the Hungarian algorithm pairs every one of them and
no item is left over. **FN and FA are impossible for an equal-length list** with
no `None` elements, which are removed before pairing --
`SKU-C` does not go missing, it gets paired with the only prediction left, scores
`0.083`, and lands below `match_threshold` as a false discovery. Unmatched items
appear only when the two lists differ in length once `None` elements are removed.

Within each matched pair that *meets* the threshold, the fields (sku, description)
are evaluated and contribute to the aggregate counts. A below-threshold pair is
treated as atomic, with no field-level breakdown: it is one FD in `overall` and
adds no fields to `aggregate` -- see
[Threshold-Gated Evaluation](../Advanced/threshold-gated-evaluation.md).

### Aggregate Confusion Matrix

| Category | Count | Details |
|----------|-------|---------|
| TP | 5 | invoice_id + line_items fields from matched pairs |
| TN | 0 | — |
| FN | 1 | notes |
| FA | 0 | — |
| FD | 1 | vendor |

### Derived Metrics

```
Precision = TP / (TP + FA + FD) = 5 / (5 + 0 + 1) = 0.833
Recall    = TP / (TP + FN)      = 5 / (5 + 1)     = 0.833
F1        = 2 × 0.833 × 0.833 / (0.833 + 0.833)   = 0.833
Accuracy  = (TP + TN) / Total   = 5 / 7           = 0.714

Recall (with FD) = TP / (TP + FN + FD) = 5 / (5 + 1 + 1) = 0.714
```

These counts are `result.aggregate`, the leaves (`confusion_matrix["aggregate"]` in the dictionary). `result.f1` and bulk `cm_f1` read `overall`, which counts this example's top-level fields and list pairs: TP 3, FD 2, FN 1, F1 0.667. See [`overall` vs `aggregate`](../Guides/Evaluation/understanding-results.md#overall-vs-aggregate).

---

## Quick Reference

### Threshold Cheat Sheet

| Threshold | Where Set | What It Controls | Default |
|-----------|-----------|------------------|---------|
| Comparator | `Comparator(threshold=...)` | TP/FD and clipping when the field sets no threshold; `binary_compare()` | varies, and a default is not adopted |
| Field | `ComparableField(threshold=...)` | TP/FD for primitives, clipping | 0.5 |
| Model | `match_threshold = ...` on class | Hungarian pairing of its instances, bare-field default, `matched` verdict | 0.7 |
| Runtime | `evaluate(..., match_threshold=...)` | `matched` verdict only on a `StructuredModel`; on the zero-config path also `List[Model]` and `List[dict]` pairing and nested plain-model and `dict` field thresholds | class `match_threshold`, else 0.7 |

### Metric Formulas

| Metric | Formula |
|--------|---------|
| Precision | `TP / (TP + FA + FD)` |
| Recall | `TP / (TP + FN)` |
| Recall (with FD) | `TP / (TP + FN + FD)` |
| F1 | `2 × Precision × Recall / (Precision + Recall)` |
| FP (total) | `FA + FD` |

## See Also

- [Classification Logic](../Advanced/classification-logic.md) — detailed definitions
- [How Below-Threshold Pairs Are Classified](../Advanced/threshold-gated-evaluation.md) — the gating mechanism in detail
- [Hungarian Matching](../Advanced/hungarian-matching.md) — list pairing algorithm
