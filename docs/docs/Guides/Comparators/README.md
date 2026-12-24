# Comparators

Comparators are the algorithms that determine how similar two field values are. Each comparator is optimized for a different data type or comparison strategy, returning a similarity score between 0.0 (completely different) and 1.0 (identical). When you define a `StructuredModel`, you assign a comparator to each field so Stickler knows *how* to evaluate that field.

---

## Which Comparator Should I Use?

Start from what the field holds. For a list of values, choose for one element.

```mermaid
flowchart LR
    start{"What does<br/>the field hold?"}

    start -->|"ID, code, category,<br/>true or false"| id{"Ignore case, spaces<br/>and punctuation?"}
    id -->|No| Exact["ExactComparator"]
    id -->|Yes| Normalized["NormalizedComparator"]

    start -->|"Number"| num{"Is it an angle?"}
    num -->|No| Numeric["NumericComparator"]
    num -->|Yes| Angle["AngleComparator"]

    start -->|"Date"| Date["DateComparator"]
    start -->|"Phone number"| Phone["PhoneComparator"]

    start -->|"Text"| text{"Which difference<br/>is acceptable?"}
    text -->|"Typos"| Levenshtein["LevenshteinComparator"]
    text -->|"Word order"| Fuzzy["FuzzyComparator<br/>method=token_sort_ratio"]
    text -->|"Different words,<br/>same meaning"| meaning{"How should meaning<br/>be judged?"}
    meaning -->|"Embeddings<br/>on Bedrock"| Semantic["SemanticComparator"]
    meaning -->|"A local model"| BERT["BERTComparator"]
    meaning -->|"Rules you write<br/>for an LLM"| LLM["LLMComparator"]

    start -->|"Position"| pos{"Box or point?"}
    pos -->|Box| BBox["BBoxIoUComparator"]
    pos -->|Point| Point["PointDistanceComparator"]

    start -->|"Object"| obj{"Do you know<br/>its keys?"}
    obj -->|Yes| Nested["Nested StructuredModel,<br/>no comparator needed"]
    obj -->|No| ANLS["ANLSStarComparator"]
```

The same choices as a table:

| The field holds | Use |
|---|---|
| ID, code, category, true or false | [`ExactComparator`](#exactcomparator) |
| The same, ignoring case, spaces and punctuation | [`NormalizedComparator`](#normalizedcomparator) |
| Amount, count or measurement | [`NumericComparator`](#numericcomparator), with a tolerance if close is good enough |
| Angle | [`AngleComparator`](#anglecomparator) |
| Date | [`DateComparator`](date-comparator.md) |
| Phone number | [`PhoneComparator`](../../API-Reference/comparators.md#stickler.comparators.phone.PhoneComparator) |
| Text that may contain typos | [`LevenshteinComparator`](#levenshteincomparator) |
| Text whose words may be reordered | [`FuzzyComparator(method="token_sort_ratio")`](#fuzzycomparator) |
| Text that may be reworded | [`SemanticComparator`](#semanticcomparator) (Bedrock embeddings) or [`BERTComparator`](#bertcomparator) (local model) |
| Text judged by rules you write | [`LLMComparator`](#llmcomparator) |
| Bounding box | [`BBoxIoUComparator`](#bboxioucomparator) |
| 2D or 3D point | [`PointDistanceComparator`](#pointdistancecomparator) |
| Object with known keys | A nested `StructuredModel`, which needs no comparator |
| Object with unknown keys | [`ANLSStarComparator`](#anlsstarcomparator) |

A number field needs `NumericComparator`: `ComparableField()` compares text by default, so `29.99` against `99.99` scores 0.8.

If you have a Pydantic model, [`stickler.evaluate()`](../../Getting-Started/ultra-quick-start.md) chooses for you, and `result.explain()` shows each choice.

### Compare speed and cost

| Comparator | Best For | Speed | Needs AWS? | Score Type |
|---|---|---|---|---|
| [**ExactComparator**](#exactcomparator) | IDs, codes, booleans | Instant | No | Binary (0.0 or 1.0) |
| [**NormalizedComparator**](#normalizedcomparator) | Text where formatting differences are noise | Instant | No | Binary (0.0 or 1.0) |
| [**LevenshteinComparator**](#levenshteincomparator) | Names, addresses, text with typos | Instant | No | Continuous (0.0--1.0) |
| [**NumericComparator**](#numericcomparator) | Prices, quantities, measurements | Instant | No | Binary (0.0 or 1.0) |
| [**AngleComparator**](#anglecomparator) | Heading, yaw, orientation | Instant | No | Binary (0.0 or 1.0) |
| [**DateComparator**](date-comparator.md) | Date fields with mixed formats, partial dates, ranges | Instant | No | Continuous (0.0--1.0) |
| [**PhoneComparator**](../../API-Reference/comparators.md#stickler.comparators.phone.PhoneComparator) | Phone numbers in any format | Instant | No | Binary (0.0 or 1.0) |
| [**FuzzyComparator**](#fuzzycomparator) | Flexible text, descriptions, reordered tokens | Fast | No | Continuous (0.0--1.0) |
| [**BBoxIoUComparator**](#bboxioucomparator) | Bounding boxes, spatial localization | Instant | No | Continuous (0.0--1.0) |
| [**PointDistanceComparator**](#pointdistancecomparator) | 2D or 3D positions, keypoints | Instant | No | Continuous (0.0--1.0) |
| [**ANLSStarComparator**](#anlsstarcomparator) | Dicts and nested structures whose keys you do not declare | Moderate | No | Continuous (0.0--1.0) |
| [**SemanticComparator**](#semanticcomparator) | Meaning-based text similarity | Moderate | Yes (Bedrock) | Continuous (0.0--1.0) |
| [**BERTComparator**](#bertcomparator) | Contextual semantic similarity | Moderate | No (runs locally) | Continuous (0.0--1.0) |
| [**LLMComparator**](#llmcomparator) | Complex semantic evaluation with reasoning | Slow | Yes (Bedrock) | Binary (0.0 or 1.0) |

---

## Where the threshold comes from

Every comparator below except [`LLMComparator`](#llmcomparator) takes a `threshold`, and it can also be set on the field. Both spellings gate the same thing, TP vs FD classification and score clipping:

```python
# These two fields behave identically.
ComparableField(comparator=LevenshteinComparator(threshold=0.8))
ComparableField(comparator=LevenshteinComparator(), threshold=0.8)
```

Precedence is field, then comparator, then `0.5`:

| You write | Effective threshold |
|---|---|
| `ComparableField(threshold=0.9, comparator=Lev(threshold=0.8))` | `0.9`, the field wins |
| `ComparableField(comparator=Lev(threshold=0.8))` | `0.8`, from the comparator |
| `ComparableField(comparator=Lev())` | `0.5`, not Levenshtein's `0.7` |
| `ComparableField()` | `0.5` |

The third row is the one to know: a comparator's *default* threshold is never adopted. Those defaults were chosen for `binary_compare()`, not as classification cutoffs, and at least one is actively wrong for the job. `DateComparator` defaults to `1.0` while awarding `0.7` partial credit for a match with no year, so adopting it would clip that feature to zero. If you want a comparator's default to act as the cutoff, name it.

Whichever threshold the field uses must be a number from 0.0 to 1.0, or defining the class raises `ValueError`, also for a field declared as `Annotated[str, ComparableField(...)]` or one whose type is defined further down the module. An `Annotated` field that names something defined further down, its type or a value in its `ComparableField(...)`, is not yet checked at class definition when its annotation is a string, as every annotation is under `from __future__ import annotations`. The message reads:

```text
ValueError: Invalid threshold for field 'vendor' of model 'Invoice': ComparableField sets no threshold, so the field adopts its comparator's: LevenshteinComparator(threshold=85). A threshold is the minimum similarity score for a match, from 0.0 to 1.0. 85 is above 1.0, so even identical values would not match. If 85 is a percentage, write LevenshteinComparator(threshold=0.85), or ComparableField(threshold=0.85), which wins over the comparator's. (Set at invoice_models.py:6.)
```

A comparator threshold the field overrides is not checked. See [Valid Threshold Values](../../Getting-Started/thresholds-and-metrics.md#valid-threshold-values).

See [Thresholds and Metrics](../../Getting-Started/thresholds-and-metrics.md) for how this interacts with model and runtime match thresholds.

---

## Comparator Details

### ExactComparator

Checks for exact string matching. Case, whitespace, and punctuation are significant by default. Returns 1.0 for exact matches and 0.0 otherwise.

**When to use:** Critical identifiers, status codes, booleans, or any field where partial matches are meaningless.

```python
from stickler import StructuredModel, ComparableField
from stickler import ExactComparator

class Order(StructuredModel):
    order_id: str = ComparableField(
        comparator=ExactComparator(),
        threshold=1.0,
        weight=3.0
    )
```

**Key parameters:**

| Parameter | Default | Description |
|---|---|---|
| `threshold` | `1.0` | Similarity threshold for binary classification |
| `case_sensitive` | `True` | Whether comparison is case-sensitive |

### NormalizedComparator

Checks equality after a declared set of text transforms. By default it ignores
case, Unicode whitespace, and Unicode punctuation. Punctuation means characters
in the Unicode `P*` categories, so em dashes, curly quotes, and full-width
punctuation are handled consistently. Symbols such as `$`, `±`, and emoji remain
significant, as do accents. NFC normalization makes composed and decomposed
spellings equivalent.

**When to use:** OCR or LLM output where formatting drift is noise but edit
distance is not meaningful, such as `"U.S.A."` versus `"USA"`.

```python
from stickler import ComparableField, NormalizedComparator, StructuredModel

class Contact(StructuredModel):
    name: str = ComparableField(comparator=NormalizedComparator())
```

**Key parameters:**

| Parameter | Default | Description |
|---|---|---|
| `threshold` | `1.0` | Similarity threshold for binary classification |
| `case_sensitive` | `False` | Preserve case differences when `True` |
| `ignore_whitespace` | `True` | Remove Unicode whitespace |
| `ignore_punctuation` | `True` | Remove Unicode `P*` punctuation; symbols remain |

---

### LevenshteinComparator

Calculates the Levenshtein edit distance between two strings and returns a normalized similarity score: `1.0 - (edit_distance / max_length)`. Optionally normalizes input by stripping whitespace and lowercasing.

**When to use:** Names, addresses, free-form text where typos and minor variations are expected. This is the **default comparator** for string fields.

```python
from stickler import StructuredModel, ComparableField
from stickler import LevenshteinComparator

class Contact(StructuredModel):
    name: str = ComparableField(
        comparator=LevenshteinComparator(threshold=0.8),
        weight=1.5
    )
```

**Key parameters:**

| Parameter | Default | Description |
|---|---|---|
| `threshold` | `0.7` | Similarity threshold for binary classification |
| `normalize` | `True` | Strip whitespace and lowercase before comparison |

---

### NumericComparator

Extracts numeric values from strings or numbers and compares them with configurable tolerance. Handles currency symbols, commas, and accounting notation (e.g., `(123)` for negative values). A value that is exactly a number in scientific notation, such as `"1.5E+3"` or a `Decimal` that `str()` writes that way, reads as that number when its exponent has at most five digits. Returns 1.0 if the difference is at most the tolerance, 0.0 otherwise.

String values may use decimal digits in other scripts: `"١٬٢٥٠٫٥٠"` reads 1250.50, as `"1,250.50"` does. A value whose digits are all outside ASCII reads as no number unless it holds one unambiguous number. A value that also has ASCII digits reads its ASCII number and ignores its other-script digits (`"1,250.00 (١٬٢٥٠٫٠٠)"` reads 1250.00), but a number whose digits switch script, such as `"١٢٥٠.50"`, reads as no number unless it is the same amount written twice. A minus sign such as U+2212 marks a negative when it opens the value or follows a currency symbol (`"−1250"`, `"$−1250"`), as do accounting parentheses that are fullwidth or have spaces around them (`"（1250）"`, `" (1250) "`); `"(-1250)"` reads -1250. A compact form such as `"١٫٣ ألف"` reads the number shown (1.3), as `"1.3K"` does; one with a CJK numeral (`"１２万円"`) reads as no number. A `number` or `integer` field built by `from_json_schema()`, or a `float` or `int` field built by `model_from_json()`, keeps a string it cannot read as written, so `"١٬٢٥٠٫٥٠"` reaches the comparator ([details](../../Advanced/dynamic-models.md#a-string-a-numeric-field-cannot-read)). On a class you write yourself, declare the field `str`: a `float`, `int` or `Decimal` field there rejects `"١٬٢٥٠٫٥٠"` before the comparator runs.

**When to use:** Prices, quantities, measurements, or any numeric field where small differences are acceptable.

```python
from stickler import StructuredModel, ComparableField
from stickler import NumericComparator

class Invoice(StructuredModel):
    amount: float = ComparableField(
        comparator=NumericComparator(relative_tolerance=0.05),
        weight=2.0
    )
```

**Key parameters:**

| Parameter | Default | Description |
|---|---|---|
| `threshold` | `1.0` | Similarity threshold for binary classification |
| `relative_tolerance` | `0.0` | Largest relative difference that still matches (e.g., `0.1` = 10%) |
| `absolute_tolerance` | `0.0` | Largest absolute difference that still matches (e.g., `0.01` for cents) |
| `tolerance` | `None` | Alias for `absolute_tolerance` (backward compatibility) |

---

### AngleComparator

Compares two angles by their shortest difference around the circle, so `359` and `1` are 2 degrees apart. Returns 1.0 if that difference is at most `max_angular_difference`, 0.0 otherwise. Strings, booleans, `Decimal` and infinite values score 0.0.

**When to use:** Heading, yaw or any orientation field, alone or in a `List[float]`.

```python
from stickler import StructuredModel, ComparableField
from stickler import AngleComparator

class Pose(StructuredModel):
    yaw: float = ComparableField(
        comparator=AngleComparator(max_angular_difference=5)
    )
```

**Key parameters:**

| Parameter | Default | Description |
|---|---|---|
| `threshold` | `1.0` | Similarity threshold for binary classification |
| `max_angular_difference` | `0.0` | Largest difference that matches, in `angle_unit`; must be less than half a turn |
| `angle_unit` | `"degrees"` | `"degrees"` or `"radians"`, for inputs and tolerance |

---

### DateComparator

Parses both sides as dates (or date ranges) using `python-dateutil`, then scores the comparison on a tier system: same calendar day after surface-form normalization is `1.0`, partial information (year-less, range-vs-single) is configurable, anything else is `0.0`. Handles ISO/named-month/slash formats, two-digit years, day-of-week prefixes, and timezone-aware datetimes.

**When to use:** Any date field where surface form varies (different separators, formats, locales, two- vs four-digit years), or where ground truth and predictions may disagree on year-presence or use ranges.

```python
from stickler import StructuredModel, ComparableField
from stickler.comparators import DateComparator

class Invoice(StructuredModel):
    invoice_date: str = ComparableField(
        comparator=DateComparator(allow_partial_year=True),
        threshold=0.7
    )
```

**Key parameters:**

| Parameter | Default | Description |
|---|---|---|
| `tolerance` | `timedelta(0)` | Allowed difference for same-day comparisons (single dates only) |
| `dayfirst` | `None` | Interpretation hint for ambiguous numeric dates |
| `allow_partial_year` | `False` | If `True`, year-less ↔ year-bearing pairs with matching m/d score `0.7` |
| `range_mode` | `"graded"` | How range comparisons are scored: `"strict"`, `"reject"`, `"contains"`, or `"graded"` |
| `precision_mode` | `"exact"` | How month/day resolution mismatches score (`Jan 2024` vs `Jan 1, 2024`): `"exact"`, `"gt_loose"`, or `"overlap"` |

For the full behavior reference, configuration matrix, and corner cases, see the [DateComparator page](date-comparator.md).

---

### FuzzyComparator

Uses the [rapidfuzz](https://github.com/rapidfuzz/RapidFuzz) library for advanced fuzzy string matching. Supports multiple matching methods including standard ratio, partial matching, and token-based matching that is order-independent.

**When to use:** Descriptions, product names, or text where word order may vary or partial matches are valuable.

```python
from stickler import StructuredModel, ComparableField
from stickler import FuzzyComparator

class Product(StructuredModel):
    description: str = ComparableField(
        comparator=FuzzyComparator(method="token_sort_ratio"),
        threshold=0.7
    )
```

**Key parameters:**

| Parameter | Default | Description |
|---|---|---|
| `threshold` | `0.7` | Similarity threshold for binary classification |
| `method` | `"ratio"` | Matching method: `"ratio"`, `"partial_ratio"`, `"token_sort_ratio"`, or `"token_set_ratio"` |
| `normalize` | `True` | Strip whitespace and lowercase before comparison |

**Matching methods explained:**

- `ratio` -- Indel similarity normalized by combined length, via RapidFuzz's `fuzz.ratio`. It differs from `LevenshteinComparator`, which also counts substitutions and normalizes by the longer string ("kitten" vs "sitting": 0.62 vs 0.57).
- `partial_ratio` -- Finds the best partial match within the longer string. Good when one value is a substring of the other.
- `token_sort_ratio` -- Splits strings into tokens, sorts them, then compares. Handles reordered words (e.g., "John Smith" vs "Smith John").
- `token_set_ratio` -- Splits into token sets, comparing the intersection and remainder. Handles extra or missing words.

---

### ANLSStarComparator

Scores a dict whose keys you did not declare, giving partial credit instead of a
simple pass or fail.

**When to use:** a field like `metadata: Dict[str, Any]` holding whatever the
extractor returned. Comparing such a field for equality tells you only "identical"
or "not", so a prediction that got two keys of three right is indistinguishable
from one that got nothing right. This comparator scores the difference.

**When not to use:** if you know the keys, declare a nested [`StructuredModel`](../../API-Reference/models.md#stickler.structured_object_evaluator.models.structured_model.StructuredModel){:target="_blank"} instead. You get
the same partial credit *plus* a score per key, and each key can have its own
comparator and threshold. Use `ANLSStarComparator` for the case where you could
not have declared the shape.

#### A worked example

```python
from typing import Any, Dict

from pydantic import BaseModel

import stickler


class Invoice(BaseModel):
    invoice_id: str
    metadata: Dict[str, Any] = {}


truth = Invoice(
    invoice_id="INV-1042",
    metadata={"vendor": "Acme Corporation", "terms": "Net 30", "po": "PO-88231"},
)
prediction = Invoice(
    invoice_id="INV-1042",
    metadata={"vendor": "Acme Corp", "terms": "Net 30", "po": "PO-88231"},
)

result = stickler.evaluate(truth, prediction)
print(result.field_scores["metadata"])   # 0.8542
print(result.overall_score)              # 0.9271
```

`stickler.evaluate` picks this comparator for a `dict` field automatically, so
there is nothing to configure.

Running the same ground truth against a range of predictions shows what the score
is actually measuring:

| prediction's `metadata` | score |
|---|---|
| identical, in any key order | 1.0000 |
| `vendor` abbreviated to `"Acme Corp"` | 0.8542 |
| an extra `currency` key | 0.7500 |
| `po` missing | 0.6667 |
| `vendor` renamed to `vendor_name` | 0.5000 |
| every value wrong, or empty | 0.0000 |

Two things to read out of that table:

- **A missing key and an extra key both cost**, because the score is averaged over
  the union of both key sets. That is why a *renamed* key (0.5000) scores worse
  than a simply missing one (0.6667): a rename is charged twice, once as absent
  from the prediction and once as unexpected in it.
- **Nesting works.** Dicts inside dicts, and lists of dicts, are walked
  recursively, and list elements are paired by best fit rather than by position,
  so reordering a list of items does not penalise you.

#### Declaring it explicitly

To set a parameter, name the comparator on the field:

```python
from stickler import ANLSStarComparator, ComparableField, StructuredModel


class Invoice(StructuredModel):
    metadata: dict = ComparableField(
        comparator=ANLSStarComparator(leaf_threshold=0.85)
    )
```

**Key parameters:**

| Parameter | Default | Description |
|---|---|---|
| `threshold` | `0.7` | Score at or above which the whole mapping counts as a match |
| `leaf_threshold` | `0.5` | Cutoff below which a single value's similarity is treated as noise |

`leaf_threshold` is applied to each value as the structure is walked, so it changes
the score itself rather than only the verdict. On the abbreviated-vendor example
above:

| `leaf_threshold` | score |
|---|---|
| `0.5` (default) | 0.8542 |
| `0.85` | 0.6667 |

At `0.85` the abbreviation stops counting at all, so that key contributes nothing.

**When to raise it.** Character similarity scales with length, so the same cutoff
is lenient for a short value and strict for a long one. At the default, a wholly
wrong short code still earns half credit:

| kind | ground truth | prediction | `0.5` | `0.7` | `0.85` |
|---|---|---|---|---|---|
| state code | `CA` | `CO` | 0.5000 | 0.0000 | 0.0000 |
| status | `PAID` | `PEND` | 0.5000 | 0.0000 | 0.0000 |
| vendor name | `Acme Corporation` | `Acme Corp` | 0.5625 | 0.0000 | 0.0000 |
| description | `blue widget, 3 inch` | `blue widget 3in` | 0.7895 | 0.7895 | 0.0000 |

Raise it toward `0.7` if the dict holds **short codes**, where one wrong character
means wrong rather than close. Keep the default if it holds **names or free text**,
where a genuine abbreviation should still count. Note the two columns disagree:
`0.7` correctly rejects the wrong status but also discards the correct vendor
abbreviation, so if one dict holds both kinds, no single value is right for both.
Declare the fields you care about instead.

Do not set it to `0.0`: with no cutoff, an unrelated value earns credit for
incidental character overlap.

!!! warning "Every value is compared as text, whatever its type"
    Numbers, dates and identifiers are compared character by character. Incidental
    overlap in a long value therefore scores high, and scores *higher* than a
    genuine near-miss in ordinary text:

    | key | ground truth | prediction | score |
    |---|---|---|---|
    | `account` | `DE00000000000000000000` | `DE0000000000000000000`**`1`** | 0.9545 |
    | `invoice_date` | `2024-01-15` | `2024-01-1`**`6`** | 0.9000 |
    | `amount` | `1000000` | **`2`**`000000` | 0.8571 |
    | `total` | `1234.56` | `1234.5`**`7`** | 0.8571 |
    | `vendor` | `Acme Corporation` | `Acme Corp` (truncated) | 0.5625 |

    A wrong account number, a date off by a day and a **2x-wrong amount** all score
    above the one row that is a genuine near-miss.

    It fails in the other direction too. Values that are *numerically equal* score
    below 1.0, or not at all, because their text differs:

    | ground truth | prediction | score |
    |---|---|---|
    | `5` | `5.0` | 0.0000 |
    | `1000` | `1000.0` | 0.6667 |
    | `Decimal("10.50")` | `Decimal("10.5")` | 0.8000 |

    This is easy to hit by accident: a ground truth loaded from a database as an
    integer, against a prediction parsed from JSON as a float, is a perfect
    extraction scored as a miss. Declaring the field with
    [`NumericComparator`](#numericcomparator) compares the numbers instead of their
    spelling.

    Lowering `leaf_threshold` will not separate these: a cutoff high enough to
    reject the account number also removes the partial credit you wanted. **If a
    value's correctness matters, declare that field** so it gets a comparator
    chosen for its type, such as [`NumericComparator`](#numericcomparator) or
    [`DateComparator`](date-comparator.md). If you know *some* of the keys, declare
    those in a nested `StructuredModel` and leave the rest to this comparator.

**Values with no JSON form score 0.0.** Anything with a JSON representation is
compared normally, including `date`, `datetime`, `time`, `Decimal`, `UUID`, `Enum`,
`set`, `tuple`, `bytes` and `Path`. An arbitrary Python object has none, so it
cannot be compared: it scores `0.0` whether or not the two sides are equal, warns
once per type, and leaves the other keys' credit intact. Convert it to a JSON type
before evaluating, or declare a nested [`StructuredModel`](../../API-Reference/models.md#stickler.structured_object_evaluator.models.structured_model.StructuredModel){:target="_blank"} if you know its shape.

**Performance:** walking a structure costs noticeably more than comparing two
strings, and the cost multiplies inside a list, where every candidate pair is
scored. If a large corpus feels slow, declare a nested [`StructuredModel`](../../API-Reference/models.md#stickler.structured_object_evaluator.models.structured_model.StructuredModel){:target="_blank"} for the keys you
actually score.

---

### BBoxIoUComparator

Compares two bounding boxes using Intersection over Union (IoU) as the similarity score. Accepts both two-point (`[[x1, y1], [x2, y2]]`) and flat (`[x1, y1, x2, y2]`) formats. Coordinates are automatically normalized so that x1 <= x2 and y1 <= y2.

A list field holding one box, such as `List[float]`, is scored as that one box, not paired element by element: one TP or FD, one FN or FA against `None`, `[]` or a list of only `None`, and one FD against a malformed value. A list of boxes (`List[List[float]]`) is paired box by box. A bare `list` follows the ground-truth value.

**When to use:** Evaluating spatial localization accuracy for document fields, signature detection, logo identification, or any use case where you need to measure how well a predicted bounding box overlaps with ground truth.

```python
from typing import Tuple

from stickler import StructuredModel, ComparableField
from stickler.comparators import BBoxIoUComparator

class DocumentField(StructuredModel):
    bbox: Tuple[float, float, float, float] = ComparableField(
        comparator=BBoxIoUComparator(threshold=0.5),
        weight=1.0
    )
```

**Key parameters:**

| Parameter | Default | Description |
|---|---|---|
| `threshold` | `0.5` | IoU threshold for binary match classification |

!!! tip "Rich Value Pattern"
    For end-to-end mAP evaluation with per-field breakdown, use the [Bounding Box mAP Metrics](../../Advanced/bbox-map-metrics.md) feature instead of using BBoxIoUComparator directly.

---

### PointDistanceComparator

Scores two 2D (`[x, y]`) or 3D (`[x, y, z]`) points by Euclidean distance: `max(0.0, 1.0 - distance / max_distance)`. A match is a point within a radius of `max_distance * (1 - threshold)`, where separate `x`, `y`, `z` fields under `NumericComparator` gate on a box and give no partial credit.

**When to use:** Object positions, keypoints, or any location scored by how far the prediction is from ground truth.

```python
from typing import List, Tuple

from stickler import ComparableField, PointDistanceComparator, StructuredModel

class Scene(StructuredModel):
    position: Tuple[float, float, float] = ComparableField(
        comparator=PointDistanceComparator(max_distance=0.5)
    )
    keypoints: List[List[float]] = ComparableField(
        comparator=PointDistanceComparator(max_distance=0.5)
    )
```

Annotate a single point as a `Tuple` or `List[float]` (or bare `list`): `PointDistanceComparator` implements `scores_as_one_value`, so a list-typed single point is scored whole rather than coordinate by coordinate. Both round-trip through `to_json_schema()` and `to_stickler_config()`, except a variable-length `Tuple[float, ...]`, which `to_json_schema()` writes as a string. A list of points (`List[List[float]]`) imports and exports in both formats.

Lists, tuples and 1D NumPy arrays of `numbers.Real` coordinates are accepted. A point of the wrong length, a 2D point against a 3D one, and non-numeric (including `Decimal`) or non-finite coordinates score 0.0.

**Key parameters:**

| Parameter | Default | Description |
|---|---|---|
| `max_distance` | required | Distance at which the score reaches 0.0, in coordinate units. Must be a finite number greater than 0 |
| `threshold` | `0.5` | Score threshold for binary match classification, a match within half of `max_distance` |

---

### SemanticComparator

Uses AWS Bedrock Titan embeddings to generate vector representations of text, then computes cosine similarity. Captures meaning rather than surface-level string similarity.

**When to use:** Text fields where meaning matters more than exact wording. See [LLM-as-a-Judge Comparators](llm-as-a-judge.md) for a detailed guide.

```python
from stickler import StructuredModel, ComparableField
from stickler import SemanticComparator

class Review(StructuredModel):
    summary: str = ComparableField(
        comparator=SemanticComparator(threshold=0.8),
        weight=1.0
    )
```

**Key parameters:**

| Parameter | Default | Description |
|---|---|---|
| `threshold` | `0.7` | Similarity threshold for binary classification |
| `model_id` | `"amazon.titan-embed-text-v2:0"` | Bedrock embedding model ID |
| `sim_function` | `"cosine_similarity"` | Similarity function to use |
| `embedding_function` | `None` | Optional custom embedding function (bypasses Bedrock) |

!!! note "Dependency"
    SemanticComparator needs the `semantic` extra: `pip install "stickler-eval[semantic]"`

---

### BERTComparator

Uses the BERTScore metric (via the `evaluate` library) to calculate contextual semantic similarity. Returns the F1 score component of BERTScore as the similarity measure. Runs entirely locally -- no API calls required.

**When to use:** Text fields where you need semantic understanding without cloud dependencies. See [LLM-as-a-Judge Comparators](llm-as-a-judge.md) for a detailed guide.

```python
from stickler import StructuredModel, ComparableField
from stickler import BERTComparator

class Document(StructuredModel):
    summary: str = ComparableField(
        comparator=BERTComparator(threshold=0.85),
        weight=1.0
    )
```

**Key parameters:**

| Parameter | Default | Description |
|---|---|---|
| `threshold` | `0.7` | Similarity threshold for binary classification |

The default model is `distilbert-base-uncased`, loaded globally via the `evaluate` library.

!!! note "Dependency"
    BERTComparator needs the `bert` extra: `pip install "stickler-eval[bert]"`

---

### LLMComparator

Uses a Large Language Model (via AWS Bedrock and the `strands-agents` library) to perform intelligent semantic comparisons. The LLM receives both values and optional evaluation guidelines, then returns a binary equivalence judgment: 1.0 only when the normalized reply is exactly `true`, otherwise 0.0 (with a `UserWarning` when the reply is neither `true` nor `false`). See [LLM-as-a-Judge](llm-as-a-judge.md#llmcomparator) for the exact rule. This is the most flexible comparator but also the most expensive.

**When to use:** Complex comparisons that require reasoning, domain-specific logic, or understanding of abbreviations and conventions. See [LLM-as-a-Judge Comparators](llm-as-a-judge.md) for a detailed guide.

```python
from stickler import StructuredModel, ComparableField
from stickler import LLMComparator

class Address(StructuredModel):
    street: str = ComparableField(
        comparator=LLMComparator(
            model="us.amazon.nova-lite-v1:0",
            eval_guidelines="Consider street abbreviations equivalent (St=Street, Ave=Avenue)"
        ),
        threshold=0.8
    )
```

**Key parameters:**

| Parameter | Default | Description |
|---|---|---|
| `model` | *Required* | Bedrock model ID string or a `strands.models.Model` instance |
| `eval_guidelines` | `None` | Custom guidelines for the LLM to follow during comparison |

!!! note "Dependency"
    LLMComparator needs the `llm` extra: `pip install "stickler-eval[llm]"`

---

## Language Support

The text comparators score identical Arabic, Devanagari or Japanese text
`1.0`, as they do Latin text. The comparators differ in what each one treats
as the same value written another way. This section covers the text, numeric,
date and phone comparators: what each reads in other scripts, and what it
scores `0.0`. The model-based comparators (Semantic, BERT and LLM) score whatever
their model returns, so they are not covered here.

### Text comparators

None of the text comparators folds letter variants, diacritics or character
widths. `NormalizedComparator` applies NFC, casefolds, and ignores Unicode
punctuation and whitespace, and the other four apply neither NFC nor NFKC.
Scores below are for each pair with the comparator's defaults, to at most two
decimal places:

| The pair differs by | Example | Exact | Normalized | Levenshtein | Fuzzy | ANLS\* |
|---|---|---|---|---|---|---|
| Hamza on alef | `"أحمد"` / `"احمد"` | 0.0 | 0.0 | 0.75 | 0.75 | 0.75 |
| Ta marbuta and ha | `"مدرسة"` / `"مدرسه"` | 0.0 | 0.0 | 0.80 | 0.80 | 0.80 |
| Alef maqsura and ya | `"مصطفى"` / `"مصطفي"` | 0.0 | 0.0 | 0.80 | 0.80 | 0.80 |
| Diacritics | `"مُحَمَّد"` / `"محمد"` | 0.0 | 0.0 | 0.50 | 0.67 | 0.50 |
| Tatweel | `"محـــمد"` / `"محمد"` | 0.0 | 0.0 | 0.57 | 0.73 | 0.57 |
| Persian and Arabic letter forms | `"یک کتاب"` / `"يك كتاب"` | 0.0 | 0.0 | 0.57 | 0.57 | 0.57 |
| Arabic-Indic digits in an ID | `"INV-١٢٥٠"` / `"INV-1250"` | 0.0 | 0.0 | 0.50 | 0.50 | 0.50 |
| Arabic punctuation | `"مرحبا، كيف حالك؟"` / `"مرحبا كيف حالك"` | 0.0 | 1.0 | 0.88 | 0.93 | 0.88 |
| Composed and decomposed form | `"\u0623\u062d\u0645\u062f"` / `"\u0627\u0654\u062d\u0645\u062f"` | 0.0 | 1.0 | 0.60 | 0.67 | 0.60 |
| A right-to-left mark (U+200F) | `"\u200fدبي"` / `"دبي"` | 0.0 | 0.0 | 0.75 | 0.86 | 0.75 |
| A zero-width non-joiner (U+200C) | `"می\u200cخواهم"` / `"میخواهم"` | 0.0 | 0.0 | 0.88 | 0.93 | 0.88 |
| Arabic presentation forms | `"\ufee3\ufea4\ufee4\ufeaa"` / `"محمد"` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Full-width forms | `"ＡＢＣ１２３"` / `"ABC123"` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Half-width forms | `"ｶﾅ"` / `"カナ"` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Escaped examples in this section's tables and text are Python string literals,
because the two sides render the same or the difference is invisible.
Devanagari has two spellings of क़ too, `"\u0958"` and `"\u0915\u093c"`,
which NFC makes equal: only Normalized matches them (`1.0`), and the other four
score `0.0`.

Presentation forms, full-width and half-width characters can appear in text
extracted from PDFs and scans. No text comparator applies NFKC, which would map
them to the ordinary characters they display, so they never match those
characters. A single word written entirely in them scores `0.0`, as in the
last three rows. In longer text only shared characters such as spaces can earn
credit: `"\ufee3\ufea4\ufee4\ufeaa \ufecb\ufee0\ufef2"` / `"محمد علي"` scores
`0.125` with Levenshtein and Fuzzy and `0.0` with ANLS\*. Text that mixes them
with ordinary characters loses credit for each such character:
`"\ufee3\ufea4\ufee4\ufeaa 2024"` / `"محمد 2024"` scores `0.56` with
Levenshtein, Fuzzy and ANLS\*, and `"INV-１２３"` / `"INV-123"` scores `0.57`.

ANLS\* scores like Levenshtein on plain strings, except that a score below its
leaf threshold of `0.5` becomes `0.0`. One more diacritic is enough to cross
it: with a tanween added, `"مُحَمَّدٌ"` / `"محمد"` scores `0.44` with
Levenshtein and `0.0` with ANLS\*.

### Numbers, dates and phone numbers

| Comparator | Reads in other scripts | Scores `0.0` |
|---|---|---|
| [`NumericComparator`](#numericcomparator) | Decimal digits in other scripts: `"١٬٢٥٠٫٥٠"` against `"1,250.50"`, `"۱۲۵۰"`, `"१२५०"` or `"১২৫০"` against `"1250"`, and `"１，２５０．５０"` against `"1250.50"`, score `1.0`. Persian digits read with the Arabic separators `٬` and `٫` (`"۱٬۲۵۰٫۵"` against `"1250.5"`) | The cases listed below the table |
| [`DateComparator`](date-comparator.md) | Decimal digits in other scripts: `"١٤/٠٥/٢٠٢٤"`, `"۱۴/۰۵/۲۰۲۴"`, `"१४/०५/२०२४"`, `"১৪/০৫/২০২৪"`, `"๑๔/๐๕/๒๐๒๔"` (with a Gregorian year) and `"２０２４-０５-１４"` all score `1.0` against `"2024-05-14"`. A year-first date such as `"٢٠٢٤-٠٣-٠٤"` is read as year, month, day | A month name that is not English: `"14 مايو 2024"` and `"14 मई 2024"` score `0.0` against `"2024-05-14"`, where `"14 May 2024"` scores `1.0`. CLDR's short date for ar-EG, ar-SA and ar-AE, which puts a right-to-left mark after the day and the month: `"١٤\u200f/٥\u200f/٢٠٢٤"`, or `"14\u200f/5\u200f/2024"` in ar-AE. Without the marks, both score `1.0`. A date in another calendar: `"۱۴۰۳/۲/۲۵"` (CLDR's Solar Hijri short date for 14 May 2024), `"٦\u200f/١١\u200f/١٤٤٥ هـ"` (the same day in ar-SA's Umm al-Qura calendar, also `0.0` without the marks) and the Thai Buddhist-era year in `"๑๔/๐๕/๒๕๖๗"`. A date with `年`, `月` and `日`, such as `"2024年5月14日"` |
| `PhoneComparator` | Decimal digits in other scripts: `"+٩٧١ ٥٠ ١٢٣ ٤٥٦٧"`, `"+۹۷۱ ۵۰ ۱۲۳ ۴۵۶۷"`, `"+९७१ ५० १२३ ४५६७"`, `"+৯৭১ ৫০ ১২৩ ৪৫৬৭"` and `"＋９７１ ５０ １２３ ４５６７"` all score `1.0` against `"+971 50 123 4567"` | A different number, such as `"+٩٧١ ٥٠ ١٢٣ ٤٥٦٨"`. A direction mark inside the number, such as U+200F in `"+٩٧١\u200f ٥٠ ١٢٣ ٤٥٦٧"`; a mark at the start or end scores `1.0`. A plus sign that right-to-left extraction moved to the end, as in `"٩٧١ ٥٠ ١٢٣ ٤٥٦٧+"` |

Dates and phone numbers read the same way in every other decimal-digit script
tried, including Gujarati, Tamil, Khmer, Lao, Myanmar and Tibetan; scripts not
listed here were not checked.

`NumericComparator` scores these `0.0`:

- A value whose digits switch script, such as `"١٢٥٠.50"` against `"1250.5"`.
  Two kinds are read: Arabic-Indic and Persian digits mixed (`"۱٢٥٠"` reads
  1250), and the same amount written twice in two scripts (`"1,250.50١٬٢٥٠٫٥٠"`
  reads 1250.50).
- Digits with a `.` or `,` (ASCII, full-width or small form) in a script whose
  locales may write `,` as the decimal point, or that no locale writes
  natively, such as Persian, Khmer, Lao, Mongolian, Javanese, Sundanese,
  Balinese and Cham: `"۱,۲۵۰"` and `"១.២៥០"` read as no number.
- A CJK numeral touching the number, such as `万` in `"１２万円"`, which reads as
  no number. `"一式 １，２５０円"` reads 1250.

It does not apply the multiplier in a compact form: `"١٫٣ ألف"` (1.3
thousand) reads 1.3, so it scores `1.0` against `"1.3"` and `0.0` against
`"1300"`.

Declare a `NumericComparator` field `str` to get the readings in the table, as
[NumericComparator](#numericcomparator) explains. A `float` or `int` field
rejects digits outside ASCII before the comparator runs. A `Decimal` field
rejects `,`, `٬` and `٫`, and reads the rest with Python's `Decimal`, which
accepts digits that switch script: `"١٢٥٠.50"` becomes `1250.50` and matches
`"1250.5"`.

### Choosing a comparator for non-Latin text

- **Names and free text:** `LevenshteinComparator` or `FuzzyComparator`. They
  give partial credit for letter variants and diacritics, but no full credit,
  so set the threshold from scores like those in the table above. Exact scores
  any difference `0.0`, and Normalized matches two spellings only when they are
  identical after NFC, casefolding and removing punctuation and whitespace, so
  it scores the letter variants and diacritics in the table `0.0`.
- **IDs and codes:** `ExactComparator` or `NormalizedComparator` when both sides
  use the same digits. Neither matches `"١٢٥٠"` with `"1250"`, so if your
  documents mix digit scripts in IDs, convert the digits before evaluation.
- **Amounts, dates and phone numbers:** `NumericComparator`, `DateComparator`
  and `PhoneComparator` read digits in other scripts. Dates need English month
  names and the Gregorian calendar, and score `0.0` written with `年`, `月` and
  `日`. Remove direction marks (U+200E, U+200F and U+061C) from dates and phone
  numbers before evaluation. One such mark anywhere in a date makes it score
  `0.0`, as CLDR's Arabic short date shows, and one inside a phone number does
  the same; a mark at the start or end of a phone number does not.
- **Text from PDFs and scans:** if it may contain presentation forms or full-width
  or half-width characters, convert it with NFKC before evaluation. No text
  comparator matches those characters with the ones they display.

[`test_arabic_text.py`](https://github.com/awslabs/stickler/blob/main/tests/common/comparators/test_arabic_text.py)
pins the Arabic and Persian rows of the text table, the identical-Arabic-text
score, the Arabic and Persian dates and phone numbers, and the tanween example,
and
[`test_numeric.py`](https://github.com/awslabs/stickler/blob/main/tests/common/comparators/test_numeric.py)
pins how each number example is read, some through a signed or longer form of
the same value, so a change to any of those scores is deliberate. No test pins
these yet: the `float`, `int` and `Decimal` field behaviour above; the
full-width and small-form `.` and `,` with the scripts that refuse them; the
Levenshtein, Fuzzy and ANLS\* scores of the Arabic punctuation row; the
full-width, half-width and Devanagari क़ text examples, the two-word
presentation-form example and the mixed strings; identical Devanagari and
Japanese text; the Devanagari, Bengali, Thai and full-width dates,
`"14 मई 2024"`, the Thai Buddhist-era date and the `年`, `月` and `日` date, and
the Umm al-Qura date; the Devanagari, Bengali and full-width phone numbers, the
other dates with a direction mark, and the phone numbers with a direction mark
or a trailing plus sign; and the other scripts tried for dates and phone
numbers.

---

## Default Comparators by Type

These are the defaults on the **JSON Schema path** — what `from_json_schema` picks for a property
carrying no `x-aws-stickler-comparator`. Each property is parsed to a strict Python annotation, the
comparator is chosen from that annotation, and the annotation is then widened back to the JSON value
type so an invalid extraction scores `0.0` instead of raising. So `format`, `enum` and `const`
participate in the choice — while field names never do — even though the field on the built class
ends up a plain `str`. Read the result back with `to_json_schema()`, not from `model_fields`.

| JSON Schema Type | Default Comparator | Default Threshold | Rationale |
|---|---|---|---|
| `string` | LevenshteinComparator | 0.5 | Handles typos and minor variations |
| `number` | NumericComparator | 0.5 | Exact match unless a tolerance is set |
| `integer` | NumericComparator | 0.5 | Exact match unless a tolerance is set |
| `boolean` | ExactComparator | 0.5 | Must be exactly true or false (Exact returns only 0.0 or 1.0, so the threshold is immaterial) |
| `string` + `"format": "date"` or `"date-time"` | DateComparator | 1.0 | Parses as `date`/`datetime`, so the field compares across formats |
| `string` + `"enum"` or a single-value `const` | ExactComparator | 1.0 | Parses as an `Enum`/`Literal`, so only a listed value is valid |
| `array` (primitives) | Based on item type | Based on item type | Inherits from element type |
| `array` (objects) | Hungarian matching | 0.5, pairing elements at 0.7 | Optimal pairing of list elements |
| `object` | Recursive comparison | 0.7 | Field-by-field nested comparison |

`NumericComparator` defaults to a tolerance of 0, so a plain `{"type": "number"}` scores `100` vs
`100.01` as 0.0. Set a tolerance to accept small differences; this scores the same pair 1.0:

```json
{"type": "number", "x-aws-stickler-comparator-config": {"tolerance": 0.01}}
```

A `format` the schema library does not map to a distinct type (`"email"`, `"hostname"`, `"duration"`)
parses as `str`, so the field keeps LevenshteinComparator at 0.5. To check any of this on your own
schema:

```python
StructuredModel.from_json_schema(schema).to_json_schema()["properties"]
```

The two paths do not share these defaults. Inference — `stickler.evaluate`, `eval_for`,
`from_pydantic` — reads field *names* as well as types and picks different thresholds; see
[Choosing a Configuration Path](../../Getting-Started/choosing-a-configuration-path.md). And a bare
`ComparableField()` is a third case again: with no `comparator=`, it is LevenshteinComparator at 0.5
for a scalar annotation; tuples and sets are below.

### Tuples and sets

A `Tuple`, `Set` or `FrozenSet` field that names no comparator, alone or as a list element, is
compared by `ExactComparator`, and so is a `NamedTuple` or `AbstractSet` one: 1.0 when the two
values are equal, 0.0 otherwise, with no partial credit. A tuple is compared by its printed text, a
set by membership in any order. A set or numpy array inside a tuple is printed too, so a set's order
can follow `PYTHONHASHSEED`; declare a comparator if a tuple holds one. Two empty values match; an
empty value against `None` is a false negative. Set members compare by their text, keeping the type for non-strings. A string
subclass with the same text as a plain string can match it. Inside a tuple the printed
representation of each string is used, including strings in nested sets. In an untyped tuple or set, `1`, `1.0` and
`True` have different text. A typed field such as `Tuple[float, float]` converts its
members first, so `(1, 2)` matches `(1.0, 2.0)`.

For tolerance, declare a comparator: [`PointDistanceComparator`](#pointdistancecomparator) for
points, [`BBoxIoUComparator`](#bboxioucomparator) for boxes, or your own. A `Tuple[str, str]` loses
the partial credit its strings would get as separate `str` fields: `("Acme Corp", "NY")` against
`("Acme Corporation", "NY")` scores 0.0. Use two fields if each string needs it.

`"comparator": "auto"` in a Stickler config picks the same `ExactComparator`. A field typed `Any` or
`Sequence[int]` that names no comparator compares two tuples, or two sets, the same way, on a nested
model and in a list-of-models item too. With no comparator named, a tuple against a list or a set
scores 0.0. A tuple or set against a list scores 0.0 from `compare()` and `compare_with()` alike,
even with a comparator named. Inside a `List[Any]`, a tuple or set uses `ExactComparator` if no
comparator is declared; a tuple scores 0.0 against a set or a string element.

### Nested models: `StructuredModel` versus plain `BaseModel`

The `object` row above applies to a nested **`StructuredModel`**. A nested plain
`pydantic.BaseModel` is a different case, and the difference is worth knowing
because a plain model is what you already have if you are bringing a schema from
elsewhere.

| Nested annotation | How it is compared | Default comparator | Per-field detail |
|---|---|---|---|
| `StructuredModel` | recursively, field by field | each field's own | yes, one row per field |
| plain `BaseModel` | as one object, key by key | `ANLSStarComparator` | no |

A plain `BaseModel` carries no per-field comparison configuration, so there is
nothing to score per field and nothing to report per field. It gets the same
treatment a `Dict[...]` field gets, and for the same reason: the whole thing is
one object, judged key by key, with partial credit and no score clipping. The
elements of a `List[plain BaseModel]` get it too, so the two shapes agree.

Declaring a comparator overrides that default, exactly as it does for a `dict`.

### A different class is a false discovery

**The rule:** two objects of different classes are a false discovery, whatever
their attributes say. Identical field names and identical values do not make them
a match, because the class is part of a value's identity rather than metadata
about it. See
[Classification Logic](../../Advanced/classification-logic.md#objects-of-different-classes)
for the full statement.

**Where this is enforced**, for a plain `pydantic.BaseModel` and for the
elements of a list of them:

```python
Cat(name="rex")             vs  Dog(name="rex")         ->  0.0, fd=1   (not 1.0)
Base(a="x")                 vs  Sub(a="x")              ->  0.0, fd=1
StructuredShape(name="rex") vs  PlainShape(name="rex")  ->  0.0, fd=1
```

The last row is the mixed case: a `StructuredModel` on one side and a plain
`BaseModel` on the other are still two different classes, and one is not even the
same kind of model. Two `StructuredModel` instances of the **same** class are
unaffected and keep their per-field breakdown.

!!! warning "Two `StructuredModel` classes are not covered yet"

    `Pet` against `Cat` scores `0.0` with `fd=1` when both are plain
    `BaseModel`s, and `1.0` with `tp=1` when both are `StructuredModel`s.
    This is a current gap rather than a deliberate exception; annotate the field
    with a single model type if you need the guarantee today.

The class is part of the value's identity, not incidental to it. A correctly
annotated field never sees this, because pydantic refuses a `Dog` for an
`Optional[Cat]` field when the model is constructed. It applies where you
declared that more than one class is allowed (`Union[Cat, Dog]`, `Any`,
`object`), or where a subclass arrived for its base, which `Optional[Base]`
accepts.

Stickler warns once per field rather than raising, because which class arrives is
a property of the prediction, and raising would end a bulk run partway through.

!!! note "Rejected list elements are included in reports"

    A rejected pair contributes one `fd` in the confusion matrix and an indexed
    entry in `non_matches`. With `document_field_comparisons=True`, its row has
    `match=False` and `score=0.0`:

    ```
    [Plain(sku='a')]  vs  [Cat(sku='a')]     ->  fd=1,  non_matches: f[0]
    ```

    Both reports use the field's comparator and threshold for plain-model and
    primitive lists. Structured-model lists retain recursive matching and the
    element model's `match_threshold`.

### The annotation has to name the model

The object-grade default is read from the annotation, so a field that declares no
model type keeps the scalar default and is **refused** rather than scored:

| Annotation | Result |
|---|---|
| `Optional[LineItem]` | scored, key by key |
| `List[LineItem]` | scored, key by key |
| `Optional[Annotated[LineItem, Field(...)]]` | scored, key by key |
| `Optional[Any]`, `Optional[object]` | refused: `0.0`, `fd=1`, warning |
| `Union[LineItem, str]` | refused: `0.0`, `fd=1`, warning |
| `List[Any]` | refused: `0.0`, `fd=1`, warning |

`Annotated` does not change the answer, in any nesting or spelling. That is worth
stating because it is easy to reach by accident: `Field(description=...)` on an
optional field produces `Annotated[T, FieldInfo] | None`, and pydantic keeps the
wrapper on a union arm.

A nested `StructuredModel` is never refused by this rule, only by the class rule
above. It is scored by recursion, so the field's comparator is not what judges
it. In a mixed list, the plain elements are refused and the `StructuredModel`
elements are scored:

```python
items: Optional[List[Union[Cat, Note]]] = ComparableField()   # Note is a StructuredModel

[Cat("rex"), Note("a"), Note("b")]  vs  an identical copy  ->  tp=2, fd=1
```

Refusing looks harsh next to a number, but the number was worse. The scalar
default is edit distance over the model's rendered form, and the field names are
identical on both sides, so it cannot score low:

```
LineItem(quantity=2, unit_price=10.5, currency='USD')
  vs LineItem(quantity=9, unit_price=99.9, currency='EUR')   ->  0.8293
```

`0.8293` clears the default threshold, so every value being wrong was reported as
a **true positive**. A mapping in the same position has always been refused for
exactly this reason, and plain models now agree with mappings.

The warning names both remedies. Either name the model in the annotation:

```python
address: Optional[PlainAddress] = None          # scored
```

or declare the comparator, if the annotation genuinely has to stay open:

```python
payload: Optional[Any] = ComparableField(comparator=ANLSStarComparator())
```

To get field-by-field detail, declare the nested model as a `StructuredModel`:

```python
class Address(StructuredModel):                    # per-field detail
    city: str = ComparableField(threshold=0.9)
    postcode: str = ComparableField(comparator=ExactComparator())

class Invoice(StructuredModel):
    address: Address = ComparableField()
```

`stickler.evaluate()` does this for you: it wraps a plain `BaseModel` in a
generated `StructuredModel` with inferred comparators, so the zero-config path
scores nested models field by field without you declaring anything.

---

## Custom Comparators

You can create your own comparator by extending `BaseComparator`. The only requirement is implementing the `_compare` method, which takes two values and returns a float between 0.0 and 1.0.

### The BaseComparator Interface

`compare` is a template method: it applies the shared `None` policy, then delegates to `_compare`. You implement `_compare`; callers call `compare`.

Declare `threshold` as `Optional[float] = None` and put your default in
`DEFAULT_THRESHOLD`. That is what lets a threshold the caller named be told apart
from your class default, so `ComparableField(comparator=YourComparator(threshold=0.9))`
is honoured while a bare `YourComparator()` leaves the field on its own default.

A comparator that declares a concrete default instead (`threshold: float = 1.0`)
still works, and warns once. Stickler cannot then tell your default from a caller's
value, so it treats a threshold equal to your default as unset rather than
silently making the field stricter than either of you asked for.

!!! warning "Pass `threshold` straight through; do not resolve your default first"

    Changing the signature but keeping the old resolution is worse than not
    migrating at all:

    ```python
    # WRONG -- every bare construction now looks caller-named
    def __init__(self, threshold: Optional[float] = None):
        super().__init__(threshold if threshold is not None else 0.9)
    ```

    `BaseComparator` decides explicitness from what it receives, so this hands it
    `0.9` for a bare `YourComparator()`. The field adopts `0.9` as its verdict
    threshold with clipping on, and nothing warns, because from the inside it is
    indistinguishable from a caller who asked for `0.9`. Forward the parameter
    unchanged and put the default in `DEFAULT_THRESHOLD`:

    ```python
    DEFAULT_THRESHOLD = 0.9

    def __init__(self, threshold: Optional[float] = None):
        super().__init__(threshold=threshold)
    ```

Subclass `BaseComparator`, set `DEFAULT_THRESHOLD`, and accept
`threshold: Optional[float] = None` in your constructor. Pass `threshold`
unchanged to `super().__init__`. Implement `_compare(a, b) -> float` to return a
similarity score between `0.0` and `1.0`; neither argument is ever `None`.
See the [BaseComparator API reference](../../API-Reference/comparators.md#stickler.comparators.BaseComparator)
for the full interface.

`BaseComparator` also provides:

- `__call__` -- makes the comparator callable directly (delegates to `compare`).
- `binary_compare` -- converts the continuous similarity score to a `(tp, fp)` tuple based on the threshold.

### None Handling

Every comparator treats `None` uniformly: two `None` values are an exact match (`1.0`); a `None` compared against a present value is a non-match (`0.0`). `None` is a *missing* value and never equals an empty string, which is a *present but empty* one.

The policy lives in `BaseComparator.compare` and nowhere else. You don't write any `None`-handling code in your comparator -- by the time `_compare` runs, both arguments are guaranteed not to be `None`.

!!! warning "Implement `_compare`, not `compare`"
    Overriding `compare` directly bypasses the `None` policy and reintroduces exactly the divergence this design prevents. Implement `_compare`.

    A subclass of `BaseComparator` that does not implement `_compare` raises `TypeError` at construction. A subclass of a *concrete* comparator that supplies `compare` inherits `_compare` through the MRO, so it constructs — and emits a `UserWarning` at class definition, because its `compare` shadows the template method and can skip the `None` policy. If you are overriding `compare` deliberately, define `_compare` as well and the warning goes quiet.

### Example: Custom RegexComparator

```python
import re
from typing import Any, Optional
from stickler import BaseComparator

class RegexComparator(BaseComparator):
    """Comparator that checks if a value matches a reference regex pattern."""

    DEFAULT_THRESHOLD = 1.0

    def __init__(self, threshold: Optional[float] = None):
        super().__init__(threshold=threshold)

    def _compare(self, pattern: Any, value: Any) -> float:
        # pattern and value are never None here -- BaseComparator handles that.
        try:
            return 1.0 if re.fullmatch(str(pattern), str(value)) else 0.0
        except re.error:
            return 0.0
```

Use it like any built-in comparator:

```python
from stickler import StructuredModel, ComparableField

class PhoneRecord(StructuredModel):
    phone: str = ComparableField(
        comparator=RegexComparator(),
        threshold=1.0
    )
```

### Use it from JSON

A JSON Schema or Stickler config names comparators as strings. Register yours before loading one that uses it, or the import raises `Unknown comparator`:

```python
from stickler.structured_object_evaluator.models.comparator_registry import register_comparator

register_comparator("RegexComparator", RegexComparator)

PhoneRecord = StructuredModel.from_json_schema({
    "type": "object",
    "properties": {
        "phone": {"type": "string", "x-aws-stickler-comparator": "RegexComparator"}
    },
})
```

---

## Next Steps

For a deep dive into the three AI-powered comparators (SemanticComparator, BERTComparator, and LLMComparator), see [LLM-as-a-Judge Comparators](llm-as-a-judge.md).
