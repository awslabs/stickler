---
description: "Pick the right comparator for each field: IDs, numbers, dates, text and more."
---

# Comparators

A comparator measures how similar two values are, from 0 (completely different) to 1 (the same). There's one for each kind of data, because a small difference means something else in an invoice number than it does in a comment.

This page helps you pick a comparator for each field. If you pass a plain Pydantic model to `stickler.evaluate()`, Stickler has already picked them, and you only need this page to change one.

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
    num -->|"No, money with<br/>its currency"| Currency["CurrencyComparator"]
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
| Amount of money written with its currency | [`CurrencyComparator`](#currencycomparator) |
| Angle | [`AngleComparator`](#anglecomparator) |
| Date | [`DateComparator`](date-comparator.md) |
| Phone number | [`PhoneComparator`](#phonecomparator) |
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
| [**LevenshteinComparator**](#levenshteincomparator) | Names, addresses, text with typos | Instant | No | Continuous (0.0 to 1.0) |
| [**NumericComparator**](#numericcomparator) | Prices, quantities, measurements | Instant | No | Binary (0.0 or 1.0) |
| [**CurrencyComparator**](#currencycomparator) | Amounts of money with their currency | Instant | No | Binary (0.0 or 1.0) |
| [**AngleComparator**](#anglecomparator) | Heading, yaw, orientation | Instant | No | Binary (0.0 or 1.0) |
| [**DateComparator**](date-comparator.md) | Date fields with mixed formats, partial dates, ranges | Instant | No | Continuous (0.0 to 1.0) |
| [**PhoneComparator**](#phonecomparator) | Phone numbers in any format | Instant | No | Binary (0.0 or 1.0) |
| [**FuzzyComparator**](#fuzzycomparator) | Flexible text, descriptions, reordered tokens | Fast | No | Continuous (0.0 to 1.0) |
| [**BBoxIoUComparator**](#bboxioucomparator) | Bounding boxes, spatial localization | Instant | No | Continuous (0.0 to 1.0) |
| [**PointDistanceComparator**](#pointdistancecomparator) | 2D or 3D positions, keypoints | Instant | No | Continuous (0.0 to 1.0) |
| [**ANLSStarComparator**](#anlsstarcomparator) | Dicts and nested structures whose keys you do not declare | Moderate | No | Continuous (0.0 to 1.0) |
| [**SemanticComparator**](#semanticcomparator) | Meaning-based text similarity | Moderate | Yes (Bedrock) | Continuous (0.0 to 1.0) |
| [**BERTComparator**](#bertcomparator) | Contextual semantic similarity | Moderate | No (runs locally) | Continuous (0.0 to 1.0) |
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
| `threshold` | `None` | The field's cutoff when the field sets none. The class default is used only by `binary_compare()`. |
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
| `threshold` | `None` | The field's cutoff when the field sets none. The class default is used only by `binary_compare()`. |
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
| `threshold` | `None` | The field's cutoff when the field sets none. The class default is used only by `binary_compare()`. |
| `normalize` | `True` | Strip whitespace and lowercase before comparison |

---

### NumericComparator

Extracts numeric values from strings or numbers and compares them with configurable tolerance. Handles currency symbols, commas, and accounting notation (e.g., `(123)`, `$(123)` or `(123) USD` for negative values). The dot of a currency abbreviation is not a decimal point: `"Rs. 1,250.00"` reads 1250.00. A value that is exactly a number in scientific notation, such as `"1.5E+3"` or a `Decimal` that `str()` writes that way, reads as that number when its exponent has at most five digits. Returns 1.0 if the difference is at most the tolerance, 0.0 otherwise.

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
| `threshold` | `None` | The field's cutoff when the field sets none. The class default is used only by `binary_compare()`. |
| `relative_tolerance` | `0.0` | Largest relative difference that still matches (e.g., `0.1` = 10%) |
| `absolute_tolerance` | `0.0` | Largest absolute difference that still matches (e.g., `0.01` for cents) |
| `tolerance` | `None` | Alias for `absolute_tolerance` (backward compatibility) |
| `strip_units` | `True` | Compare only the number and ignore what stands beside it. With `False`, a value with anything beside the number reads as no number |

**Units and currencies are ignored by default:** `"10 kg"` matches `"10 lb"`, and `"100 USD"` matches `"100 EUR"`. The digit of a unit after the number is ignored too: `"50 m2"` matches `"50 m²"`. Set `strip_units=False` when the field must hold the number alone. `"10 kg"` then scores 0.0 against anything, even `"10 kg"`. A sign, separators and accounting parentheses belong to the number, so `"(1,250.00)"` still reads -1250.00, but a space between digits does not (`"1 250"`). To compare an amount together with its currency, use [`CurrencyComparator`](#currencycomparator).

---

### CurrencyComparator

Compares an amount of money and its currency. Returns 1.0 if the amounts are within the tolerance and the currencies can be the same one, 0.0 otherwise. The currency is an ISO 4217 code or a symbol, before or after the amount.

**Which of the two to use:**

| Comparison | `NumericComparator` | `CurrencyComparator` |
|---|---|---|
| `"$1,250.00"` and `"€1,250.00"` | 1.0 | 0.0 |
| `"$1,250.00"` and `"1250.00"` | 1.0 | 0.0 |
| `"$100"` and `"100 CAD"` | 1.0 | 1.0: `$` is also the Canadian dollar |
| `"1.250,00 €"` and `"EUR 1250"` | 0.0 | 1.0 |
| `"Total: $100"` and `"$100"` | 1.0 | 0.0: other text beside the amount |

- Use `CurrencyComparator` for a `str` field that holds the amount as printed, with its currency.
- Use `NumericComparator` for a `float` or `Decimal` field, for an amount whose currency is in another field, and for counts and measurements. To score amount and currency separately, use a nested model with two fields.

```python
from stickler import ComparableField, CurrencyComparator, StructuredModel

class Invoice(StructuredModel):
    total: str = ComparableField(
        comparator=CurrencyComparator(absolute_tolerance=0.01)
    )
```

**Key parameters:**

| Parameter | Default | Description |
|---|---|---|
| `threshold` | `None` | The field's cutoff when the field sets none. The class default is used only by `binary_compare()`. |
| `relative_tolerance` | `0.0` | Largest relative difference of the amounts that still matches |
| `absolute_tolerance` | `0.0` | Largest absolute difference of the amounts that still matches |
| `decimal_separator` | `"."` | `"."` or `","`: how to read a point or comma that could be either. `"1.250"` is 1.25 by default and 1250 with `","`. `"1.250,00"` needs no setting |

Nothing is converted between currencies. A label, a second number or the `M` of `"$5M"` makes a value unreadable, and so does a minus sign after the number. An unreadable value scores 0.0 against a readable one, and two unreadable strings match only when they are the same text.

If you set both tolerances, a value matches when it is within either one. The relative difference is measured against the ground truth. If the ground truth is zero, `relative_tolerance` is compared with the prediction's absolute value.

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
| `threshold` | `None` | The field's cutoff when the field sets none. The class default is used only by `binary_compare()`. |
| `max_angular_difference` | `0.0` | Largest difference that matches, in `angle_unit`; must be less than half a turn |
| `angle_unit` | `"degrees"` | `"degrees"` or `"radians"`, for inputs and tolerance |

---

### DateComparator

Parses both sides as dates (or date ranges) using `python-dateutil` and scores surface-form differences as `1.0`, with configurable options for year-less dates, reduced precision, range comparisons, ambiguous numeric dates, and day tolerance. For parameters, examples, and corner cases, see the [DateComparator page](date-comparator.md).

---

### PhoneComparator

Parses both sides with libphonenumber and compares the number, so `"206-555-0100"`, `"(206) 555-0100"` and `"+1-206-555-0100"` are equal and a one-digit change is not. Numbers without a country code are read in `region` (default `"US"`). A number that is not valid for its region, such as one with a 555 area code (`"555-123-4567"`), falls back to exact string comparison.

```python
from stickler import ComparableField, PhoneComparator, StructuredModel

class Contact(StructuredModel):
    phone: str = ComparableField(comparator=PhoneComparator(region="US"))
```

| Parameter | Default | Description |
|---|---|---|
| `threshold` | `None` | As for every comparator |
| `region` | `"US"` | ISO country for numbers with no `+` prefix |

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
| `threshold` | `None` | The field's cutoff when the field sets none. The class default is used only by `binary_compare()`. |
| `method` | `"ratio"` | Matching method: `"ratio"`, `"partial_ratio"`, `"token_sort_ratio"`, or `"token_set_ratio"` |
| `normalize` | `True` | Strip whitespace and lowercase before comparison |

**Matching methods explained:**

- `ratio`: Indel similarity normalized by combined length, via RapidFuzz's `fuzz.ratio`. It differs from `LevenshteinComparator`, which also counts substitutions and normalizes by the longer string ("kitten" vs "sitting": 0.62 vs 0.57).
- `partial_ratio`: Finds the best partial match within the longer string. Good when one value is a substring of the other.
- `token_sort_ratio`: Splits strings into tokens, sorts them, then compares. Handles reordered words (e.g., "John Smith" vs "Smith John").
- `token_set_ratio`: Splits into token sets, comparing the intersection and remainder. Handles extra or missing words.

---

### ANLSStarComparator

Scores a dict or nested structure whose keys you did not declare, giving partial credit instead of whole-object equality (`0.0` or `1.0`). Keys are aligned by name and normalized over the union of both key sets, and list elements are paired by best fit. Every leaf is compared as text, so declare a nested [`StructuredModel`](../../API-Reference/models.md#stickler.structured_object_evaluator.models.structured_model.StructuredModel){:target="_blank"} when you know the keys and want per-field comparators or type-aware scoring. See the `ANLSStarComparator` docstring in [`src/stickler/comparators/anls.py`](https://github.com/awslabs/stickler/blob/main/src/stickler/comparators/anls.py) for `leaf_threshold` length-scaling examples and performance notes.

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
| `threshold` | `None` | The field's cutoff when the field sets none. The class default is used only by `binary_compare()`. |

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
| `threshold` | `None` | The field's cutoff when the field sets none. The class default is used only by `binary_compare()`. |

---

### SemanticComparator

Uses AWS Bedrock Titan embeddings to generate vector representations of text, then computes cosine similarity. Captures meaning rather than surface-level string similarity.

**When to use:** Text fields where meaning matters more than exact wording. See [Semantic and LLM Comparators](llm-as-a-judge.md) for a detailed guide.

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
| `threshold` | `None` | The field's cutoff when the field sets none. The class default is used only by `binary_compare()`. |
| `model_id` | `"amazon.titan-embed-text-v2:0"` | Bedrock embedding model ID |
| `sim_function` | `"cosine_similarity"` | Similarity function to use |
| `embedding_function` | `None` | Optional custom embedding function (bypasses Bedrock) |

!!! note "Dependency"
    SemanticComparator needs the `semantic` extra: `pip install "stickler-eval[semantic]"`

---

### BERTComparator

Uses the BERTScore metric (via the `evaluate` library) to calculate contextual semantic similarity. Returns the F1 score component of BERTScore as the similarity measure. It runs on your machine and makes no API calls.

**When to use:** Text fields where you need semantic understanding without cloud dependencies. See [Semantic and LLM Comparators](llm-as-a-judge.md) for a detailed guide.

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
| `threshold` | `None` | The field's cutoff when the field sets none. The class default is used only by `binary_compare()`. |

The default model is `distilbert-base-uncased`, loaded globally via the `evaluate` library.

!!! note "Dependency"
    BERTComparator needs the `bert` extra: `pip install "stickler-eval[bert]"`

---

### LLMComparator

Uses a Large Language Model (via AWS Bedrock and the `strands-agents` library) to perform intelligent semantic comparisons. The LLM receives both values and optional evaluation guidelines, then returns a binary equivalence judgment as a structured `true`/`false` verdict: 1.0 for `true`, otherwise 0.0. On a model without structured output, it scores 1.0 only when the normalized text reply is exactly `true` (with a `UserWarning` when the reply is neither `true` nor `false`). See [LLM-as-a-Judge](llm-as-a-judge.md#llmcomparator) for the exact rule. This is the most flexible comparator but also the most expensive.

**When to use:** Complex comparisons that require reasoning, domain-specific logic, or understanding of abbreviations and conventions. See [Semantic and LLM Comparators](llm-as-a-judge.md) for a detailed guide.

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
| [`PhoneComparator`](#phonecomparator) | Decimal digits in other scripts: `"+٩٧١ ٥٠ ١٢٣ ٤٥٦٧"`, `"+۹۷۱ ۵۰ ۱۲۳ ۴۵۶۷"`, `"+९७१ ५० १२३ ४५६७"`, `"+৯৭১ ৫০ ১২৩ ৪৫৬৭"` and `"＋９７１ ５０ １２３ ４５６７"` all score `1.0` against `"+971 50 123 4567"` | A different number, such as `"+٩٧١ ٥٠ ١٢٣ ٤٥٦٨"`. A direction mark inside the number, such as U+200F in `"+٩٧١\u200f ٥٠ ١٢٣ ٤٥٦٧"`; a mark at the start or end scores `1.0`. A plus sign that right-to-left extraction moved to the end, as in `"٩٧١ ٥٠ ١٢٣ ٤٥٦٧+"` |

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
- **Amounts, dates and phone numbers:** `NumericComparator`,
  `CurrencyComparator`, `DateComparator` and `PhoneComparator` read digits in other scripts. Dates need English month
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

Schema-path default comparators and thresholds live in [Dynamic Model Creation](../../Advanced/dynamic-models.md#default-comparators-and-thresholds). For hand-authored `ComparableField()` defaults on tuples and sets, see below.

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

`"comparator": "auto"` in a Stickler config picks the same `ExactComparator`. A field typed `Any`
that names no comparator compares two tuples, or two sets, the same way, on a nested
model and in a list-of-models item too. With no comparator named, a tuple against a list or a set
scores 0.0. A tuple or set against a list scores 0.0 from `compare()` and `compare_with()` alike,
even with a comparator named. Inside a `List[Any]`, a tuple or set uses `ExactComparator` if no
comparator is declared; a tuple scores 0.0 against a set or a string element.

`explain()` reports when two tuples, or two sets, are compared exactly. The `why` list of an `Any` or
`List[Any]` field that names no comparator ends with a `value:tuple|set -> ExactComparator per value` line. A field that declares a
comparator has no such line, because its comparator scores every pair.

A `Sequence[int]` field, or any other `Sequence[...]`, stores a tuple as a list, so it is scored element by
element exactly as a `List[int]` field is. The order of the elements does not matter, and a tuple can match
a list. If the order matters, annotate the field as a `Tuple`.

Nested `BaseModel` fields and dicts default to ANLS\*; nested `StructuredModel` fields are scored field by field. A plain model in a field annotated `Any`, `object`, `List[Any]`, or a union with any member besides the model and `None` (such as `Union[LineItem, str]`), scores `0.0` (`fd=1`) and warns. Annotate the field `LineItem` or `Optional[LineItem]`, or declare `ANLSStarComparator`. See [Classification Logic](../../Advanced/classification-logic.md).

Two models of different classes are a false discovery (`0.0`, `fd=1`) whatever their values, for plain models
and `StructuredModel`s alike. See [Objects of different classes](../../Advanced/classification-logic.md#objects-of-different-classes).

---

## Custom Comparators

You can create your own comparator by extending `BaseComparator`. The only requirement is implementing the `_compare` method, which takes two values and returns a float between 0.0 and 1.0.

### The BaseComparator Interface

`compare` is a template method: it applies the shared `None` policy, then delegates to `_compare`. You implement `_compare`; callers call `compare`.

Subclass `BaseComparator`, set `DEFAULT_THRESHOLD`, accept `threshold: Optional[float] = None` in `__init__`, and pass `threshold` unchanged to `super().__init__`:

```python
class YourComparator(BaseComparator):
    DEFAULT_THRESHOLD = 0.9

    def __init__(self, threshold: Optional[float] = None):
        super().__init__(threshold=threshold)

    def _compare(self, a: Any, b: Any) -> float:
        ...
```

Pass `threshold` straight through without resolving `DEFAULT_THRESHOLD` first, or `BaseComparator` cannot tell a caller-supplied threshold from your class default. Implement `_compare(a, b) -> float` to return a similarity score between `0.0` and `1.0`; neither argument is ever `None`. See the [BaseComparator API reference](../../API-Reference/comparators.md#stickler.comparators.BaseComparator) for the full interface.

`BaseComparator` also provides:

- `__call__`: makes the comparator callable directly (delegates to `compare`).
- `binary_compare`: converts the continuous similarity score to a `(tp, fp)` tuple based on the threshold.

### None Handling

Every comparator treats `None` uniformly: two `None` values are an exact match (`1.0`); a `None` compared against a present value is a non-match (`0.0`). `None` is a *missing* value and never equals an empty string, which is a *present but empty* one.

The policy lives in `BaseComparator.compare` and nowhere else. You don't write any `None`-handling code in your comparator. By the time `_compare` runs, both arguments are guaranteed not to be `None`.

!!! warning "Implement `_compare`, not `compare`"
    Overriding `compare` directly bypasses the `None` policy and reintroduces exactly the divergence this design prevents. Implement `_compare`.

    A subclass of `BaseComparator` that does not implement `_compare` raises `TypeError` at construction. A subclass of a *concrete* comparator that supplies `compare` inherits `_compare` through the MRO, so it constructs, but emits a `UserWarning` at class definition, because its `compare` shadows the template method and can skip the `None` policy. If you are overriding `compare` deliberately, define `_compare` as well and the warning goes quiet.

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
        # pattern and value are never None here: BaseComparator handles that.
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

For a deep dive into the three AI-powered comparators (SemanticComparator, BERTComparator, and LLMComparator), see [Semantic and LLM Comparators](llm-as-a-judge.md).
