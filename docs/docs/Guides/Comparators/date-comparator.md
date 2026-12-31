---
title: Date Comparator
description: "Compare dates in different formats, partial dates and date ranges."
---

# DateComparator

Deterministic, non-LLM comparator for date fields. Parses both sides into `datetime` objects (or date ranges) using `python-dateutil`, normalizing surface-form differences while keeping genuinely ambiguous or mismatched dates at `0.0` unless relaxed by configuration. For the full catalog, see the [comparators index](README.md).

---

## TL;DR

```python
from stickler.comparators import DateComparator
from stickler import StructuredModel, ComparableField

class Invoice(StructuredModel):
    invoice_date: str = ComparableField(
        comparator=DateComparator(),
        threshold=1.0,
    )
```

Set the threshold on the field or on the comparator; the field wins if both are set. Standalone check:

```python
DateComparator().compare("2025-01-01", "Jan 1, 2025")   # 1.0
```

By default, surface-form differences score `1.0`, while missing years, reduced-precision mismatches (`Jan 2024` vs `Jan 1, 2024`), and a date against text that isn't a date score `0.0`. If neither side is a date, the same text on both sides scores `1.0`, so copying `VARIOUS` or `ASAP` correctly counts as a match.

---

## What it handles at a glance

| Ground truth | Prediction | Score | Handles |
|---|---|---|---|
| `2025-01-01` | `Jan 1, 2025` | `1.0` | [surface-form variation](#surface-form-variation) |
| `2/1/2016` | `02/01/16` | `1.0` | [zero-padding + year format](#surface-form-variation) |
| `Mon 10/24/16` | `10/24/16` | `1.0` | [weekday prefix](#surface-form-variation) |
| `Oct 24` | `10/24` | `1.0` | [both sides year-less](#missing-years) |
| `11/03` | `11/03/2012` | `0.7`* | [year hallucination](#missing-years) |
| `Jan 2024` | `Jan 1, 2024` | `0.0`* | [reduced precision](#reduced-precision) |
| `10/28/16` | `10/24/16 to 10/30/16` | varies | [range-vs-single](#range-comparisons) |
| `10/24/16 to 10/30/16` | `10/24/2016 - 10/30/2016` | `1.0` | [range-vs-range](#range-comparisons) |
| `01/02/2025` | `Jan 2, 2025` | `1.0` | [ambiguous numeric dates](#ambiguous-numeric-dates) |
| `2025-01-01` | `2025-01-02` | `1.0`* | [tolerance windows](#tolerance) |
| `10/24/2016` | `10/45AM` | `0.0` | [time-only / corrupted input](#corner-cases) |
| `2025-01-01` | `''` or `None` | `0.0` | [empty input](#corner-cases) |

*Starred rows depend on configuration. See the linked sections.

---

## Configuration Reference

| Parameter | Type | Default | Purpose |
|---|---|---|---|
| `tolerance` | `timedelta`, `int`, or `float` | `None` (→ `timedelta(0)`, same calendar day) | Allowed difference for same-day comparisons. Numeric inputs are days. Single dates only. |
| `dayfirst` | `Optional[bool]` | `None` | Interpretation of ambiguous numeric dates. `None` tries both and takes the better score. |
| `allow_partial_year` | `bool` | `False` | If `True`, year-less ↔ year-bearing pairs with matching m/d score `0.7`. |
| `range_mode` | `"strict"` \| `"reject"` \| `"contains"` \| `"graded"` | `"graded"` | How range comparisons score. |
| `precision_mode` | `"exact"` \| `"gt_loose"` \| `"overlap"` | `"exact"` | How month/day resolution mismatches score (`Jan 2024` vs `Jan 1, 2024`). |

`threshold` is forwarded unchanged to `BaseComparator` (see [Comparators](README.md#where-the-threshold-comes-from)). Non-default parameters round-trip via `comparator.config` and `x-aws-stickler-comparator-config` in JSON schemas:

```json
{
  "type": "string",
  "x-aws-stickler-comparator": "DateComparator",
  "x-aws-stickler-comparator-config": {
    "allow_partial_year": true,
    "range_mode": "contains",
    "precision_mode": "gt_loose",
    "tolerance": 1
  }
}
```

---

## Surface-form variation

Same calendar day, written differently. All of these score `1.0` with defaults:

| Ground truth | Prediction | Notes |
|---|---|---|
| `2025-01-01` | `Jan 1, 2025` | Different format, same date |
| `2025-01-01` | `January 1, 2025` | Full month name |
| `10/24/2016` | `10/24/16` | Two-digit vs four-digit year |
| `2/1/2016` | `02/01/2016` | Zero-padding |
| `2/1/2016` | `02/01/16` | Mixed pad + year format |
| `Mon 10/24/16` | `10/24/16` | Day-of-week prefix |
| `Monday October 24, 2016` | `10/24/16` | Long weekday + named month |
| `Oct. 24, 2016` | `October 24 2016` | Punctuation, abbreviation |
| `2016-10-24` | `10/24/16` | ISO vs slash |
| `24/10/2016` | `10/24/16` | EU vs US (day=24 disambiguates) |

Two-digit years follow `python-dateutil`'s sliding 50-year window centered on the current year; write four-digit years upstream if you need a fixed cutoff.

---

## Missing years

### Both sides lack a year

Always scores `1.0` when month and day match, regardless of `allow_partial_year`:

| Ground truth | Prediction | Score |
|---|---|---|
| `Oct 24` | `10/24` | `1.0` |
| `Nov 4` | `11/4` | `1.0` |
| `Oct 24` | `Oct 25` | `0.0` (m/d differ) |

### One side has a year, the other doesn't

Controlled by `allow_partial_year` (default `False`). Set `allow_partial_year=True` when your ground truth is year-less or you want partial credit (`0.7`) for matching month and day:

| Ground truth | Prediction | `allow_partial_year=False` | `allow_partial_year=True` |
|---|---|---|---|
| `11/03` | `11/03/2012` | `0.0` | `0.7` |
| `Nov 4 2016` | `11/4` | `0.0` | `0.7` |
| `Oct 24` | `10/25/16` | `0.0` | `0.0` (m/d differ) |

---

## Reduced precision

Dates can be written at different resolutions: `2024` (year), `Jan 2024` (month), `Jan 1, 2024` (day). `precision_mode` controls cross-resolution pairs (same-resolution pairs are unaffected). The **first argument to `compare` is treated as ground truth**, which makes `gt_loose` directional.

| Ground truth | Prediction | `exact` (default) | `gt_loose` | `overlap` |
|---|---|---|---|---|
| `Jan 2024` | `Jan 1, 2024` (pred finer) | `0.0` | `1.0` | `1.0` |
| `Jan 1, 2024` | `Jan 2024` (pred coarser) | `0.0` | `0.0` | `1.0` |
| `2024` | `2024-06-15` (pred finer) | `0.0` | `1.0` | `1.0` |
| `2024` | `2024` (same resolution) | `1.0` | `1.0` | `1.0` |
| `Jan 2024` | `Feb 2024` (value differs) | `0.0` | `0.0` | `0.0` |
| `Jan 2024` | `Feb 1, 2024` (finer, disagrees) | `0.0` | `0.0` | `0.0` |

- `exact` (default): both sides must specify the same fields.
- `gt_loose`: prediction may be finer than ground truth, not coarser.
- `overlap`: either side may be coarser if they agree on all shared fields.

`precision_mode` runs before `allow_partial_year` and range scoring; if the resolution gate fails, the score is `0.0`.

---

## Range comparisons

A range is any string with `' to '`, `' through '`, or `' - '` (with spaces) splitting two parsable dates. When both endpoints specify a month but only one specifies a year, as in `Jan 15 - Jan 20, 2024`, the other date takes that year (or the adjacent year if the range crosses New Year). Ranges that omit a month from one endpoint as well, such as `10 - 20 March 2024`, are not supported by this year-sharing rule. For ambiguous numeric ranges that write the year once, set `dayfirst` explicitly to select the intended date order.

### Modes at a glance

| Case | `strict` | `reject` | `contains` | `graded` (default) |
|---|---|---|---|---|
| Same-day single vs single | `1.0` | `1.0` | `1.0` | `1.0` |
| Single inside range | `0.0` | `0.0` | `1.0` | `0.5` |
| Single outside range | `0.0` | `0.0` | `0.0` | `0.0` |
| Both ranges, endpoints exact | `1.0` | `0.0` | `1.0` | `1.0` |
| Both ranges, partial overlap | `0.0` | `0.0` | `0.0` | Jaccard |
| Both ranges, no overlap | `0.0` | `0.0` | `0.0` | `0.0` |
| `X to X` vs `X` (degenerate range) | `1.0` (collapses) | `0.0` (no collapse) | `1.0` (collapses) | `1.0` (collapses) |

- **`strict`**: shape must match; range-vs-range requires exact endpoints.
- **`reject`**: any range input scores `0.0` (single-day ranges do not collapse).
- **`contains`**: single-in-range scores `1.0`; range-vs-range requires exact endpoints.
- **`graded`** (default): single-in-range scores `0.5`; range-vs-range uses inclusive day-level Jaccard overlap (`overlap_days / union_days`).

### Composing with `allow_partial_year`

When year-presence differs, `allow_partial_year=True` multiplies the base range score by `0.7` and compares in `(month, day)` space (including year-boundary wrap-around such as `Dec 20 to Jan 5`):

| Ground truth | Prediction | `range_mode` | `allow_partial_year=False` | `allow_partial_year=True` |
|---|---|---|---|---|
| `Oct 28` | `10/24/16 to 10/30/16` | `contains` | `0.0` | `0.7` |
| `Oct 28` | `10/24/16 to 10/30/16` | `graded` | `0.0` | `0.35` |
| `Oct 28` | `10/24/16 to 10/30/16` | `strict` | `0.0` | `0.0` |
| `Oct 24 to Oct 30` | `10/24/16 to 10/30/16` | `graded` | `0.0` | `0.7` |
| `Dec 25` | `Dec 20, 2024 to Jan 5, 2025` | `contains` | `0.0` | `0.7` |

### Composing with `precision_mode`

`precision_mode` gates ranges before range scoring runs:

| Ground truth | Prediction | `range_mode` | `exact` (default) | `gt_loose` | `overlap` |
|---|---|---|---|---|---|
| `Jan 2024` | `1/1/2024 to 1/31/2024` | `contains` | `0.0` | `1.0` | `1.0` |
| `Jan 2024 to Mar 2024` | `1/1/2024 to 3/1/2024` | `graded` | `0.0` | `1.0` | `1.0` |
| `10/28/16` | `10/24/16 to 10/30/16` | `graded` | `0.5` | `0.5` | `0.5` |

---

## Ambiguous numeric dates

With `dayfirst=None` (default), both month-first and day-first readings are tried and the better-matching score is returned:

| Ground truth | Prediction | Score |
|---|---|---|
| `01/02/2025` | `Jan 2, 2025` | `1.0` (month-first matches) |
| `01/02/2025` | `Feb 1, 2025` | `1.0` (day-first matches) |
| `01/02/2025` | `01/02/2025` | `1.0` |
| `2025-02-01` | `01/02/2025` | `1.0` (ISO pins Feb 1) |
| `10/03/16` | `03/10/16` | `0.0` (no consistent reading) |

Set `dayfirst=True` (EU) or `dayfirst=False` (US) to enforce one convention. Year-first strings (`2025-01-01`, `2025/01/01`) and named months always parse unambiguously regardless of `dayfirst`.

---

## Tolerance

`tolerance` accepts a `timedelta`, `int` (days), or `float` (days) for year-bearing single dates:

```python
DateComparator(tolerance=1).compare("2025-01-01", "2025-01-02")          # 1.0 (1 calendar day)
DateComparator(tolerance=1.5).compare("2025-01-01 00:00", "2025-01-02 12:00")  # 1.0 (36 hours)
```

- **Whole-day tolerance** (`0`, `1`, `2`, …) floors both sides to their calendar day, ignoring intra-day times.
- **Sub-day tolerance** (e.g. `1.5` = 36h) compares actual timestamps without flooring.
- Tolerance does not apply to year-less pairs (m/d match is exact, covered by `allow_partial_year`) or ranges.

---

## Corner Cases

| Input / Case | Behavior |
|---|---|
| `None` vs `None` | `1.0`; `None` vs present date → `0.0` |
| `''` or `'   '` vs date | `0.0` (whitespace-only is empty) |
| The same text on both sides, not a date (`VARIOUS` vs `Various`) | `1.0`, ignoring case and extra spaces. Different text scores `0.0`. |
| Time-only (`12:30 PM`, `10/45AM`) vs date | `0.0` (lacks month/day specificity) |
| Corrupted / >256 chars (`'07/17/ 6'`, `'11/0316'`) vs date | `0.0`; validate upstream if you need to detect it. |
| Malformed / reversed range (`'10/24/16 to '`, `' - 10/24/16'`, `'10/30/16 to 10/24/16'`) vs date | `0.0` (not re-read as a single date) |
| Unspaced range (`'10/24/16-10/30/16'`) vs date | `0.0` (bare `-` needs surrounding spaces; ISO `2025-01-01` is safe) |
| Degenerate range (`'10/24/16 - 10/24/16'`) | Collapses to single date (except under `range_mode="reject"`) |
| Native `date` / `datetime` objects | Accepted on either side; always treated as year-bearing |
| Timezones | Both aware → normalized to UTC; one naive + one aware → naive read on aware side's calendar |

---

## Extending the comparator

To change parsing or scoring, subclass `DateComparator` and override `_compare`. Other underscore methods are private and may change.

---

## See also

- [Comparators index](README.md)
- [Customizing Your Evaluation](../Evaluation/README.md): how `threshold`, `weight`, and `clip_under_threshold` interact at `ComparableField`.
