"""`field_comparisons` reads the dispatcher's verdict for a pair it cannot compare.

`ComparisonDispatcher._not_comparable` scores a pair whose types do not match
as one false discovery at 0.0. `FieldComparisonCollector` judged the same pair
on its own, from `raw_score >= threshold` alone. At `threshold=0.0` that holds
for 0.0, so the row said `match: True, reason "above threshold (0.000 >= 0.0)"`
while the confusion matrix said FD (#509).

The docs promise that a threshold of 0.0 makes every *compared* pair a true
positive. A pair that cannot be compared is not compared, so the two outputs
agree on FD / `match: False` with a reason that says so. The collector no longer
re-derives the verdict when the dispatcher has already made one.
"""

import warnings
from typing import Any

import pytest

from stickler import ComparableField, StructuredModel


def _compare(gt, pred, threshold: float = 0.0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the zero-threshold UserWarning

        class Model(StructuredModel):
            v: Any = ComparableField(threshold=threshold)

        return Model(v=gt).compare_with(
            Model(v=pred),
            include_confusion_matrix=True,
            document_field_comparisons=True,
        )


def test_the_issue_reproducer_agrees_with_the_confusion_matrix():
    result = _compare("abc", [1])

    overall = result["confusion_matrix"]["fields"]["v"]["overall"]
    assert (overall["tp"], overall["fd"]) == (0, 1)
    row = result["field_comparisons"][0]
    assert row["match"] is False
    assert row["reason"] == "not comparable"
    assert row["score"] == pytest.approx(0.0)


def test_a_zero_score_that_was_compared_is_still_a_match_at_zero_threshold():
    # A pair the comparator scores 0.0 is compared, so at threshold 0.0 it is a
    # true positive; only a pair that cannot be compared is an FD.
    result = _compare("abc", "xyz")

    overall = result["confusion_matrix"]["fields"]["v"]["overall"]
    assert overall["tp"] == 1
    row = result["field_comparisons"][0]
    assert row["match"] is True
    assert row["reason"] == "above threshold (0.000 >= 0.0)"


def test_a_not_comparable_pair_at_a_positive_threshold_says_not_comparable():
    # Above 0.0 the old verdict happened to agree (0.0 < threshold), but the
    # reason described a comparison that never ran.
    result = _compare("abc", [1], threshold=0.5)

    row = result["field_comparisons"][0]
    assert row["match"] is False
    assert row["reason"] == "not comparable"


def test_a_below_threshold_pair_keeps_its_reason():
    result = _compare("abc", "abd", threshold=0.9)

    row = result["field_comparisons"][0]
    assert row["match"] is False
    assert row["reason"] == "below threshold (0.667 < 0.9)"
