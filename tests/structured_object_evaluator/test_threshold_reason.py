"""One reason text per threshold verdict, showing the real score (#462)."""

from typing import Optional

import pytest

from stickler import ComparableField, StructuredModel
from stickler.comparators.base import BaseComparator
from stickler.structured_object_evaluator.models.threshold_helper import (
    ThresholdHelper,
)

# 0.7 + 0.1 is 0.7999999999999999: under 0.8, but inside the 1e-10 allowance.
NEAR = 0.7 + 0.1
TOLERANCE_REASON = "within threshold tolerance (0.7999999999999999 vs 0.8)"


class NearComparator(BaseComparator):
    def _compare(self, left, right):
        return NEAR


class Flat(StructuredModel):
    name: str = ComparableField(comparator=NearComparator(), threshold=0.8)


class Outer(StructuredModel):
    inner: Optional[Flat] = None


class Listed(StructuredModel):
    names: list[str] = ComparableField(comparator=NearComparator(), threshold=0.8)


class Items(StructuredModel):
    items: list[Flat]


def _rows(gt, pred):
    return gt.compare_with(
        pred, include_confusion_matrix=True, document_field_comparisons=True
    )["field_comparisons"]


@pytest.mark.parametrize(
    "gt, pred",
    [
        pytest.param(Flat(name="a"), Flat(name="b"), id="top-level field"),
        pytest.param(
            Outer(inner=Flat(name="a")),
            Outer(inner=Flat(name="b")),
            id="nested-model field",
        ),
        pytest.param(Listed(names=["a"]), Listed(names=["b"]), id="list item"),
        pytest.param(
            Items(items=[Flat(name="a")]),
            Items(items=[Flat(name="b")]),
            id="list-of-models field",
        ),
    ],
)
def test_a_score_inside_the_allowance_gets_the_same_reason_everywhere(gt, pred):
    (row,) = _rows(gt, pred)

    assert row["match"] is True
    assert row["reason"] == TOLERANCE_REASON


@pytest.mark.parametrize(
    "is_match, score, expected",
    [
        (True, 1.0, "exact match"),
        (True, 0.9, "above threshold (0.900 >= 0.8)"),
        (True, 0.8, "above threshold (0.800 >= 0.8)"),
        (True, NEAR, TOLERANCE_REASON),
        (False, 0.8 - 1e-9, "below threshold (0.7999999990000001 < 0.8)"),
        (False, 0.7996, "below threshold (0.7996 < 0.8)"),
        (False, 0.5, "below threshold (0.500 < 0.8)"),
    ],
)
def test_match_reason(is_match, score, expected):
    assert ThresholdHelper.is_above_threshold(score, 0.8) is is_match
    assert ThresholdHelper.match_reason(is_match, score, 0.8) == expected


def test_an_above_score_is_not_rounded_below_its_threshold():
    assert ThresholdHelper.match_reason(True, 0.8004, 0.8004) == (
        "above threshold (0.8004 >= 0.8004)"
    )


def test_a_numpy_score_reads_as_a_plain_float():
    np = pytest.importorskip("numpy")

    assert ThresholdHelper.match_reason(True, np.float64(NEAR), 0.8) == (
        TOLERANCE_REASON
    )
