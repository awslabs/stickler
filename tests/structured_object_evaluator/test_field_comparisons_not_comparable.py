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
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
    BulkStructuredModelEvaluator,
)


def _compare(gt, pred, threshold: float = 0.0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the zero-threshold UserWarning

        class Model(StructuredModel):
            v: Any = ComparableField(threshold=threshold)

        return Model(v=gt).compare_with(
            Model(v=pred),
            include_confusion_matrix=True,
            document_non_matches=True,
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
    assert result["non_matches"] == []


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
    assert result["non_matches"][0]["details"]["reason"] == row["reason"]


def test_a_compared_zero_score_keeps_its_below_threshold_non_match_reason():
    result = _compare("abc", "xyz", threshold=0.5)

    row = result["field_comparisons"][0]
    assert row["score"] == 0.0
    assert row["match"] is False
    assert row["reason"] == "below threshold (0.000 < 0.5)"
    non_match = result["non_matches"][0]
    assert non_match["similarity_score"] == 0.0
    assert non_match["details"]["reason"] == row["reason"]


@pytest.mark.parametrize("threshold", [0.0, 0.5])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("ground_truth", ["abc", {"key": "value"}])
def test_non_match_reason_honors_the_not_comparable_verdict(
    threshold, nested, ground_truth
):
    if nested:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            class Inner(StructuredModel):
                v: Any = ComparableField(threshold=threshold)

            class Outer(StructuredModel):
                inner: Inner

            result = Outer(inner=Inner(v=ground_truth)).compare_with(
                Outer(inner=Inner(v=[1])),
                include_confusion_matrix=True,
                document_non_matches=True,
                document_field_comparisons=True,
            )
        path = "inner.v"
    else:
        result = _compare(ground_truth, [1], threshold=threshold)
        path = "v"

    assert len(result["non_matches"]) == 1
    non_match = result["non_matches"][0]
    assert non_match["field_path"] == path
    assert non_match["similarity_score"] == 0.0
    assert non_match["details"]["reason"] == "not comparable"
    row = next(r for r in result["field_comparisons"] if r["expected_key"] == path)
    assert row["reason"] == non_match["details"]["reason"]
    assert row["match"] is False


def _nodes_with_mark(node, path=""):
    """Every node of a confusion matrix that carries a `not_comparable` key."""
    found = []
    if isinstance(node, dict):
        if "not_comparable" in node:
            found.append(path or "(root)")
        for key, child in node.get("fields", {}).items():
            found.extend(_nodes_with_mark(child, f"{path}/fields[{key}]"))
    return found


def test_the_mark_stays_out_of_the_confusion_matrix():
    # The mark is how the collector learns the dispatcher's verdict. It is not
    # part of the public matrix, which on `dev` has no such key.
    result = _compare("abc", [1])

    assert result["field_comparisons"][0]["reason"] == "not comparable"
    assert _nodes_with_mark(result["confusion_matrix"]) == []
    assert "not_comparable" not in result["confusion_matrix"]["fields"]["v"]


def test_the_mark_stays_out_of_a_nested_models_matrix_too():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        class Inner(StructuredModel):
            v: Any = ComparableField(threshold=0.0)

        class Outer(StructuredModel):
            inner: Inner

        result = Outer(inner=Inner(v="abc")).compare_with(
            Outer(inner=Inner(v=[1])),
            include_confusion_matrix=True,
            document_field_comparisons=True,
        )

    row = next(r for r in result["field_comparisons"] if r["expected_key"] == "inner.v")
    assert row["match"] is False and row["reason"] == "not comparable"
    assert _nodes_with_mark(result["confusion_matrix"]) == []
    # The matrix still counts the false discovery at the leaf.
    leaf = result["confusion_matrix"]["fields"]["inner"]["fields"]["v"]["overall"]
    assert (leaf["tp"], leaf["fd"]) == (0, 1)


class _AnyItem(StructuredModel):
    x: str = "a"


class _AnyHolder(StructuredModel):
    f: Any = None


@pytest.mark.parametrize("empty", [[], [None]], ids=["empty", "only_none"])
@pytest.mark.parametrize("empty_is_ground_truth", [True, False])
@pytest.mark.parametrize(
    "value",
    [3, 0, "abc", {"k": 1}, (1, 2), {1}, _AnyItem()],
    ids=["int", "zero", "str", "dict", "tuple", "set", "model"],
)
def test_an_empty_list_against_a_non_list_is_one_row(value, empty, empty_is_ground_truth):
    """It is one pair and one FD, so the other value is not split into items."""
    gt_val, pred_val = (empty, value) if empty_is_ground_truth else (value, empty)
    gt, pred = _AnyHolder(f=gt_val), _AnyHolder(f=pred_val)
    result = gt.compare_with(
        pred, include_confusion_matrix=True, document_field_comparisons=True
    )
    (row,) = result["field_comparisons"]
    assert (row["expected_value"], row["actual_value"]) == (gt_val, pred_val)
    assert (row["match"], row["score"], row["reason"]) == (False, 0.0, "not comparable")
    assert result["confusion_matrix"]["overall"]["fd"] == 1


def test_the_bulk_evaluator_keeps_a_document_with_an_empty_list_against_a_scalar():
    evaluator = BulkStructuredModelEvaluator(_AnyHolder)
    evaluator.update(_AnyHolder(f=[]), _AnyHolder(f=3), doc_id="d1")
    result = evaluator.compute()
    assert (result.document_count, result.errors) == (1, [])
