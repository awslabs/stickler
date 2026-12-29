"""Regression tests for field_comparisons parity inside list items (#418)."""

from typing import Any, List, Optional

import pytest

from stickler import (
    BBoxIoUComparator,
    ComparableField,
    ExactComparator,
    LevenshteinComparator,
    StructuredModel,
)
from stickler.structured_object_evaluator.models.field_comparison_collector import (
    FieldComparisonCollector,
)


class Transaction(StructuredModel):
    match_threshold = 0.0
    description: str = ComparableField(
        comparator=LevenshteinComparator(),
        threshold=0.9,
        clip_under_threshold=True,
        weight=2.0,
    )


class Statement(StructuredModel):
    transactions: List[Transaction]


def test_list_item_reports_raw_score_and_clipped_weighted_score():
    gt = Statement(transactions=[Transaction(description="coffee shop purchase")])
    pred = Statement(transactions=[Transaction(description="coffee shop purxxxx")])

    result = gt.compare_with(
        pred,
        include_confusion_matrix=True,
        document_non_matches=True,
        document_field_comparisons=True,
    )

    (row,) = result["field_comparisons"]
    (nm,) = result["non_matches"]
    raw_expected = LevenshteinComparator().compare(
        "coffee shop purchase", "coffee shop purxxxx"
    )
    assert raw_expected > 0.0
    assert row["expected_key"] == row["actual_key"] == "transactions[0].description"
    assert row["match"] is False
    assert row["score"] == pytest.approx(raw_expected)
    assert row["score"] == pytest.approx(nm["similarity_score"])
    assert row["weighted_score"] == 0.0
    assert row["reason"] == f"below threshold ({raw_expected:.3f} < 0.9)"


def test_nested_object_inside_list_item_expands_to_leaves():
    class Inner(StructuredModel):
        name: str = ComparableField(comparator=ExactComparator())
        tags: List[str] = ComparableField(comparator=ExactComparator())

    class Outer(StructuredModel):
        match_threshold = 0.0
        inner: Inner

    class Doc(StructuredModel):
        outers: List[Outer]

    gt = Doc(outers=[Outer(inner=Inner(name="a", tags=["x", "y"]))])
    pred = Doc(outers=[Outer(inner=Inner(name="a", tags=["x"]))])

    result = gt.compare_with(
        pred,
        include_confusion_matrix=True,
        document_non_matches=True,
        document_field_comparisons=True,
    )

    assert [
        (
            r["expected_key"],
            r["actual_key"],
            r["expected_value"],
            r["actual_value"],
            r["match"],
            r["score"],
        )
        for r in result["field_comparisons"]
    ] == [
        ("outers[0].inner.name", "outers[0].inner.name", "a", "a", True, 1.0),
        ("outers[0].inner.tags[0]", "outers[0].inner.tags[0]", "x", "x", True, 1.0),
        ("outers[0].inner.tags[1]", None, "y", None, False, 0.0),
    ]
    assert [nm["field_path"] for nm in result["non_matches"]] == [
        "outers[0].inner.tags[1]"
    ]


@pytest.mark.parametrize("direct_collector", [False, True])
def test_nested_lists_inside_list_item_expand_with_reordered_indices(direct_collector):
    class Child(StructuredModel):
        match_threshold = 0.5
        code: str = ComparableField(comparator=ExactComparator())

    class Outer(StructuredModel):
        match_threshold = 0.0
        tags: List[str] = ComparableField(comparator=ExactComparator())
        children: List[Child]

    class Doc(StructuredModel):
        outers: List[Outer]

    gt = Doc(
        outers=[
            Outer(
                tags=["alpha", "beta"],
                children=[Child(code="c1"), Child(code="c2")],
            )
        ]
    )
    pred = Doc(
        outers=[
            Outer(
                tags=["beta"],
                children=[Child(code="c2"), Child(code="extra")],
            )
        ]
    )

    result = gt.compare_with(
        pred,
        include_confusion_matrix=True,
        document_non_matches=True,
        document_field_comparisons=True,
    )
    rows = (
        FieldComparisonCollector(gt).collect_field_comparisons(
            gt.compare_recursive(pred), pred
        )
        if direct_collector
        else result["field_comparisons"]
    )
    pairs = {
        (r["expected_key"], r["actual_key"], r["match"])
        for r in rows
    }
    assert ("outers[0].tags[1]", "outers[0].tags[0]", True) in pairs
    assert ("outers[0].tags[0]", None, False) in pairs
    assert ("outers[0].children[1].code", "outers[0].children[0].code", True) in pairs
    assert ("outers[0].children[0]", "outers[0].children[1]", False) in pairs


@pytest.mark.parametrize("side", ["gt_none", "pred_none"])
def test_none_primitive_list_matches_empty_list_against_populated(side):
    class Doc(StructuredModel):
        tags: Optional[List[str]] = ComparableField(
            default=None, comparator=ExactComparator()
        )

    gt_none = Doc(tags=None) if side == "gt_none" else Doc(tags=["a", "b"])
    pred_none = Doc(tags=["a", "b"]) if side == "gt_none" else Doc(tags=None)
    gt_empty = Doc(tags=[]) if side == "gt_none" else Doc(tags=["a", "b"])
    pred_empty = Doc(tags=["a", "b"]) if side == "gt_none" else Doc(tags=[])

    res_none = gt_none.compare_with(
        pred_none,
        include_confusion_matrix=True,
        document_non_matches=True,
        document_field_comparisons=True,
    )
    res_empty = gt_empty.compare_with(
        pred_empty,
        include_confusion_matrix=True,
        document_non_matches=True,
        document_field_comparisons=True,
    )

    assert res_none["field_comparisons"] == res_empty["field_comparisons"]
    assert len(res_none["field_comparisons"]) == 2
    assert len(res_none["non_matches"]) == 2
    assert all(not r["match"] for r in res_none["field_comparisons"])


@pytest.mark.parametrize("side", ["gt_none", "pred_none"])
def test_none_structured_list_inside_item_matches_empty_list(side):
    class Entry(StructuredModel):
        name: str = ComparableField(comparator=ExactComparator())

    class Outer(StructuredModel):
        match_threshold = 0.0
        entries: Optional[List[Entry]] = None

    class Doc(StructuredModel):
        outers: List[Outer]

    populated = [Entry(name="x"), Entry(name="y")]
    gt_none = Doc(outers=[Outer(entries=None if side == "gt_none" else populated)])
    pred_none = Doc(outers=[Outer(entries=populated if side == "gt_none" else None)])
    gt_empty = Doc(outers=[Outer(entries=[] if side == "gt_none" else populated)])
    pred_empty = Doc(outers=[Outer(entries=populated if side == "gt_none" else [])])

    res_none = gt_none.compare_with(
        pred_none, document_non_matches=True, document_field_comparisons=True
    )
    res_empty = gt_empty.compare_with(
        pred_empty, document_non_matches=True, document_field_comparisons=True
    )

    assert res_none["field_comparisons"] == res_empty["field_comparisons"]
    assert len(res_none["field_comparisons"]) == 2


def test_null_list_controls_and_type_mismatch():
    class Doc(StructuredModel):
        tags: Optional[Any] = ComparableField(
            default=None, comparator=ExactComparator()
        )

    assert (
        Doc(tags=None).compare_with(Doc(tags=[]), document_field_comparisons=True)[
            "field_comparisons"
        ]
        == []
    )
    assert (
        Doc(tags=[]).compare_with(Doc(tags=None), document_field_comparisons=True)[
            "field_comparisons"
        ]
        == []
    )
    assert (
        Doc(tags=[]).compare_with(Doc(tags=[]), document_field_comparisons=True)[
            "field_comparisons"
        ]
        == []
    )

    all_none_vs_one = Doc(tags=[None]).compare_with(
        Doc(tags=["a"]), document_field_comparisons=True
    )["field_comparisons"]
    assert len(all_none_vs_one) == 1
    assert all_none_vs_one[0]["expected_key"] == "tags[]"
    assert all_none_vs_one[0]["actual_key"] == "tags[0]"

    both_none = Doc(tags=None).compare_with(
        Doc(tags=None), document_field_comparisons=True
    )["field_comparisons"]
    assert len(both_none) == 1
    assert both_none[0]["match"] is True

    mismatch = Doc(tags=[]).compare_with(
        Doc(tags="not_a_list"), document_field_comparisons=True
    )["field_comparisons"]
    assert len(mismatch) == 1
    assert mismatch[0]["match"] is False
    assert mismatch[0]["reason"] == "not comparable"


def test_bbox_list_inside_item_remains_single_row():
    class Region(StructuredModel):
        match_threshold = 0.0
        box: List[float] = ComparableField(
            comparator=BBoxIoUComparator(), threshold=0.5
        )

    class Page(StructuredModel):
        regions: List[Region]

    gt = Page(regions=[Region(box=[0.0, 0.0, 10.0, 10.0])])
    pred = Page(regions=[Region(box=[0.0, 0.0, 10.0, 10.0])])

    result = gt.compare_with(pred, document_field_comparisons=True)
    (row,) = result["field_comparisons"]
    assert row["expected_key"] == row["actual_key"] == "regions[0].box"
    assert row["match"] is True
    assert row["score"] == 1.0


def test_scores_and_counts_unchanged_by_document_field_comparisons():
    gt = Statement(transactions=[Transaction(description="coffee shop purchase")])
    pred = Statement(transactions=[Transaction(description="coffee shop purxxxx")])

    without = gt.compare_with(pred, include_confusion_matrix=True)
    with_fc = gt.compare_with(
        pred, include_confusion_matrix=True, document_field_comparisons=True
    )

    assert with_fc["overall_score"] == without["overall_score"]
    assert with_fc["field_scores"] == without["field_scores"]
    assert with_fc["confusion_matrix"] == without["confusion_matrix"]
