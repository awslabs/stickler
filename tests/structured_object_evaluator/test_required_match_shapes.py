"""Regression tests for required_match shapes and class mixes (#882)."""

import warnings
from typing import Dict, List, Optional, Union

import pytest

from stickler import ComparableField, ExactComparator, StructuredModel


class _Det(StructuredModel):
    cls: str = ComparableField(
        comparator=ExactComparator(), threshold=1.0, required_match=True
    )
    x: int = ComparableField()


def test_forward_ref_nested_model_built_through_parent_list_raises():
    class A(StructuredModel):
        pos: Optional["Pos"] = ComparableField()

    class Outer(StructuredModel):
        items: List[A] = ComparableField()

    class Pos(StructuredModel):
        cls: str = ComparableField(
            comparator=ExactComparator(), required_match=True
        )

    assert not A.__pydantic_complete__
    with pytest.raises(ValueError, match="nested Pos"):
        Outer(items=[{"pos": {"cls": "x"}}])


def test_list_starting_with_non_model_warns_and_skips_veto():
    with pytest.warns(UserWarning, match="first ground truth element"):

        class Mixed(StructuredModel):
            items: List[Union[str, _Det]] = ComparableField()

    gt = Mixed(items=["hi", _Det(cls="a", x=1)])
    pred = Mixed(items=["hi", _Det(cls="b", x=1)])
    overall = gt.compare_with(pred, include_confusion_matrix=True)[
        "confusion_matrix"
    ]["fields"]["items"]["overall"]
    assert overall["tp"] == 2
    assert overall["fn"] == 0
    assert overall["fa"] == 0


def test_different_classes_with_required_field_on_one_class_veto_both_orders():
    class Base(StructuredModel):
        x: int = ComparableField()

    class Tracked(Base):
        track_id: str = ComparableField(
            comparator=ExactComparator(), required_match=True
        )

    class Poly(StructuredModel):
        items: List[Union[Base, Tracked]] = ComparableField()

    base = Poly(items=[Base(x=1)])
    tracked = Poly(items=[Tracked(x=1, track_id="t1")])

    for gt, pred in [(base, tracked), (tracked, base)]:
        overall = gt.compare_with(pred, include_confusion_matrix=True)[
            "confusion_matrix"
        ]["fields"]["items"]["overall"]
        assert overall["fn"] == 1
        assert overall["fa"] == 1
        assert overall["fd"] == 0


def test_single_nested_model_and_list_on_same_class_raises():
    with pytest.raises(ValueError, match="nested _Det"):

        class Both(StructuredModel):
            single: _Det = ComparableField()
            many: List[_Det] = ComparableField()


def test_wrapper_holding_list_of_required_model_warns_in_dict_and_nested_list():
    class Wrapper(StructuredModel):
        dets: List[_Det] = ComparableField()

    with warnings.catch_warnings(record=True) as dict_warnings:
        warnings.simplefilter("always")

        class InDict(StructuredModel):
            d: Dict[str, Wrapper] = ComparableField()

    assert any(
        "_Det" in str(w.message) and "as a Dict value" in str(w.message)
        for w in dict_warnings
    )

    with warnings.catch_warnings(record=True) as nested_warnings:
        warnings.simplefilter("always")

        class InNested(StructuredModel):
            n: List[List[Wrapper]] = ComparableField()

    assert any(
        "_Det" in str(w.message) and "in a nested list" in str(w.message)
        for w in nested_warnings
    )
