"""Regression for issue #664: tuples in ``Sequence[...]`` fields score like lists."""

from typing import Any, List, Optional, Sequence

import pytest

from stickler import BBoxIoUComparator, ComparableField, StructuredModel


class SeqBox(StructuredModel):
    box: Optional[Sequence[float]] = ComparableField(comparator=BBoxIoUComparator())


class ListBox(StructuredModel):
    box: Optional[List[float]] = ComparableField(comparator=BBoxIoUComparator())


class SeqAny(StructuredModel):
    items: Sequence[Any]


BOX = [0.0, 0.0, 10.0, 10.0]


def _field_counts(result, field: str) -> dict:
    overall = result["confusion_matrix"]["fields"][field]["overall"]
    return {k: overall[k] for k in ("tp", "tn", "fa", "fd", "fp", "fn") if k in overall}


def _run(model, field: str, gt, pred):
    a, b = model(**{field: gt}), model(**{field: pred})
    r = a.compare_with(b, include_confusion_matrix=True)
    return a, b, r


@pytest.mark.parametrize("model", [SeqBox, ListBox], ids=lambda m: m.__name__)
def test_identical_box_tuple_vs_list_scores_one_tp(model):
    gt, pred, result = _run(model, "box", tuple(BOX), BOX)
    assert gt.compare(pred) == pytest.approx(1.0)
    assert result["overall_score"] == pytest.approx(1.0)
    counts = _field_counts(result, "box")
    assert counts.get("tp") == 1 and counts.get("fd", 0) == 0


@pytest.mark.parametrize("model", [SeqBox, ListBox], ids=lambda m: m.__name__)
def test_empty_tuple_vs_none_is_one_tn(model):
    gt, pred, result = _run(model, "box", (), None)
    assert gt.compare(pred) == pytest.approx(1.0)
    assert result["overall_score"] == pytest.approx(1.0)
    counts = _field_counts(result, "box")
    assert counts.get("tn") == 1 and counts.get("fn", 0) == 0


def test_sequence_any_tuple_scores_elementwise_like_list():
    gt, pred, result = _run(SeqAny, "items", (1, 2), (2, 1))
    assert gt.compare(pred) == pytest.approx(1.0)
    assert result["overall_score"] == pytest.approx(1.0)
    counts = _field_counts(result, "items")
    assert counts.get("tp") == 2


def test_coerce_sequence_field_value_leaves_str_and_bytes():
    from stickler.structured_object_evaluator.models.structured_model import (
        _coerce_sequence_field_value,
    )

    assert _coerce_sequence_field_value(Sequence[str], "hi") == "hi"
    assert _coerce_sequence_field_value(Sequence[int], b"abc") == b"abc"
    assert _coerce_sequence_field_value(Sequence[int], (1, 2)) == [1, 2]
    assert _coerce_sequence_field_value(Optional[Sequence[float]], ()) == []