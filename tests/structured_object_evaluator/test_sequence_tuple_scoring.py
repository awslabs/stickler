"""Regression for issue #664: tuples in ``Sequence[...]`` fields score like lists."""

from typing import Any, List, Optional, Sequence, Tuple, Union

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


def _everything(collection, gt, pred):
    """All that ``compare()`` and ``compare_with()`` say about a pair of values."""

    class Item(StructuredModel):
        match_threshold = 0.4
        name: str = ComparableField()
        tags: Optional[collection[int]] = ComparableField(default=None)

    class Doc(StructuredModel):
        items: List[Item] = ComparableField()

    a, b = Item(name="abc", tags=gt), Item(name="xyz", tags=pred)
    flags = {
        "include_confusion_matrix": True,
        "document_non_matches": True,
        "document_field_comparisons": True,
    }
    return (
        a.compare(b),
        a.compare_with(b, **flags),
        Doc(items=[a]).compare_with(Doc(items=[b]), **flags),
    )


@pytest.mark.parametrize(
    "gt, pred",
    [
        ((), None),
        (None, ()),
        ((), ()),
        ((1, 2, 3), (1,)),
        ((1, 2, 3), (3, 2, 1)),
        ((1, 2), [2, 1]),
        ((1, 2), None),
    ],
)
def test_sequence_reports_what_list_does(gt, pred):
    """Scores, counts, rows and list pairing all match ``List[int]``."""
    assert _everything(Sequence, gt, pred) == _everything(List, gt, pred)


def test_an_empty_tuple_does_not_make_a_wrong_item_match():
    score, _, listed = _everything(Sequence, (), None)
    counts = listed["confusion_matrix"]["fields"]["items"]["overall"]
    assert score == 0.0
    assert (counts["tp"], counts["fd"]) == (0, 1)


def test_extra_fields_in_a_sequence_of_models_are_false_alarms():
    class Line(StructuredModel):
        sku: str = ComparableField()

    def false_alarms(collection):
        class Order(StructuredModel):
            lines: collection[Line] = ComparableField()

        gt = Order(lines=(Line(sku="a"), Line(sku="b")))
        pred = Order(lines=(Line(sku="a", x=1), Line(sku="b", y=2)))
        result = gt.compare_with(pred, include_confusion_matrix=True)
        return result["confusion_matrix"]["overall"]["fa"]

    assert false_alarms(Sequence) == false_alarms(List) == 2


@pytest.mark.parametrize(
    "annotation",
    [Tuple[int, int], Union[Tuple[int, int], Sequence[int]], Sequence, Any],
)
def test_a_tuple_stays_a_tuple_where_one_was_asked_for(annotation):
    class Holder(StructuredModel):
        f: annotation = ComparableField()

    assert Holder(f=(1, 2)).f == (1, 2)
    assert Holder(f=(1, 2)).compare(Holder(f=(2, 1))) == 0.0
