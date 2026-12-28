"""A scalar beside a ``StructuredModel`` in one list (#685).

A ``List[Union[str, Model]]`` whose first element was a model raised
``AttributeError``: the list path was chosen from the first element, so the
model path called ``compare_with()`` on the string. With the string first the
same list scored, but the models were scored by their string form, so a
differing model could still count as a true positive.

Element order must not decide either outcome. A mixed list is matched pair by
pair, as a list mixing plain models and ``StructuredModel``s already is
(#351): a model pair is held to its class's bar, a scalar pair to the field's,
and a model against anything else is one false discovery.
"""

import itertools
from typing import Any, List, Union

import pytest

from stickler import ComparableField, StructuredModel
from stickler.comparators.exact import ExactComparator


class Item(StructuredModel):
    label: str = ComparableField(comparator=ExactComparator(), threshold=1.0)
    x: float = ComparableField(threshold=1.0)


class Doc(StructuredModel):
    items: List[Union[str, Item]] = ComparableField()


class AnyDoc(StructuredModel):
    items: List[Any] = ComparableField()


def counts(gt, pred, doc=Doc):
    result = doc(items=list(gt)).compare_with(
        doc(items=list(pred)), include_confusion_matrix=True
    )
    overall = result["confusion_matrix"]["fields"]["items"]["overall"]
    return result["overall_score"], {k: overall[k] for k in ("tp", "fd", "fa", "fn")}


def assert_both_readers(gt, pred, score, expected_counts, doc=Doc):
    """``compare()`` and ``compare_with()`` agree, score and counts alike."""
    assert doc(items=list(gt)).compare(doc(items=list(pred))) == pytest.approx(score)
    actual_score, actual_counts = counts(gt, pred, doc)
    assert actual_score == pytest.approx(score)
    assert actual_counts == expected_counts


ORDERS = list(itertools.permutations([Item(label="a", x=0.0), "s"]))


@pytest.mark.parametrize("gt", ORDERS)
@pytest.mark.parametrize("pred", ORDERS)
def test_identical_mixed_list_scores_one_in_every_order(gt, pred):
    assert_both_readers(gt, pred, 1.0, {"tp": 2, "fd": 0, "fa": 0, "fn": 0})


@pytest.mark.parametrize("gt", ORDERS)
@pytest.mark.parametrize(
    "pred",
    list(itertools.permutations([Item(label="a", x=0.0), "t"])),
)
def test_mismatched_scalar_is_one_false_discovery_in_every_order(gt, pred):
    assert_both_readers(gt, pred, 0.5, {"tp": 1, "fd": 1, "fa": 0, "fn": 0})


@pytest.mark.parametrize("gt", ORDERS)
@pytest.mark.parametrize(
    "pred",
    list(itertools.permutations([Item(label="b", x=0.0), "s"])),
)
def test_mismatched_model_is_one_false_discovery_in_every_order(gt, pred):
    # String-first, this used to score the models by their string form and
    # count the differing model as a true positive. The model pair itself
    # scores 0.5 (one of its two fields differs), so the list scores 0.75.
    assert_both_readers(gt, pred, 0.75, {"tp": 1, "fd": 1, "fa": 0, "fn": 0})


@pytest.mark.parametrize("gt", ORDERS)
@pytest.mark.parametrize("pred", [["s", "t"], ["t", "s"]])
def test_model_against_a_scalar_is_a_false_discovery(gt, pred):
    assert_both_readers(gt, pred, 0.5, {"tp": 1, "fd": 1, "fa": 0, "fn": 0})


@pytest.mark.parametrize("gt", ORDERS)
@pytest.mark.parametrize(
    "pred",
    list(itertools.permutations([Item(label="a", x=0.0), Item(label="b", x=0.0)])),
)
def test_scalar_against_a_model_is_a_false_discovery(gt, pred):
    assert_both_readers(gt, pred, 0.5, {"tp": 1, "fd": 1, "fa": 0, "fn": 0})


@pytest.mark.parametrize(
    "gt,pred",
    [
        ([Item(label="a", x=0.0)], ["s"]),
        (["s"], [Item(label="a", x=0.0)]),
    ],
)
def test_a_model_alone_against_a_scalar_alone(gt, pred):
    assert_both_readers(gt, pred, 0.0, {"tp": 0, "fd": 1, "fa": 0, "fn": 0})


THREE = [Item(label="a", x=0.0), "s", Item(label="b", x=1.0)]


@pytest.mark.parametrize("gt", list(itertools.permutations(THREE)))
@pytest.mark.parametrize("pred", list(itertools.permutations(THREE)))
def test_three_mixed_elements_in_every_order_on_both_sides(gt, pred):
    assert_both_readers(gt, pred, 1.0, {"tp": 3, "fd": 0, "fa": 0, "fn": 0})


@pytest.mark.parametrize(
    "gt,pred,score,expected",
    [
        ([Item(label="a", x=0.0), 1], [1, Item(label="a", x=0.0)], 1.0,
         {"tp": 2, "fd": 0, "fa": 0, "fn": 0}),
        ([1, Item(label="a", x=0.0)], [Item(label="a", x=0.0), 2], 0.5,
         {"tp": 1, "fd": 1, "fa": 0, "fn": 0}),
        ([Item(label="a", x=0.0), True], [True, Item(label="a", x=0.0)], 1.0,
         {"tp": 2, "fd": 0, "fa": 0, "fn": 0}),
    ],
)
def test_other_scalars_beside_a_model(gt, pred, score, expected):
    assert_both_readers(gt, pred, score, expected, doc=AnyDoc)


def test_a_none_element_is_absent_not_a_scalar():
    # None beside a model does not make the list mixed (#386): it is dropped
    # before matching, so only the model pair is counted.
    assert_both_readers(
        [Item(label="a", x=0.0), None],
        [None, Item(label="a", x=0.0)],
        1.0,
        {"tp": 1, "fd": 0, "fa": 0, "fn": 0},
        doc=AnyDoc,
    )
