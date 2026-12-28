"""A tie between pairings does not depend on which class comes first (#327, #351).

The bar that breaks a tie is a class's ``match_threshold``. A list may hold
classes with different bars, so it must not be read off the first element.
"""

from itertools import permutations
from typing import Any, List, Optional, Union

import pytest
from pydantic import BaseModel

from stickler import ComparableField, StructuredModel
from stickler.comparators.anls import ANLSStarComparator
from stickler.comparators.exact import ExactComparator
from stickler.structured_object_evaluator.models.hungarian_helper import (
    HungarianHelper,
)


class Low(StructuredModel):
    match_threshold = 0.3
    a: str = ComparableField()


class High(StructuredModel):
    match_threshold = 0.9
    a: str = ComparableField()


class Plain(BaseModel):
    a: str = "x"


class Doc(StructuredModel):
    items: List[Union[Low, High]] = ComparableField()


class Mixed(StructuredModel):
    items: Optional[List[Any]] = ComparableField(comparator=ANLSStarComparator())


def _counts(model, gt, pred):
    result = model(items=gt).compare_with(
        model(items=pred), include_confusion_matrix=True
    )
    node = result["confusion_matrix"]["fields"]["items"]["overall"]
    return tuple(node[k] for k in ("tp", "fd", "fn", "fa")), round(
        result["overall_score"], 9
    )


def test_each_ground_truth_breaks_ties_with_its_own_bar(monkeypatch):
    seen = []
    from stickler.algorithms.hungarian import HungarianMatcher

    real = HungarianMatcher.calculate_metrics

    def spy(self, *args):
        seen.append(self._tie_break_threshold.tolist())
        return real(self, *args)

    monkeypatch.setattr(HungarianMatcher, "calculate_metrics", spy)
    items = [Low(a="x"), High(a="y")]
    for gt in permutations(items):
        HungarianHelper().get_complete_matching_info(list(gt), items)
    assert seen == [[[0.3], [0.9]], [[0.9], [0.3]]]


class Four(StructuredModel):
    a: str = ComparableField(comparator=ExactComparator())
    b: str = ComparableField(comparator=ExactComparator())
    c: str = ComparableField(comparator=ExactComparator())
    d: str = ComparableField(comparator=ExactComparator())


class Fee(Four):
    match_threshold = 0.5


class Item(Four):
    match_threshold = 0.9


class PlainFee(BaseModel):
    a: str
    b: str
    c: str
    d: str


class TiedDoc(StructuredModel):
    items: List[Union[Fee, Item]] = ComparableField()


class TiedMixed(StructuredModel):
    items: Optional[List[Any]] = ComparableField(
        comparator=ANLSStarComparator(), threshold=0.5
    )


def _four(cls, text):
    return cls(**dict(zip("abcd", text)))


@pytest.mark.parametrize("doc, low", [(TiedDoc, Fee), (TiedMixed, PlainFee)])
def test_a_tie_between_low_bar_elements_ignores_a_high_bar_neighbour(doc, low):
    """Both pairings of the two low-bar elements total the same similarity.

    One gives two pairs at 0.5, the other 0.75 and 0.25. Neither reaches the
    neighbour's 0.9, so a bar shared by the list would leave the tie to order.
    """
    pred = [_four(low, "xxxy"), _four(low, "yyyy"), _four(Item, "yyxx")]
    gt = [_four(low, "xxyx"), _four(low, "xxyy"), _four(Item, "xxyx")]
    answers = {_counts(doc, list(g), pred) for g in permutations(gt)}
    assert len(answers) == 1
    assert answers.pop()[0] == (2, 1, 0, 0)


def test_every_order_of_two_classes_gives_one_answer():
    gt = [Low(a="aabb"), High(a="aabb"), Low(a="aaab")]
    pred = [Low(a="aaaa"), High(a="aabc"), Low(a="bbbb")]
    answers = {
        _counts(Doc, list(g), list(p))
        for g in permutations(gt)
        for p in permutations(pred)
    }
    assert len(answers) == 1


def test_every_order_of_a_mixed_list_gives_one_answer():
    items = [Plain(), Low(a="q"), High(a="r")]
    answers = {_counts(Mixed, list(g), items) for g in permutations(items)}
    assert answers == {((3, 0, 0, 0), 1.0)}
