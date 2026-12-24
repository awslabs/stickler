"""Tied optimal assignments must not make list scores depend on element order."""

from itertools import permutations
from typing import List

import pytest

from stickler import ComparableField, StructuredModel
from stickler.algorithms.hungarian import HungarianMatcher
from stickler.comparators.base import BaseComparator
from stickler.comparators.levenshtein import LevenshteinComparator
from stickler.structured_object_evaluator.models.non_matches_helper import (
    NonMatchesHelper,
)


class _Model(StructuredModel):
    values: List[str] = ComparableField(threshold=0.7)


@pytest.mark.parametrize("clip", [True, False])
def test_tied_assignments_score_independently_of_element_order(clip):
    class Model(StructuredModel):
        values: List[str] = ComparableField(threshold=0.7, clip_under_threshold=clip)

    gt = ["bcc", "caaa", "cbac"]
    results = []
    for gt_order in permutations(gt):
        for pred_order in permutations(["baaa", "bbaa", "bbac"]):
            result = Model(values=list(gt_order)).compare_with(
                Model(values=list(pred_order)), include_confusion_matrix=True
            )
            overall = result["confusion_matrix"]["fields"]["values"]["overall"]
            results.append((result["overall_score"], overall["tp"], overall["fd"]))

    assert {(tp, fd) for _, tp, fd in results} == {(2, 1)}
    assert [score for score, _, _ in results] == pytest.approx(
        [results[0][0]] * len(results)
    )


def test_tie_break_reports_the_pairs_that_were_counted():
    result = _Model(values=["bcc", "caaa", "cbac"]).compare_with(
        _Model(values=["baaa", "bbac", "bbaa"]), document_non_matches=True
    )

    assert len(result["non_matches"]) == 1


def test_direct_collector_breaks_ties_without_an_explicit_threshold():
    """A collector that receives only a comparator still pairs by the default bar."""
    gt = ["bcc", "caaa", "cbac"]
    helper = NonMatchesHelper()
    comparator = LevenshteinComparator()
    for pred in permutations(["baaa", "bbaa", "bbac"]):
        implied = helper.collect_list_non_matches(
            "values", gt, list(pred), comparator=comparator
        )
        explicit = helper.collect_list_non_matches(
            "values", gt, list(pred), comparator=comparator, match_threshold=0.7
        )
        assert len(implied) == 1
        assert len(implied) == len(explicit)


class _SecondKeyTableComparator(BaseComparator):
    _SCORES = {
        ("g0", "p0"): 0.875,
        ("g1", "p1"): 0.75,
        ("g2", "p2"): 0.125,
        ("g0", "p1"): 0.75,
        ("g1", "p2"): 0.75,
        ("g2", "p0"): 0.25,
    }

    def _compare(self, str1, str2) -> float:
        return self._SCORES.get((str1, str2), 0.0)


def test_tie_break_second_key_prefers_higher_above_threshold_sum():
    """When tied pairings have the same count at the bar, prefer the higher sum."""

    class Model(StructuredModel):
        values: List[str] = ComparableField(
            comparator=_SecondKeyTableComparator(),
            threshold=0.7,
            clip_under_threshold=True,
        )

    expected = (0.875 + 0.75) / 3
    for gt_order in permutations(["g0", "g1", "g2"]):
        for pred_order in permutations(["p0", "p1", "p2"]):
            result = Model(values=list(gt_order)).compare_with(
                Model(values=list(pred_order)), include_confusion_matrix=True
            )
            overall = result["confusion_matrix"]["fields"]["values"]["overall"]
            assert (overall["tp"], overall["fd"]) == (2, 1)
            assert result["overall_score"] == pytest.approx(expected)


def test_hungarian_matcher_keeps_1_1_0_positional_signature():
    """is_pair_excluded remains the fifth positional parameter."""

    def excluded(a, b):
        return a == "a" and b == "a"

    matcher = HungarianMatcher(None, 10000, True, 0.7, excluded)
    assert matcher.is_pair_excluded is excluded
    pairs, _ = matcher.match(["a", "b"], ["a", "b"])
    assert (0, 0) not in pairs


_MODEL_TIE_SIMILARITY = {
    ("g0", "p0"): 0.625,
    ("g0", "p1"): 0.25,
    ("g1", "p0"): 0.75,
    ("g1", "p1"): 0.625,
    ("g2", "p0"): 0.25,
    ("g2", "p1"): 0.5,
}


class _ModelTieComparator(BaseComparator):
    """Similarities with two optimal pairings: (g0,p0)+(g1,p1) and (g1,p0)+(g2,p1)."""

    def _compare(self, a, b):
        return _MODEL_TIE_SIMILARITY.get((a, b), _MODEL_TIE_SIMILARITY.get((b, a), 0.0))


def test_model_list_tie_follows_the_locked_solver():
    """A model list does not break ties, so munkres 1.1.4 decides its counts.

    munkres 2.x and 3.x pick the other optimum, TP 2 and FN 1. This fails if the
    pin moves before model lists break ties themselves (#736).
    """

    class Item(StructuredModel):
        match_threshold = 0.6
        key: str = ComparableField(comparator=_ModelTieComparator(), threshold=0.6)

    class Doc(StructuredModel):
        items: List[Item] = ComparableField()

    result = Doc(items=[Item(key=k) for k in ("g0", "g1", "g2")]).compare_with(
        Doc(items=[Item(key=k) for k in ("p0", "p1")]), include_confusion_matrix=True
    )
    overall = result["confusion_matrix"]["fields"]["items"]["overall"]

    assert (overall["tp"], overall["fd"], overall["fn"]) == (1, 1, 1)
    assert result["field_scores"]["items"] == pytest.approx(0.25)
