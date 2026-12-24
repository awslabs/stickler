"""Review follow-ups for ``required_match``: reporting paths, symmetry and the matcher.

``test_required_match.py`` pins the counts through ``compare_with``. These
tests cover the other consumers of a vetoed pair (``non_matches``, the
evaluator format, the bulk evaluator), a veto across two classes, the nested
refusal, and ``HungarianMatcher`` with exclusions against a brute force.
"""

import itertools
import random
import warnings
from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import pytest

from stickler.algorithms.hungarian import HungarianMatcher
from stickler.comparators import NumericComparator
from stickler.comparators.base import BaseComparator
from stickler.comparators.exact import ExactComparator
from stickler.structured_object_evaluator import ComparableField, StructuredModel
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
    BulkStructuredModelEvaluator,
)
from stickler.structured_object_evaluator.models.hungarian_helper import (
    HungarianHelper,
)

from .test_required_match import (
    MATCHED_PAIR,
    UNMATCHED_PAIR,
    Detection,
    Frame,
    LooseDetection,
    detection,
    exact,
    list_counts,
)

TWO_OBJECTS_ONE_VETOED = (
    [detection(), detection(label="car", x=5.0, y=5.0)],
    [detection(label="bike"), detection(label="car", x=5.0, y=5.0)],
)


def frames(frame_cls=Frame):
    gt, pred = TWO_OBJECTS_ONE_VETOED
    return (
        frame_cls.from_json({"detections": gt}),
        frame_cls.from_json({"detections": pred}),
    )


# one veto and one match, through every reporting path


def test_one_veto_and_one_match_score_half_and_agree_across_entry_points():
    gt, pred = frames()

    result = gt.compare_with(pred)

    assert result["overall_score"] == 0.5
    assert gt.compare(pred) == result["overall_score"]


def test_one_veto_is_a_false_negative_and_a_false_alarm_in_non_matches():
    gt, pred = frames()

    result = gt.compare_with(pred, document_non_matches=True)

    found = {
        (record["field_path"], record["non_match_type"].value)
        for record in result["non_matches"]
    }
    assert found == {
        ("detections[0]", "false_negative"),
        ("detections[0]", "false_alarm"),
    }


def test_vetoed_objects_are_absent_from_the_aggregate_but_counted_in_the_list():
    gt, pred = frames()

    matrix = gt.compare_with(pred, include_confusion_matrix=True)["confusion_matrix"]

    list_overall = matrix["fields"]["detections"]["overall"]
    assert (list_overall["tp"], list_overall["fn"], list_overall["fa"]) == (1, 1, 1)
    assert (matrix["aggregate"]["fn"], matrix["aggregate"]["fa"]) == (0, 0)


def test_evaluator_format_reports_the_list_precision_and_recall_of_one_half():
    gt, pred = frames()

    result = gt.compare_with(pred, evaluator_format=True, document_non_matches=True)

    overall = result["fields"]["detections"]["overall"]
    assert overall["precision"] == overall["recall"] == 0.5
    for value in overall.values():
        assert 0.0 <= value <= 1.0


def test_bulk_evaluator_counts_a_veto_as_one_fn_and_one_fa_and_no_fd():
    gt, pred = frames()
    evaluator = BulkStructuredModelEvaluator(target_schema=Frame)

    evaluator.update(gt, pred)
    metrics = evaluator.compute()

    detections = metrics.field_metrics["detections"]
    assert (detections["fn"], detections["fa"], detections["fd"]) == (1, 1, 0)


def test_every_pair_vetoed_in_a_three_by_two_list_keeps_the_count_identities():
    gt = [detection(label=name) for name in ("a", "b", "c")]
    pred = [detection(label="x"), detection(label="y")]

    matrix = Frame.from_json({"detections": gt}).compare_with(
        Frame.from_json({"detections": pred}), include_confusion_matrix=True
    )["confusion_matrix"]["fields"]["detections"]["overall"]

    assert (matrix["tp"], matrix["fd"], matrix["fn"], matrix["fa"]) == (0, 0, 3, 2)
    assert matrix["tp"] + matrix["fn"] + matrix["fd"] == 3
    assert matrix["tp"] + matrix["fp"] == 2


# null handling on a required field


@pytest.mark.parametrize(
    ("gt_label", "pred_label", "vetoed"),
    [
        ("", "person", True),
        (None, "person", True),
        ("person", "", True),
        ("", None, False),
    ],
)
def test_null_on_one_side_vetoes_and_null_on_both_passes(gt_label, pred_label, vetoed):
    class Row(StructuredModel):
        label: Optional[str] = exact(required_match=True)
        note: str = exact()

    gt = Row(label=gt_label, note="n")
    pred = Row(label=pred_label, note="n")

    assert gt._fails_required_match(pred) is vetoed


def test_nan_on_one_side_vetoes():
    class Row(StructuredModel):
        value: Optional[float] = exact(required_match=True)

    assert Row(value=float("nan"))._fails_required_match(Row(value=1.0)) is True


# two classes in one list


class LooseOther(StructuredModel):
    label: str = exact()
    x: Optional[float] = exact()
    y: float = exact()
    note: str = exact()


class NoLabel(StructuredModel):
    x: Optional[float] = exact()
    y: float = exact()
    note: str = exact()


@pytest.mark.parametrize("other_cls", [LooseDetection, LooseOther])
def test_a_veto_holds_whichever_class_is_ground_truth(other_cls):
    required = Detection(**detection(label="person"))
    loose = other_cls(**detection(label="car"))

    assert required._fails_required_match(loose) is True
    assert loose._fails_required_match(required) is True


def test_a_field_required_on_one_class_and_absent_on_the_other_vetoes_both_ways():
    required = Detection(**detection())
    absent = NoLabel(x=1.0, y=1.0, note="n")

    assert required._fails_required_match(absent) is True
    assert absent._fails_required_match(required) is True


@pytest.mark.parametrize("other", [None, {}, "text", 3, []])
def test_a_non_model_partner_is_a_veto_and_does_not_raise(other):
    assert Detection(**detection())._fails_required_match(other) is True


# the direction a required field is scored in


class Reading(StructuredModel):
    match_threshold = 0.5
    x: float = ComparableField(
        comparator=NumericComparator(relative_tolerance=0.1),
        threshold=1.0,
        required_match=True,
    )
    name: str = exact()


class Readings(StructuredModel):
    items: List[Reading] = ComparableField()


def test_a_required_field_is_scored_ground_truth_first_as_the_field_is():
    # 90 is within 10% of 100, but 100 is not within 10% of 90. The field
    # itself is a TP, so the pair must not be vetoed by the reverse direction.
    gt, pred = Reading(x=100.0, name="a"), Reading(x=90.0, name="a")

    field = gt.compare_with(pred, include_confusion_matrix=True)["confusion_matrix"]
    items = Readings(items=[gt]).compare_with(
        Readings(items=[pred]), include_confusion_matrix=True
    )["confusion_matrix"]["fields"]["items"]["overall"]

    assert field["fields"]["x"]["overall"]["tp"] == 1
    assert gt._fails_required_match(pred) is False
    assert (items["tp"], items["fn"], items["fa"]) == (1, 0, 0)


# the nested refusal and the rejected types


class Position(StructuredModel):
    x: float = exact(required_match=True)


def test_a_nested_model_with_a_required_field_is_refused():
    with pytest.raises(ValueError, match="nested Position"):

        class Holder(StructuredModel):
            position: Position = ComparableField()


def test_an_optional_nested_model_with_a_required_field_is_refused():
    with pytest.raises(ValueError, match="nested Position"):

        class Holder(StructuredModel):
            position: Optional[Position] = ComparableField()


def test_a_nested_model_defined_further_down_is_refused_on_first_use():
    class Holder(StructuredModel):
        position: "LaterPosition" = ComparableField()

    class LaterPosition(StructuredModel):
        x: float = exact(required_match=True)

    with pytest.raises(ValueError, match="nested LaterPosition"):
        Holder(position=LaterPosition(x=1.0))


def test_model_rebuild_still_resolves_names_local_to_its_caller():
    class Holder(StructuredModel):
        position: "LaterPosition" = ComparableField()

    class LaterPosition(StructuredModel):
        x: float = ComparableField()

    assert Holder.model_rebuild() is True


@pytest.mark.parametrize(
    "annotation, where",
    [
        (Union[Position, str], "as one arm of a Union"),
        (Optional[Union[LooseDetection, Position]], "as one arm of a Union"),
        (Dict[str, Position], "as a Dict value"),
        (Optional[Dict[str, List[Position]]], "as a Dict value"),
        (List[Dict[str, Position]], "as a Dict value"),
        (List[List[Position]], "in a nested list"),
        (List[Union[Position, str]], "in a list that can also hold values"),
    ],
)
def test_a_shape_the_veto_does_not_reach_warns_at_class_definition(annotation, where):
    with pytest.warns(UserWarning, match="required_match") as caught:

        class Holder(StructuredModel):
            positions: annotation = ComparableField()

    assert len(caught) == 1
    message = str(caught[0].message)
    assert f"Field 'positions' of Holder holds Position {where}" in message
    assert "['x']" in message


@pytest.mark.parametrize(
    "annotation",
    [
        List[Position],
        Sequence[Position],
        Optional[List[Optional[Position]]],
        Union[List[Position], str],
        List[Union[Position, LooseDetection]],
        Dict[str, LooseDetection],
        List[List[LooseDetection]],
        Tuple[Position, ...],
        List,
        Dict,
        Any,
    ],
)
def test_a_shape_with_nothing_ignored_does_not_warn(annotation):
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        class Holder(StructuredModel):
            positions: annotation = ComparableField()


def test_an_unreached_model_defined_further_down_warns_when_the_class_is_rebuilt():
    class Holder(StructuredModel):
        positions: Dict[str, "FurtherPosition"] = ComparableField()

    class FurtherPosition(StructuredModel):
        x: float = exact(required_match=True)

    with pytest.warns(UserWarning, match="holds FurtherPosition as a Dict value"):
        Holder(positions={})


def test_a_list_of_models_with_a_required_field_is_allowed():
    class Holder(StructuredModel):
        positions: List[Position] = ComparableField()

    assert Holder._required_match_fields == ()


class Color(Enum):
    RED = "red"
    BLUE = "blue"


class StringColor(str, Enum):
    RED = "red"
    BLUE = "blue"


@pytest.mark.parametrize("annotation", [Color, StringColor, Literal["red", "reds"]])
def test_required_labels_default_to_exact_matching(annotation):
    class Item(StructuredModel):
        label: Optional[annotation] = ComparableField(required_match=True)
        note: str = exact(weight=3.0)

    class Batch(StructuredModel):
        detections: List[Item] = ComparableField()

    red = [{"label": "red", "note": "same"}]
    other = "blue" if annotation in (Color, StringColor) else "reds"
    assert list_counts(Batch, red, red) == MATCHED_PAIR
    assert list_counts(Batch, red, [{"label": other, "note": "same"}]) == UNMATCHED_PAIR
    missing = [{"label": None, "note": "same"}]
    assert list_counts(Batch, red + missing, missing + red) == {**MATCHED_PAIR, "tp": 2}

    field = Item.to_json_schema()["properties"]["label"]
    assert field["x-aws-stickler-comparator"] == "ExactComparator"
    assert field["x-aws-stickler-threshold"] == 1.0


def test_required_label_keeps_an_explicit_comparator_and_threshold():
    class Item(StructuredModel):
        label: Literal["red", "RED"] = ComparableField(
            required_match=True,
            comparator=ExactComparator(case_sensitive=False),
            threshold=0.8,
        )

    assert not Item(label="red")._fails_required_match(Item(label="RED"))
    assert Item._get_comparison_info("label").threshold == 0.8


@pytest.mark.parametrize("annotation", [Color, Literal["red", "blue"]])
def test_required_label_decides_whether_the_objects_can_pair(annotation):
    class Item(StructuredModel):
        label: annotation = exact(required_match=True)
        # Even a wrong label would score 0.75 overall without the veto.
        note: str = exact(weight=3.0)

    class Batch(StructuredModel):
        detections: List[Item] = ComparableField()

    red = [{"label": "red", "note": "same"}]
    blue = [{"label": "blue", "note": "same"}]
    assert list_counts(Batch, red, red) == MATCHED_PAIR
    assert list_counts(Batch, red, blue) == UNMATCHED_PAIR


@pytest.mark.parametrize("annotation", [Color, Literal["red", "blue"]])
def test_optional_required_label_uses_the_same_null_rule(annotation):
    class Item(StructuredModel):
        label: Optional[annotation] = exact(required_match=True)

    missing = Item(label=None)
    red = Item(label="red")
    assert not missing._fails_required_match(missing)
    assert missing._fails_required_match(red)
    assert red._fails_required_match(missing)


@pytest.mark.parametrize(
    "annotation",
    [date, Decimal, Union[int, str], List[str]],
)
def test_an_unsupported_required_annotation_is_refused(annotation):
    with pytest.raises(ValueError, match="required_match"):

        class Row(StructuredModel):
            value: annotation = ComparableField(required_match=True)


@pytest.mark.filterwarnings("ignore:.*threshold=0.0:UserWarning")
def test_a_threshold_of_zero_never_vetoes_two_present_values():
    class Row(StructuredModel):
        label: str = ComparableField(threshold=0.0, required_match=True)

    assert Row(label="a")._fails_required_match(Row(label="zzzzzz")) is False


# the matcher on its own


def best_assignment(similarity, excluded):
    """Most allowed pairs first, then the highest total similarity."""
    m, n = len(similarity), len(similarity[0])
    best = (-1, float("-inf"))
    for k in range(min(m, n), -1, -1):
        for rows in itertools.combinations(range(m), k):
            for cols in itertools.permutations(range(n), k):
                pairs = list(zip(rows, cols))
                if any(pair in excluded for pair in pairs):
                    continue
                best = max(best, (k, sum(similarity[i][j] for i, j in pairs)))
    return best


def matcher_for(similarity, excluded):
    # calculate_metrics prepares the lists and may turn an int into text, so
    # the items are read back with int()
    matcher = HungarianMatcher(
        comparator=None, is_pair_excluded=lambda i, j: (int(i), int(j)) in excluded
    )
    assert hasattr(HungarianMatcher, "_score"), "the helper patches _score"
    matcher._score = lambda i, j: similarity[int(i)][int(j)]
    return matcher


def test_matcher_keeps_the_most_allowed_pairs_then_the_best_total():
    rng = random.Random(539)
    for _ in range(1500):
        m, n = rng.randint(3, 5), rng.randint(3, 5)
        similarity = [[rng.uniform(0.0, 1.0) for _ in range(n)] for _ in range(m)]
        excluded = {(i, j) for i in range(m) for j in range(n) if rng.random() < 0.4}

        pairs, _ = matcher_for(similarity, excluded).match(
            list(range(m)), list(range(n))
        )

        expected_count, expected_total = best_assignment(similarity, excluded)
        assert len(pairs) == expected_count
        assert sum(similarity[i][j] for i, j in pairs) == pytest.approx(expected_total)


@pytest.mark.parametrize("m, n", [(2, 2), (2, 3), (3, 2), (1, 1)])
def test_matcher_with_every_pair_excluded_pairs_nothing(m, n):
    similarity = [[0.9] * n for _ in range(m)]
    matcher = matcher_for(similarity, {(i, j) for i in range(m) for j in range(n)})

    metrics = matcher.calculate_metrics(list(range(m)), list(range(n)))

    assert metrics["matched_pairs"] == []
    assert (metrics["tp"], metrics["fd"], metrics["fn"], metrics["fa"]) == (0, 0, m, n)


# a vetoed pair is not scored


class CountingComparator(ExactComparator):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def _compare(self, value1, value2) -> float:
        self.calls += 1
        return super()._compare(value1, value2)


@pytest.mark.parametrize(
    "gt_labels, pred_labels, allowed_pairs",
    [("a", "b", 0), ("ab", "xy", 0), ("ab", "ax", 1), ("aa", "aa", 4)],
)
def test_only_allowed_pairs_are_scored_when_matching(
    gt_labels, pred_labels, allowed_pairs
):
    counting = CountingComparator()

    class Row(StructuredModel):
        label: str = exact(required_match=True)
        note: str = ComparableField(comparator=counting)

    HungarianHelper().get_complete_matching_info(
        [Row(label=label, note="n") for label in gt_labels],
        [Row(label=label, note="n") for label in pred_labels],
    )

    assert counting.calls == allowed_pairs


class BrokenComparator(BaseComparator):
    def __init__(self, score):
        super().__init__()
        self.score = score

    def _compare(self, value1, value2) -> float:
        return self.score


@pytest.mark.parametrize("score", [float("nan"), float("-inf"), -0.5])
@pytest.mark.parametrize("size", [1, 2])
def test_an_invalid_required_score_raises_instead_of_vetoing(score, size):
    class Row(StructuredModel):
        label: str = ComparableField(
            comparator=BrokenComparator(score), required_match=True
        )

    rows = [Row(label="a")] * size

    with pytest.raises(ValueError, match="BrokenComparator on Row.label returned"):
        HungarianHelper().get_complete_matching_info(rows, rows)
