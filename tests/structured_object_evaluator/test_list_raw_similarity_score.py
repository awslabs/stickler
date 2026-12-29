"""`raw_similarity_score` on a list node is unclipped (#330, item 2).

Every other node reports its comparator output unclipped in
`raw_similarity_score` and the clipped score in `threshold_applied_score`.
A list node reported the clipped mean in both, so its "raw" score disagreed with
`compare()` for the same field and the unclipped number could not be recovered
from `compare_with()` output. These tests pin the split, and pin that the score
and the counts are what they were.
"""

from typing import List, Optional

import pytest

from stickler import ComparableField, StructuredModel
from stickler.algorithms.hungarian import ScoreOutOfRangeError
from stickler.auto import eval_for
from stickler.comparators import (
    BaseComparator,
    ExactComparator,
    LevenshteinComparator,
)
from stickler.decisions import Choice, Noul


class Tags(StructuredModel):
    tags: Optional[List[str]] = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.9, default=None
    )


class TagsKeep(StructuredModel):
    tags: Optional[List[str]] = ComparableField(
        comparator=LevenshteinComparator(),
        threshold=0.9,
        clip_under_threshold=False,
        default=None,
    )


class Item(StructuredModel):
    match_threshold = 0.9
    a: Optional[str] = ComparableField(comparator=ExactComparator(), default=None)
    b: Optional[str] = ComparableField(comparator=ExactComparator(), default=None)


class DecisionItem(StructuredModel):
    urgent: Optional[bool] = Noul()
    intent: Optional[str] = Choice(criteria=["ask", "complain"])


class DecisionItems(StructuredModel):
    items: Optional[List[DecisionItem]] = ComparableField(default=None)


class Items(StructuredModel):
    items: Optional[List[Item]] = ComparableField(default=None)


def _node(gt, pred, field):
    result = gt.compare_with(pred, include_confusion_matrix=True)
    return result, result["confusion_matrix"]["fields"][field]


def test_clipped_list_reports_unclipped_raw_score():
    """`banana`/`banxxx` scores 0.5 against a 0.9 bar, so it is clipped to 0.0
    in the score. Raw keeps it: (1.0 + 0.5) / 2 = 0.75, as `compare()` says."""
    gt = Tags(tags=["apple", "banana"])
    pred = Tags(tags=["apple", "banxxx"])

    result, node = _node(gt, pred, "tags")

    assert node["raw_similarity_score"] == pytest.approx(0.75)
    assert node["raw_similarity_score"] == pytest.approx(gt.compare(pred))
    # The score is unchanged: clipped mean, (1.0 + 0.0) / 2.
    assert node["similarity_score"] == pytest.approx(0.5)
    assert node["threshold_applied_score"] == pytest.approx(0.5)
    assert result["field_scores"]["tags"] == pytest.approx(0.5)
    assert result["overall_score"] == pytest.approx(0.5)
    assert {k: node["overall"][k] for k in ("tp", "fd", "fa", "fn")} == {
        "tp": 1,
        "fd": 1,
        "fa": 0,
        "fn": 0,
    }


def test_raw_score_is_coverage_scaled():
    """An unmatched element counts in the denominator: 1.5 / max(2, 3)."""
    gt = Tags(tags=["apple", "banana"])
    pred = Tags(tags=["apple", "banxxx", "cherry"])

    _, node = _node(gt, pred, "tags")

    assert node["raw_similarity_score"] == pytest.approx(1.5 / 3)
    assert node["threshold_applied_score"] == pytest.approx(1.0 / 3)


def test_all_elements_below_threshold_raw_is_not_zero():
    """A list whose every pair missed the bar scores 0.0, and raw says by how much."""
    gt = Tags(tags=["banana"])
    pred = Tags(tags=["banxxx"])

    result, node = _node(gt, pred, "tags")

    assert result["overall_score"] == 0.0
    assert node["threshold_applied_score"] == 0.0
    assert node["raw_similarity_score"] == pytest.approx(0.5)


def test_unclipped_list_raw_equals_score():
    """With clipping off nothing is zeroed, so raw and score agree exactly."""
    _, node = _node(
        TagsKeep(tags=["apple", "banana"]), TagsKeep(tags=["apple", "banxxx"]), "tags"
    )

    assert node["raw_similarity_score"] == node["threshold_applied_score"]
    assert node["threshold_applied_score"] == pytest.approx(0.75)


@pytest.mark.parametrize(
    "gt,pred,expected",
    [
        ([], [], 1.0),
        (["a"], [], 0.0),
        ([], ["a"], 0.0),
        (["a", "b"], ["a", "b"], 1.0),
    ],
    ids=["both-empty", "pred-empty", "gt-empty", "identical"],
)
def test_raw_equals_score_where_nothing_is_clipped(gt, pred, expected):
    _, node = _node(Tags(tags=gt), Tags(tags=pred), "tags")

    assert node["raw_similarity_score"] == expected
    assert node["threshold_applied_score"] == expected


def test_structured_list_raw_score_matches_compare():
    """Where no field of an item is clipped, raw is what `compare()` reports."""
    gt = Items(items=[Item(a="x", b="y"), Item(a="p", b="q")])
    pred = Items(items=[Item(a="x", b="y"), Item(a="p", b="zz")])

    result, node = _node(gt, pred, "items")

    assert node["raw_similarity_score"] == pytest.approx(gt.compare(pred))
    assert node["raw_similarity_score"] == pytest.approx(0.75)
    assert node["threshold_applied_score"] == pytest.approx(0.75)
    assert result["field_scores"]["items"] == pytest.approx(0.75)


def test_unscored_matched_items_do_not_dilute_list_score():
    """Matched items with no asked decisions are excluded from evaluation."""
    gt = DecisionItems(
        items=[
            DecisionItem(urgent=True, intent="ask"),
            DecisionItem(),
        ]
    )
    pred = DecisionItems(
        items=[
            DecisionItem(urgent=False, intent="ask"),
            DecisionItem.from_json({}),
        ]
    )

    result, node = _node(gt, pred, "items")

    assert node["raw_similarity_score"] == pytest.approx(0.5)
    assert node["similarity_score"] == pytest.approx(0.5)
    assert node["threshold_applied_score"] == pytest.approx(0.5)
    assert result["field_scores"]["items"] == pytest.approx(0.5)
    assert result["overall_score"] == pytest.approx(0.5)


def test_unscored_matched_items_do_not_hide_unmatched_objects():
    """Unscored matches are excluded, but unmatched objects still reduce coverage."""
    gt = DecisionItems(
        items=[
            DecisionItem(urgent=True, intent="ask"),
            DecisionItem(),
        ]
    )
    pred = DecisionItems(
        items=[
            DecisionItem(urgent=False, intent="ask"),
            DecisionItem.from_json({}),
            DecisionItem(urgent=True, intent="complain"),
        ]
    )

    _, node = _node(gt, pred, "items")

    # One scored match (0.5), one unscored match, and one unmatched prediction.
    # Coverage is 1 / 2 because the unscored match is excluded from the
    # denominator, but the unmatched prediction is not.
    assert node["raw_similarity_score"] == pytest.approx(0.25)


def test_unscored_matched_item_with_missed_gold_item_scores_coverage():
    """Unmatched gold items are scored against coverage even when matched items are unscored."""
    from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
        BulkStructuredModelEvaluator,
    )

    gt = DecisionItems(
        items=[
            DecisionItem(),
            DecisionItem(urgent=True, intent="ask"),
        ]
    )
    pred = DecisionItems.from_json({"items": [{}]})

    result = gt.compare_with(pred, include_confusion_matrix=True)
    items_cm = result["confusion_matrix"]["fields"]["items"]["overall"]

    assert result["overall_score"] == pytest.approx(0.0)
    assert result["field_scores"] == {"items": pytest.approx(0.0)}
    assert (items_cm["tp"], items_cm["fd"], items_cm["fn"]) == (0, 1, 1)

    ev = BulkStructuredModelEvaluator(target_schema=DecisionItems)
    ev.update(
        DecisionItems(items=[DecisionItem(urgent=True, intent="ask")]),
        DecisionItems(items=[DecisionItem(urgent=True, intent="ask")]),
        doc_id="perfect",
    )
    ev.update(gt, pred, doc_id="missed")
    assert ev.compute().metrics["weighted_overall_score"] == pytest.approx(0.5)


def test_unscored_matched_item_with_extra_pred_item_scores_coverage():
    """Extra predicted items are scored against coverage even when matched items are unscored."""
    gt = DecisionItems(items=[DecisionItem()])
    pred = DecisionItems.from_json(
        {"items": [{}, {"urgent": {"type": "noul", "noul": 0.9}}]}
    )

    result = gt.compare_with(pred, include_confusion_matrix=True)
    items_cm = result["confusion_matrix"]["fields"]["items"]["overall"]

    assert result["overall_score"] == pytest.approx(0.0)
    assert result["field_scores"] == {"items": pytest.approx(0.0)}
    assert (items_cm["tp"], items_cm["fa"]) == (1, 1)


@pytest.mark.parametrize(
    "gt_items",
    [
        [DecisionItem(), DecisionItem(urgent=True, intent="ask")],
        [DecisionItem(urgent=True, intent="ask"), DecisionItem()],
    ],
    ids=["unasked-first", "asked-first"],
)
def test_list_score_is_independent_of_unasked_gold_item_order(gt_items):
    """Asked gold items are matched first and unmatched unasked gold items are excluded."""
    gt = DecisionItems(items=gt_items)
    pred = DecisionItems(items=[DecisionItem(urgent=True, intent="ask")])

    result = gt.compare_with(pred)
    assert result["overall_score"] == pytest.approx(1.0)
    assert result["field_scores"] == {"items": pytest.approx(1.0)}

    empty_pred = DecisionItems.from_json({"items": [{}]})
    empty_result = gt.compare_with(empty_pred)
    assert empty_result["overall_score"] == pytest.approx(0.0)
    assert empty_result["field_scores"] == {"items": pytest.approx(0.0)}


def test_all_unasked_list_with_fewer_predicted_items_scores_unscored():
    """An all-unasked list with fewer predicted items still has no scorable content."""
    gt = DecisionItems(items=[DecisionItem(), DecisionItem()])
    pred = DecisionItems.from_json({"items": [{}]})

    result = gt.compare_with(pred, include_confusion_matrix=True)
    assert result["overall_score"] == pytest.approx(1.0)
    assert result["unscored"] is True
    assert result["field_scores"] == {}


def test_outer_list_score_is_independent_of_item_order():
    """Outer List[Group] uses compare() for Hungarian pairing; order must not matter."""

    class Group(StructuredModel):
        items: Optional[List[DecisionItem]] = ComparableField(default=None)

    class Doc(StructuredModel):
        groups: Optional[List[Group]] = ComparableField(default=None)

    a = {"urgent": True, "intent": "ask"}
    b = {"urgent": False, "intent": "complain"}
    g1 = Group(items=[DecisionItem(), DecisionItem(**a)])
    g2 = Group(items=[DecisionItem(), DecisionItem(**b)])
    p1 = {"items": [a]}
    p2 = {"items": [b]}

    assert g1.compare(Group.from_json(p1)) == pytest.approx(1.0)
    assert g1.compare(Group.from_json(p2)) == pytest.approx(0.0)

    gt = Doc(groups=[g1, g2])
    assert gt.compare_with(Doc.from_json({"groups": [p1, p2]}))[
        "overall_score"
    ] == pytest.approx(1.0)
    assert gt.compare_with(Doc.from_json({"groups": [p2, p1]}))[
        "overall_score"
    ] == pytest.approx(1.0)


def test_outer_list_with_wrong_sibling_is_independent_of_gold_order():
    """Unscored list field is skipped by compare(), so sibling mismatch breaks ties."""

    class Group(StructuredModel):
        page: Optional[str] = ComparableField(default=None)
        items: Optional[List[DecisionItem]] = ComparableField(default=None)

    class Doc(StructuredModel):
        groups: Optional[List[Group]] = ComparableField(default=None)

    a = {"urgent": True, "intent": "ask"}
    unasked_group = Group(page="a", items=[DecisionItem()])
    scored_group = Group(page="b", items=[DecisionItem(**a)])
    pred_dict = {"page": "b", "items": [{}]}
    pred_group = Group.from_json(pred_dict)

    assert unasked_group.compare(pred_group) == pytest.approx(0.0)
    assert scored_group.compare(pred_group) == pytest.approx(0.5)

    for gold_groups in ([unasked_group, scored_group], [scored_group, unasked_group]):
        result = Doc(groups=gold_groups).compare_with(
            Doc.from_json({"groups": [pred_dict]})
        )
        assert result["overall_score"] == pytest.approx(0.25)


def test_compare_drops_unscored_list_pairs_without_one_fallback():
    """compare() drops None pairs instead of falling back to 1.0."""
    gt = DecisionItems(items=[DecisionItem(), DecisionItem(urgent=True, intent="ask")])
    pred = DecisionItems.from_json(
        {"items": [{}, {"urgent": False, "intent": "complain"}]}
    )

    assert gt.compare(pred) == pytest.approx(0.0)
    assert gt.compare_with(pred)["overall_score"] == pytest.approx(0.0)


def test_outer_list_score_is_independent_of_predicted_item_order():
    """Asked-row ties break by unasked-row score rather than prediction list order."""

    class Group(StructuredModel):
        items: Optional[List[DecisionItem]] = ComparableField(default=None)

    class Doc(StructuredModel):
        groups: Optional[List[Group]] = ComparableField(default=None)

    fa = {"urgent": False, "intent": "ask"}
    fc = {"urgent": False, "intent": "complain"}
    ta = {"urgent": True, "intent": "ask"}
    gold = Doc.from_json(
        {"groups": [{"items": [fa]}, {"items": [{}]}, {"items": [fc]}]}
    )
    x, y, z = {"items": [fa]}, {"items": [{}]}, {"items": [ta, {}]}

    for pred_order in ([x, y, z], [x, z, y]):
        pred = Doc.from_json({"groups": pred_order})
        result = gold.compare_with(pred, include_confusion_matrix=True)
        overall = result["confusion_matrix"]["fields"]["groups"]["overall"]
        assert result["overall_score"] == pytest.approx(0.5)
        assert gold.compare(pred) == pytest.approx(0.5)
        assert (overall["tp"], overall["fd"]) == (2, 1)


def test_unasked_list_with_extra_pred_item_scores_zero_in_compare():
    """Extra predicted items still count against coverage in scalar compare()."""
    gt = DecisionItems(items=[DecisionItem()])
    pred = DecisionItems.from_json({"items": [{}, {"urgent": True, "intent": "ask"}]})
    assert gt.compare(pred) == pytest.approx(0.0)
    assert gt.compare_with(pred)["overall_score"] == pytest.approx(0.0)


def test_unasked_row_preference_never_overrides_asked_score_difference():
    """An unasked row's preference must stay below the smallest asked difference."""
    from stickler.structured_object_evaluator.models.hungarian_helper import (
        HungarianHelper,
    )

    class Group(StructuredModel):
        w1: Optional[bool] = Noul(weight=0.1)
        w2: Optional[bool] = Noul(weight=0.2)
        w3: Optional[bool] = Noul(weight=0.7)
        items: Optional[List[DecisionItem]] = ComparableField(default=None)

    asked = Group(w1=True, w2=True, w3=True)
    unasked = Group(items=[DecisionItem()])
    # asked: 0.05 vs 0.1; unasked: 0.0 vs 1.0, so both rows prefer pred1
    pred0 = Group(w1=True, items=[DecisionItem(), DecisionItem(urgent=True)])
    pred1 = Group(w2=True, items=[DecisionItem()])

    pairs, _ = HungarianHelper().get_scorable_first_matching_info(
        [asked, unasked], [pred0, pred1]
    )
    pair_map = {gt_idx: pred_idx for gt_idx, pred_idx, _ in pairs}
    assert pair_map[0] == 1


def test_outer_list_tie_break_survives_float_rounding_in_asked_scores():
    """Tie-break scale must not collapse when asked similarities differ by ~1e-16."""

    class WeightedGroup(StructuredModel):
        w1: Optional[bool] = Noul(weight=0.1)
        w2: Optional[bool] = Noul(weight=0.2)
        w3: Optional[bool] = Noul(weight=0.3)
        items: Optional[List[DecisionItem]] = ComparableField(default=None)

    class Doc(StructuredModel):
        groups: Optional[List[WeightedGroup]] = ComparableField(default=None)

    fa = {"urgent": False, "intent": "ask"}
    fc = {"urgent": False, "intent": "complain"}
    ta = {"urgent": True, "intent": "ask"}
    gold = Doc.from_json(
        {
            "groups": [
                {"items": [fa]},
                {"items": [{}]},
                {"items": [fc]},
                {"w1": True, "w2": True, "w3": True},
            ]
        }
    )
    x, y, z, v = (
        {"items": [fa]},
        {"items": [{}]},
        {"items": [ta, {}]},
        {"w3": True},
    )

    for pred_order in ([x, y, z, v], [x, z, y, v]):
        pred = Doc.from_json({"groups": pred_order})
        result = gold.compare_with(pred, include_confusion_matrix=True)
        overall = result["confusion_matrix"]["fields"]["groups"]["overall"]
        assert result["overall_score"] == pytest.approx(0.604166667)
        assert gold.compare(pred) == pytest.approx(0.604166667)
        assert (overall["tp"], overall["fd"]) == (2, 2)


class Ticket(StructuredModel):
    a: Optional[bool] = Noul()
    b: Optional[bool] = Noul()
    c: Optional[str] = Choice(criteria=["x", "y"])


class Tickets(StructuredModel):
    items: Optional[List[Ticket]] = ComparableField(default=None)


def test_an_unasked_gold_item_does_not_change_how_a_tie_breaks():
    """Among equal pairings, the one with most matches wins, with ``{}`` or not."""
    gold = [
        {"a": True, "b": False, "c": "x"},
        {"a": False, "b": False, "c": "y"},
        {"a": False, "b": True, "c": "y"},
    ]
    pred = Tickets.from_json(
        {
            "items": [
                {"a": True, "b": False, "c": "y"},
                {"a": True, "b": True, "c": "x"},
                {"a": False, "b": False, "c": "y"},
            ]
        }
    )
    for items in (gold, gold + [{}], [{}] + gold):
        node = _node(Tickets.from_json({"items": items}), pred, "items")[1]
        assert (node["overall"]["tp"], node["overall"]["fd"]) == (1, 2), items


def test_an_unasked_gold_item_does_not_skip_the_score_range_check():
    class Seven(BaseComparator):
        def _compare(self, a, b):
            return 7.0

    class Scored(StructuredModel):
        urgent: Optional[bool] = Noul()
        name: Optional[str] = ComparableField(comparator=Seven(), default=None)

    class Doc(StructuredModel):
        items: Optional[List[Scored]] = ComparableField(default=None)

    pred = Doc(items=[Scored(name="a"), Scored(name="b")])
    with pytest.raises(ScoreOutOfRangeError):
        Doc(items=[Scored(name="a"), Scored()]).compare_with(pred)


def test_explain_list_verdict_does_not_read_raw_as_one_score():
    """A list's raw is a coverage-scaled mean, so the verdict does not compare
    it to the per-element threshold: 'banxxx' scored 0.5, not the 0.25 shown."""
    from pydantic import BaseModel

    import stickler

    class Doc(BaseModel):
        name: str
        tags: List[str]

    explained = stickler.evaluate(
        Doc(name="banana", tags=["banana", "cherry"]),
        Doc(name="banxxx", tags=["banxxx"]),
    ).explain()

    assert explained["tags"]["raw_similarity"] == pytest.approx(0.25)
    assert explained["tags"]["verdict"] == (
        "each paired element < threshold 0.7 -> clipped to 0.0 "
        "(raw 0.25 is their coverage-scaled mean)"
    )
    assert explained["name"]["verdict"] == (
        "raw 0.50 < threshold 0.85 -> clipped to 0.0"
    )


class Code(StructuredModel):
    code: Optional[str] = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.9, default=None
    )


class Codes(StructuredModel):
    items: Optional[List[Code]] = ComparableField(default=None)


def test_structured_list_raw_is_unclipped_inside_each_item():
    """The item clips `code` (0.5 < 0.9) in the score, not in the raw score."""
    result, node = _node(
        Codes(items=[Code(code="banana")]), Codes(items=[Code(code="banxxx")]), "items"
    )

    assert node["raw_similarity_score"] == pytest.approx(0.5)
    assert node["threshold_applied_score"] == 0.0
    assert node["similarity_score"] == 0.0
    assert result["overall_score"] == 0.0
    counts = {k: node["overall"][k] for k in ("tp", "fa", "fd", "fp", "tn", "fn")}
    assert counts == {"tp": 0, "fa": 0, "fd": 1, "fp": 1, "tn": 0, "fn": 0}


class Block(StructuredModel):
    codes: Optional[List[Code]] = ComparableField(default=None)


class Blocks(StructuredModel):
    blocks: Optional[List[Block]] = ComparableField(default=None)


def test_raw_is_unclipped_in_a_list_inside_a_list():
    _, node = _node(
        Blocks(blocks=[Block(codes=[Code(code="banana")])]),
        Blocks(blocks=[Block(codes=[Code(code="banxxx")])]),
        "blocks",
    )

    assert node["raw_similarity_score"] == pytest.approx(0.5)
    assert node["threshold_applied_score"] == 0.0


def test_raw_is_never_below_the_score():
    """`b` is absent on both sides: the score counts it as agreement and
    `compare()` leaves it out, so a raw score read from `compare()` is lower."""
    gt, pred = Item(a="x"), Item(a="y")
    _, node = _node(Items(items=[gt]), Items(items=[pred]), "items")

    assert gt.compare(pred) == 0.0
    assert node["threshold_applied_score"] == pytest.approx(0.5)
    assert node["raw_similarity_score"] == pytest.approx(0.5)


class FixedScore(Code):
    def compare_with(self, other, **kwargs):
        return {**super().compare_with(other, **kwargs), "overall_score": 0.3}


class FixedScores(StructuredModel):
    items: Optional[List[FixedScore]] = ComparableField(default=None)


def test_an_item_that_overrides_compare_with_reports_its_own_score_as_raw():
    _, node = _node(
        FixedScores(items=[FixedScore(code="banana")]),
        FixedScores(items=[FixedScore(code="banxxx")]),
        "items",
    )

    assert node["raw_similarity_score"] == pytest.approx(0.3)
    assert node["threshold_applied_score"] == pytest.approx(0.3)


class TinyCode(StructuredModel):
    code: Optional[str] = ComparableField(
        comparator=LevenshteinComparator(),
        threshold=0.9,
        clip_under_threshold=False,
        default=None,
    )


class TinyCodes(StructuredModel):
    items: Optional[List[TinyCode]] = ComparableField(default=None)


_RAW = "is their coverage-scaled mean, unclipped)"


def test_explain_names_the_list_floor_for_a_list_of_models():
    """The list clips a pair below 0.01, not at the field's threshold."""
    result = eval_for(TinyCodes).evaluate(
        TinyCodes(items=[TinyCode(code="a")]),
        TinyCodes(items=[TinyCode(code="a" + "b" * 199)]),
    )
    explained = result.explain()

    assert explained["items"]["score"] == 0.0
    assert explained["items"]["raw_similarity"] == pytest.approx(0.005)
    assert explained["items"]["verdict"] == (
        "each paired item scored < 0.01 after its fields' own thresholds -> "
        f"clipped to 0.0 (raw 0.01 {_RAW}"
    )


class ClippedCode(Code):
    match_threshold = 0.8


class ClippedCodes(StructuredModel):
    items: Optional[List[ClippedCode]] = ComparableField(
        clip_under_threshold=True, default=None
    )


def test_explain_names_match_threshold_when_the_list_clips():
    explained = eval_for(ClippedCodes).evaluate(
        ClippedCodes(items=[ClippedCode(code="banana")]),
        ClippedCodes(items=[ClippedCode(code="banxxx")]),
    ).explain()

    assert explained["items"]["verdict"] == (
        f"each paired item < match_threshold 0.8 -> clipped to 0.0 (raw 0.50 {_RAW}"
    )


def test_explain_gives_a_scored_or_unrelated_list_of_models_no_verdict():
    spec = eval_for(Codes)
    for pred in ("banana", "zzz"):
        explained = spec.evaluate(
            Codes(items=[Code(code="banana")]), Codes(items=[Code(code=pred)])
        ).explain()
        assert "verdict" not in explained["items"]
