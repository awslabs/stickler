"""Tests naming failing required_match fields in non_matches and HTML reports (#883)."""

from typing import List, Optional, Union

from stickler import (
    BaseComparator,
    ComparableField,
    ExactComparator,
    StructuredModel,
)
from stickler.reporting.html.report_config import ReportConfig
from stickler.reporting.html.section_generator import SectionGenerator


class _Det(StructuredModel):
    cls: str = ComparableField(
        comparator=ExactComparator(), threshold=1.0, required_match=True
    )
    x: int = ComparableField()


class _MultiReq(StructuredModel):
    cls: str = ComparableField(
        comparator=ExactComparator(), threshold=1.0, required_match=True
    )
    lane: str = ComparableField(
        comparator=ExactComparator(), threshold=1.0, required_match=True
    )


class _Scene(StructuredModel):
    items: List[_Det] = ComparableField()


class _MultiScene(StructuredModel):
    items: List[_MultiReq] = ComparableField()


class _Group(StructuredModel):
    match_threshold = 0.4
    name: str = ComparableField(threshold=1.0)
    items: List[_Det] = ComparableField()


class _Outer(StructuredModel):
    groups: List[_Group] = ComparableField()


def test_vetoed_pair_names_required_match_field_in_non_matches():
    gt = _Scene(items=[_Det(cls="tote", x=10)])
    pred = _Scene(items=[_Det(cls="pallet", x=10)])

    res = gt.compare_with(pred, document_non_matches=True)
    nms = res["non_matches"]
    assert len(nms) == 2
    for nm in nms:
        assert nm["required_match_failed"] == ["cls"]
        assert "required_match failed: cls" in nm["reason"]


def test_multiple_candidates_failing_different_fields_are_deduplicated():
    gt = _MultiScene(items=[_MultiReq(cls="a", lane="L1")])
    pred = _MultiScene(
        items=[
            _MultiReq(cls="b", lane="L1"),
            _MultiReq(cls="b", lane="L1"),
            _MultiReq(cls="a", lane="L2"),
        ]
    )

    res = gt.compare_with(pred, document_non_matches=True)
    by_key = {
        (nm["field_path"], nm["non_match_type"].value): nm for nm in res["non_matches"]
    }
    gt_nm = by_key[("items[0]", "false_negative")]
    assert gt_nm["required_match_failed"] == ["cls", "lane"]
    assert "required_match failed: cls, lane" in gt_nm["reason"]
    assert by_key[("items[0]", "false_alarm")]["required_match_failed"] == ["cls"]
    assert by_key[("items[1]", "false_alarm")]["required_match_failed"] == ["cls"]
    assert by_key[("items[2]", "false_alarm")]["required_match_failed"] == ["lane"]


def test_later_required_comparator_is_not_called_after_first_veto():
    seen_pairs = []

    class Unit(BaseComparator):
        DEFAULT_THRESHOLD = 1.0

        def __init__(self, threshold=None):
            super().__init__(threshold=threshold)

        def _compare(self, a, b):
            seen_pairs.append((a, b))
            if a[-1] != b[-1]:
                raise ValueError("units differ")
            return float(a == b)

    class F(StructuredModel):
        kind: str = ComparableField(
            comparator=ExactComparator(), threshold=1.0, required_match=True
        )
        v: str = ComparableField(comparator=Unit(), threshold=1.0, required_match=True)

    class Container(StructuredModel):
        items: List[F] = ComparableField()

    gt = Container(items=[F(kind="len", v="3m"), F(kind="wt", v="5g")])
    pred = Container(items=[F(kind="len", v="3m"), F(kind="vol", v="5l")])

    res = gt.compare_with(pred, document_non_matches=True)
    assert set(seen_pairs) == {("3m", "3m")}
    by_key = {
        (nm["field_path"], nm["non_match_type"].value): nm for nm in res["non_matches"]
    }
    assert by_key[("items[1]", "false_negative")]["required_match_failed"] == ["kind"]
    assert by_key[("items[1]", "false_alarm")]["required_match_failed"] == ["kind"]


def test_leading_none_remaps_vetoed_pair_indices():
    class SceneOpt(StructuredModel):
        items: List[Optional[_MultiReq]] = ComparableField()

    gt = SceneOpt(
        items=[None, _MultiReq(cls="a", lane="1"), _MultiReq(cls="b", lane="1")]
    )
    pred = SceneOpt(
        items=[_MultiReq(cls="a", lane="2"), _MultiReq(cls="a", lane="2")]
    )

    res = gt.compare_with(pred, document_non_matches=True)
    by_key = {
        (nm["field_path"], nm["non_match_type"].value): nm for nm in res["non_matches"]
    }
    assert by_key[("items[1]", "false_negative")]["required_match_failed"] == ["lane"]
    assert by_key[("items[2]", "false_negative")]["required_match_failed"] == ["cls"]


def test_surplus_duplicate_does_not_report_required_match_failed():
    gt = _Scene(items=[_Det(cls="tote", x=1), _Det(cls="tote", x=2), _Det(cls="pallet", x=3)])
    pred = _Scene(items=[_Det(cls="tote", x=1), _Det(cls="pallet", x=3)])

    res = gt.compare_with(pred, document_non_matches=True)
    assert len(res["non_matches"]) == 1
    nm = res["non_matches"][0]
    assert nm["field_path"] == "items[1]"
    assert "required_match_failed" not in nm
    assert "required_match" not in nm["reason"]


def test_mixed_list_starting_with_non_model_omits_required_match_failed():
    class Mixed(StructuredModel):
        items: List[Union[str, _Det]] = ComparableField()

    gt = Mixed(items=["hi", _Det(cls="a", x=1)])
    pred = Mixed(items=["hi", _Det(cls="b", x=1), _Det(cls="c", x=2)])

    res = gt.compare_with(pred, document_non_matches=True)
    for nm in res["non_matches"]:
        assert "required_match_failed" not in nm


def test_cross_class_required_field_on_other_class_is_reported_in_both_orders():
    class Base(StructuredModel):
        x: int = ComparableField()

    class Tracked(Base):
        track_id: str = ComparableField(
            comparator=ExactComparator(), threshold=1.0, required_match=True
        )

    class Poly(StructuredModel):
        items: List[Union[Base, Tracked]] = ComparableField()

    base = Poly(items=[Base(x=1)])
    tracked = Poly(items=[Tracked(x=1, track_id="t1")])

    for gt, pred in [(base, tracked), (tracked, base)]:
        res = gt.compare_with(pred, document_non_matches=True)
        assert len(res["non_matches"]) == 2
        for nm in res["non_matches"]:
            assert nm["required_match_failed"] == ["track_id"]


def test_unmatched_item_without_veto_omits_required_match_failed():
    gt = _Scene(items=[_Det(cls="tote", x=10)])
    pred = _Scene(items=[])

    res = gt.compare_with(pred, document_non_matches=True)
    assert len(res["non_matches"]) == 1
    assert "required_match_failed" not in res["non_matches"][0]
    assert "required_match" not in res["non_matches"][0]["reason"]


def test_nested_list_propagates_required_match_failed():
    gt = _Outer(groups=[_Group(name="g1", items=[_Det(cls="tote", x=1)])])
    pred = _Outer(groups=[_Group(name="g1", items=[_Det(cls="pallet", x=1)])])

    res = gt.compare_with(pred, document_non_matches=True)
    assert len(res["non_matches"]) == 2
    for nm in res["non_matches"]:
        assert nm["required_match_failed"] == ["cls"]


def test_html_report_renders_escapes_and_exposes_data_attributes():
    results = {
        "non_matches": [
            {
                "doc_id": "doc1",
                "field_path": "items[0]",
                "non_match_type": "NonMatchType.FALSE_NEGATIVE",
                "ground_truth_value": {"cls": "tote"},
                "prediction_value": None,
                "required_match_failed": ["cls", "<bad>"],
            }
        ]
    }
    html = SectionGenerator(results, None).generate_non_matches(ReportConfig())
    assert "required_match failed: cls, &lt;bad&gt;" in html
    assert 'data-non-match-type="FALSE_NEGATIVE"' in html
    assert 'data-required-match-failed="[&quot;cls&quot;, &quot;&lt;bad&gt;&quot;]"' in html
