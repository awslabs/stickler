"""Contracts from the October review of list reporting (#364)."""

import inspect
import json
import weakref
from typing import Any

import pytest

from stickler import ComparableField, ExactComparator, StructuredModel
from stickler.comparators.base import BaseComparator
from stickler.structured_object_evaluator.models.comparison_dispatcher import (
    ComparisonDispatcher,
)
from stickler.structured_object_evaluator.models.comparison_engine import (
    ComparisonEngine,
)
from stickler.structured_object_evaluator.models.comparison_helper_base import (
    ComparisonHelperBase,
)
from stickler.structured_object_evaluator.models.field_comparison_collector import (
    FieldComparisonCollector,
)
from stickler.structured_object_evaluator.models.non_match_collector import (
    NonMatchCollector,
)
from stickler.structured_object_evaluator.models.structured_list_comparator import (
    StructuredListComparator,
)


class Item(StructuredModel):
    code: str = ComparableField(comparator=ExactComparator())


class Document(StructuredModel):
    items: list[Item]


@pytest.mark.parametrize("structured", [False, True])
def test_direct_dispatch_result_is_json_serializable_without_private_state(structured):
    class AnyDocument(StructuredModel):
        items: list[Any] = ComparableField(comparator=ExactComparator())

    model = Document if structured else AnyDocument
    items = [Item(code="a")] if structured else ["a"]
    gt, pred = model(items=items), model(items=items)
    result = gt._dispatch_field_comparison("items", gt.items, pred.items)
    serialized = json.dumps(result, default=str)
    assert "_list_matching" not in serialized
    assert "pair_results" not in serialized
    assert result["overall"]["tp"] == 1


@pytest.mark.parametrize("accepts_kwargs", [False, True])
@pytest.mark.parametrize("report", [False, True])
def test_list_scoring_overrides_keep_their_existing_call_contract(
    accepts_kwargs, report
):
    class LegacyDocument(StructuredModel):
        items: list[str] = ComparableField(comparator=ExactComparator())

        def _compare_unordered_lists(
            self,
            gt_list,
            pred_list,
            comparator,
            threshold,
            clip_under_threshold=True,
            field_name="",
        ):
            return super()._compare_unordered_lists(
                gt_list,
                pred_list,
                comparator,
                threshold,
                clip_under_threshold,
                field_name=field_name,
            )

    class KwargsDocument(LegacyDocument):
        def _compare_unordered_lists(self, *args, **kwargs):
            # Existing extensions may consume/ignore unknown options.
            kwargs.pop("pair_sink", None)
            return super()._compare_unordered_lists(*args, **kwargs)

    model = KwargsDocument if accepts_kwargs else LegacyDocument
    result = model(items=["a"]).compare_with(
        model(items=["a"]),
        include_confusion_matrix=True,
        document_non_matches=report,
        document_field_comparisons=report,
    )
    assert result["confusion_matrix"]["fields"]["items"]["overall"]["tp"] == 1
    if report:
        assert result["non_matches"] == []
        (row,) = result["field_comparisons"]
        assert row["match"] is True
        assert row["expected_key"] == row["actual_key"] == "items[0]"


@pytest.mark.parametrize(
    "non_matches,comparisons,bulk",
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (False, True, True),
        (True, True, True),
    ],
)
def test_only_reported_accepted_pairs_retain_child_traversals(
    monkeypatch,
    tmp_path,
    non_matches,
    comparisons,
    bulk,
):
    class TrackedResult(dict):
        pass

    references = []
    retained_counts = []
    dispatch = ComparisonDispatcher.dispatch_field_comparison
    score = StructuredListComparator._calculate_struct_list_similarity

    def tracked_dispatch(self, *args, **kwargs):
        result = dispatch(self, *args, **kwargs)
        if isinstance(self.model, Item):
            result = TrackedResult(result)
            references.append(weakref.ref(result))
        return result

    def observed_score(self, *args, **kwargs):
        result = score(self, *args, **kwargs)
        if isinstance(self.parent_model, Document):
            retained_counts.append(sum(ref() is not None for ref in references))
        return result

    monkeypatch.setattr(
        ComparisonDispatcher, "dispatch_field_comparison", tracked_dispatch
    )
    monkeypatch.setattr(
        StructuredListComparator, "_calculate_struct_list_similarity", observed_score
    )
    gt = Document(items=[Item(code="a"), Item(code="b")])
    pred = Document(items=[Item(code="a"), Item(code="x")])
    if bulk:
        from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
            BulkStructuredModelEvaluator,
        )

        output = tmp_path / "results.jsonl"
        evaluator = BulkStructuredModelEvaluator(
            target_schema=Document,
            document_non_matches=non_matches,
            individual_results_jsonl=str(output),
        )
        evaluator.update(gt, pred)
        evaluator.compute()
        result = json.loads(output.read_text(encoding="utf-8"))["comparison_result"]
    else:
        result = gt.compare_with(
            pred,
            document_non_matches=non_matches,
            document_field_comparisons=comparisons,
        )
    assert references, "The probe must observe actual child scoring."
    assert retained_counts == [1 if non_matches or comparisons else 0]
    assert all(ref() is None for ref in references)
    assert result["overall_score"] == 0.5


def test_nested_list_verdict_comes_from_element_metrics_not_aggregate_threshold():
    class Child(StructuredModel):
        match_threshold = 0.4
        values: list[str] = ComparableField(comparator=ExactComparator(), threshold=0.3)

    class Parent(StructuredModel):
        children: list[Child]

    result = Parent(children=[Child(values=["a", "b"])]).compare_with(
        Parent(children=[Child(values=["a", "x"])]),
        include_confusion_matrix=True,
        document_non_matches=True,
        document_field_comparisons=True,
    )
    counts = result["confusion_matrix"]["fields"]["children"]["fields"]["values"][
        "overall"
    ]
    assert (counts["tp"], counts["fd"]) == (1, 1)
    assert len(result["non_matches"]) == 1
    assert [
        (
            row["expected_key"],
            row["actual_key"],
            row["expected_value"],
            row["actual_value"],
            row["match"],
            row["score"],
        )
        for row in result["field_comparisons"]
    ] == [
        ("children[0].values[0]", "children[0].values[0]", "a", "a", True, 1.0),
        ("children[0].values[1]", "children[0].values[1]", "b", "x", False, 0.0),
    ]


@pytest.mark.parametrize("direct_collector", [False, True])
@pytest.mark.parametrize(
    "prediction,non_match_type,expected_rows",
    [
        (
            ["red", "green"],
            "false_negative",
            [
                ("items[0].tags[0]", "items[0].tags[0]", "red", "red", True, 1.0),
                ("items[0].tags[1]", "items[0].tags[1]", "green", "green", True, 1.0),
                ("items[0].tags[2]", None, "blue", None, False, 0.0),
            ],
        ),
        (
            ["red", "green", "blue", "yellow"],
            "false_alarm",
            [
                ("items[0].tags[0]", "items[0].tags[0]", "red", "red", True, 1.0),
                ("items[0].tags[1]", "items[0].tags[1]", "green", "green", True, 1.0),
                ("items[0].tags[2]", "items[0].tags[2]", "blue", "blue", True, 1.0),
                ("items[0].tags[]", "items[0].tags[3]", None, "yellow", False, 0.0),
            ],
        ),
        (
            ["red", "green", "yellow"],
            "false_discovery",
            [
                ("items[0].tags[0]", "items[0].tags[0]", "red", "red", True, 1.0),
                ("items[0].tags[1]", "items[0].tags[1]", "green", "green", True, 1.0),
                ("items[0].tags[2]", "items[0].tags[2]", "blue", "yellow", False, 0.0),
            ],
        ),
        (
            ["red", "green", "blue", "yellow", "orange", "purple"],
            "false_alarm",
            [
                ("items[0].tags[0]", "items[0].tags[0]", "red", "red", True, 1.0),
                ("items[0].tags[1]", "items[0].tags[1]", "green", "green", True, 1.0),
                ("items[0].tags[2]", "items[0].tags[2]", "blue", "blue", True, 1.0),
                ("items[0].tags[]", "items[0].tags[3]", None, "yellow", False, 0.0),
                ("items[0].tags[]", "items[0].tags[4]", None, "orange", False, 0.0),
                ("items[0].tags[]", "items[0].tags[5]", None, "purple", False, 0.0),
            ],
        ),
        (
            ["red"],
            "false_negative",
            [
                ("items[0].tags[0]", "items[0].tags[0]", "red", "red", True, 1.0),
                ("items[0].tags[1]", None, "green", None, False, 0.0),
                ("items[0].tags[2]", None, "blue", None, False, 0.0),
            ],
        ),
        (
            [],
            "false_negative",
            [
                ("items[0].tags[0]", None, "red", None, False, 0.0),
                ("items[0].tags[1]", None, "green", None, False, 0.0),
                ("items[0].tags[2]", None, "blue", None, False, 0.0),
            ],
        ),
        (
            ["red", "green", "blue"],
            None,
            [
                ("items[0].tags[0]", "items[0].tags[0]", "red", "red", True, 1.0),
                ("items[0].tags[1]", "items[0].tags[1]", "green", "green", True, 1.0),
                ("items[0].tags[2]", "items[0].tags[2]", "blue", "blue", True, 1.0),
            ],
        ),
    ],
)
def test_nested_list_reason_keeps_score_and_threshold(
    direct_collector, prediction, non_match_type, expected_rows
):
    class Child(StructuredModel):
        # Even the below-threshold controls must enter accepted-child reporting.
        match_threshold = 0.0
        tags: list[str] = ComparableField(comparator=ExactComparator(), threshold=0.5)

    class Parent(StructuredModel):
        items: list[Child]

    gt = Parent(items=[Child(tags=["red", "green", "blue"])])
    pred = Parent(items=[Child(tags=prediction)])
    result = gt.compare_with(
        pred,
        include_confusion_matrix=True,
        document_non_matches=True,
        document_field_comparisons=True,
    )
    assert result["confusion_matrix"]["fields"]["items"]["overall"]["tp"] == 1
    rows = (
        FieldComparisonCollector(gt).collect_field_comparisons(
            gt.compare_recursive(pred), pred
        )
        if direct_collector
        else result["field_comparisons"]
    )
    assert [
        (
            row["expected_key"],
            row["actual_key"],
            row["expected_value"],
            row["actual_value"],
            row["match"],
            row["score"],
        )
        for row in rows
    ] == expected_rows
    if non_match_type:
        assert {entry["non_match_type"] for entry in result["non_matches"]} == {
            non_match_type
        }
        if prediction == ["red", "green"]:
            assert result["non_matches"][0]["field_path"] == "items[0].tags[2]"
    else:
        assert result["non_matches"] == []


@pytest.mark.parametrize("direct_collector", [False, True])
@pytest.mark.parametrize(
    "prediction,expected_rows",
    [
        (
            ("x", "y", "z"),
            [
                ("items[0].addr.city", "items[0].addr.city", "a", "x", False, 0.0, "below threshold (0.000 < 0.5)"),
                ("items[0].addr.country", "items[0].addr.country", "b", "y", False, 0.0, "below threshold (0.000 < 0.5)"),
                ("items[0].addr.postcode", "items[0].addr.postcode", "c", "z", False, 0.0, "below threshold (0.000 < 0.5)"),
            ],
        ),
        (
            ("a", "b", "z"),
            [
                ("items[0].addr.city", "items[0].addr.city", "a", "a", True, 1.0, "exact match"),
                ("items[0].addr.country", "items[0].addr.country", "b", "b", True, 1.0, "exact match"),
                ("items[0].addr.postcode", "items[0].addr.postcode", "c", "z", False, 0.0, "below threshold (0.000 < 0.5)"),
            ],
        ),
        (
            ("a", "b", "c"),
            [
                ("items[0].addr.city", "items[0].addr.city", "a", "a", True, 1.0, "exact match"),
                ("items[0].addr.country", "items[0].addr.country", "b", "b", True, 1.0, "exact match"),
                ("items[0].addr.postcode", "items[0].addr.postcode", "c", "c", True, 1.0, "exact match"),
            ],
        ),
    ],
)
def test_nested_object_reason_preserves_its_scored_verdict(
    direct_collector, prediction, expected_rows
):
    class Address(StructuredModel):
        city: str = ComparableField(comparator=ExactComparator())
        country: str = ComparableField(comparator=ExactComparator())
        postcode: str = ComparableField(comparator=ExactComparator())

    class Child(StructuredModel):
        match_threshold = 0.0
        addr: Address = ComparableField(threshold=0.5)

    class Parent(StructuredModel):
        items: list[Child]

    gt = Parent(items=[Child(addr=Address(city="a", country="b", postcode="c"))])
    pred = Parent(
        items=[
            Child(
                addr=Address(
                    city=prediction[0], country=prediction[1], postcode=prediction[2]
                )
            )
        ]
    )
    result = gt.compare_with(
        pred,
        include_confusion_matrix=True,
        document_non_matches=True,
        document_field_comparisons=True,
    )
    assert result["confusion_matrix"]["fields"]["items"]["overall"]["tp"] == 1
    rows = (
        FieldComparisonCollector(gt).collect_field_comparisons(
            gt.compare_recursive(pred), pred
        )
        if direct_collector
        else result["field_comparisons"]
    )
    assert [
        (
            row["expected_key"],
            row["actual_key"],
            row["expected_value"],
            row["actual_value"],
            row["match"],
            row["score"],
            row["reason"],
        )
        for row in rows
    ] == expected_rows
    if prediction == ("a", "b", "z"):
        assert result["non_matches"][0]["field_path"] == "items[0].addr.postcode"
        assert result["non_matches"][0]["non_match_type"] == "false_discovery"
    elif prediction == ("a", "b", "c"):
        assert result["non_matches"] == []


def test_extraction_contract_documents_cached_pair_data():
    signature = inspect.signature(ComparisonHelperBase._extract_entries_from_objects)
    assert signature.parameters["pair_result"].default is None


def test_legacy_extraction_override_works_when_a_pair_result_is_available():
    class LegacyHelper(ComparisonHelperBase):
        def create_entry(self, **kwargs):
            return kwargs

        def _extract_entries_from_objects(
            self,
            field_name,
            gt_object,
            pred_object,
            gt_index,
            pred_index,
            is_match,
            similarity_score,
            reason,
        ):
            return [{"match": is_match, "reason": reason}]

    rows = LegacyHelper().collect_list_entries(
        "items",
        [Item(code="a")],
        [Item(code="a")],
        matching={
            "pairs": [(0, 0, 1.0)],
            "threshold": 0.7,
            "verdicts": [True],
            "pair_results": {(0, 0): {"field_scores": {}}},
        },
    )
    assert rows == [{"match": True, "reason": "exact match"}]


def test_direct_collectors_preserve_primitive_threshold_tolerance():
    class NearThreshold(BaseComparator):
        def _compare(self, left, right):
            return 0.7 - 1e-12

    class Values(StructuredModel):
        values: list[str] = ComparableField(comparator=NearThreshold(), threshold=0.7)

    gt, pred = Values(values=["a"]), Values(values=["b"])
    recursive = gt.compare_recursive(pred)
    assert recursive["fields"]["values"]["overall"]["tp"] == 1
    assert NonMatchCollector(gt).collect_enhanced_non_matches(recursive, pred) == []
    (row,) = FieldComparisonCollector(gt).collect_field_comparisons(recursive, pred)
    assert row["match"] is True
    assert "within threshold tolerance" in row["reason"]


@pytest.mark.parametrize(
    "extra_options",
    [
        {},
        {"include_confusion_matrix": True},
        {"evaluator_format": True},
        {"add_confidence_metrics": True},
        {"add_bbox_metrics": True},
    ],
)
def test_reused_engine_reports_are_serializable_and_do_not_retain_prior_pairs(
    extra_options,
):
    gt = Document(items=[Item(code="a")])
    engine = ComparisonEngine(gt)
    engine.compare_with(
        Document(items=[Item(code="a")]), document_field_comparisons=True
    )
    result = engine.compare_with(
        Document(items=[Item(code="x")]),
        document_non_matches=True,
        document_field_comparisons=True,
        **extra_options,
    )
    fresh = gt.compare_with(
        Document(items=[Item(code="x")]),
        document_non_matches=True,
        document_field_comparisons=True,
        **extra_options,
    )
    assert result == fresh
    assert "_list_matching" not in json.dumps(result, default=str)
    assert "pair_results" not in json.dumps(result, default=str)


@pytest.mark.parametrize("kind", ["string", "zero", "plain-model"])
@pytest.mark.parametrize("direct_collector", [False, True])
def test_sparse_primitive_and_plain_model_lists_keep_original_indices(
    kind, direct_collector
):
    from pydantic import BaseModel

    class Plain(BaseModel):
        code: str

    class Values(StructuredModel):
        values: list[Any] = ComparableField(comparator=ExactComparator())

    a, b = {
        "string": ("", "b"),
        "zero": (0, 2),
        "plain-model": (Plain(code="a"), Plain(code="b")),
    }[kind]
    gt = Values(values=[None, a, float("nan"), b])
    pred = Values(values=[b, None, a, float("nan")])
    result = gt.compare_with(
        pred,
        include_confusion_matrix=True,
        document_non_matches=True,
        document_field_comparisons=True,
    )
    assert result["confusion_matrix"]["fields"]["values"]["overall"]["tp"] == 2
    recursive = gt.compare_recursive(pred)
    non_matches = (
        NonMatchCollector(gt).collect_enhanced_non_matches(recursive, pred)
        if direct_collector
        else result["non_matches"]
    )
    rows = (
        FieldComparisonCollector(gt).collect_field_comparisons(recursive, pred)
        if direct_collector
        else result["field_comparisons"]
    )
    assert non_matches == []
    assert [(row["expected_key"], row["actual_key"], row["match"]) for row in rows] == [
        ("values[1]", "values[2]", True),
        ("values[3]", "values[0]", True),
    ]


def test_engine_recovery_after_scoring_error_does_not_reuse_partial_report_state():
    class Failable(BaseComparator):
        def _compare(self, left, right):
            if right == "error":
                raise ValueError("comparison failed")
            return float(left == right)

    class Values(StructuredModel):
        first: list[str] = ComparableField(comparator=ExactComparator())
        second: str = ComparableField(comparator=Failable())

    gt = Values(first=["a"], second="a")
    engine = ComparisonEngine(gt)
    with pytest.raises(ValueError, match="comparison failed"):
        engine.compare_with(
            Values(first=["a"], second="error"), document_non_matches=True
        )
    pred = Values(first=["x"], second="a")
    assert engine.compare_with(pred, document_non_matches=True) == gt.compare_with(
        pred,
        document_non_matches=True,
    )


@pytest.mark.parametrize("option", ["add_confidence_metrics", "add_bbox_metrics"])
def test_implicit_field_reports_reuse_accepted_child_scoring(option):
    class Changing(BaseComparator):
        calls = 0

        def _compare(self, left, right):
            type(self).calls += 1
            return 1.0 if type(self).calls <= 3 else 0.0

    class Child(StructuredModel):
        value: str = ComparableField(comparator=Changing())

    class Parent(StructuredModel):
        children: list[Child]

    with pytest.warns(UserWarning, match="Single-document"):
        result = Parent(children=[Child(value="a")]).compare_with(
            Parent(children=[Child(value="a")]), **{option: True}
        )
    assert Changing.calls == 3
    (row,) = result["field_comparisons"]
    assert row["match"] is True
    assert row["score"] == 1.0


@pytest.mark.parametrize("none_first", [False, True])
def test_direct_collectors_share_nullable_list_dispatch(none_first):
    class Nullable(StructuredModel):
        items: list[Item | None]

    items = [None, Item(code="a")] if none_first else [Item(code="a"), None]
    gt, pred = Nullable(items=items), Nullable(items=list(reversed(items)))
    recursive = gt.compare_recursive(pred)
    result = gt.compare_with(
        pred, document_non_matches=True, document_field_comparisons=True
    )
    assert (
        NonMatchCollector(gt).collect_enhanced_non_matches(recursive, pred)
        == result["non_matches"]
        == []
    )
    rows = FieldComparisonCollector(gt).collect_field_comparisons(recursive, pred)
    assert rows == result["field_comparisons"]
    # Since #399, absent elements do not contribute a row.
    assert len(rows) == 1
    assert all(row["match"] for row in rows)


@pytest.mark.parametrize("direct_collector", [False, True])
def test_accepted_inner_list_reason_describes_element_matches(direct_collector):
    class Leaf(StructuredModel):
        match_threshold = 0.3
        first: str = ComparableField(comparator=ExactComparator())
        second: str = ComparableField(comparator=ExactComparator())
        third: str = ComparableField(comparator=ExactComparator())

    class Group(StructuredModel):
        match_threshold = 0.3
        leaves: list[Leaf] = ComparableField()

    class Root(StructuredModel):
        groups: list[Group]

    gt = Root(groups=[Group(leaves=[Leaf(first="a", second="b", third="c")])])
    pred = Root(groups=[Group(leaves=[Leaf(first="a", second="x", third="y")])])
    result = gt.compare_with(
        pred,
        include_confusion_matrix=True,
        document_non_matches=True,
        document_field_comparisons=True,
    )
    counts = result["confusion_matrix"]["fields"]["groups"]["fields"]["leaves"][
        "overall"
    ]
    assert (counts["tp"], counts["fd"], counts["fa"], counts["fn"]) == (1, 0, 0, 0)
    rows = (
        FieldComparisonCollector(gt).collect_field_comparisons(
            gt.compare_recursive(pred), pred
        )
        if direct_collector
        else result["field_comparisons"]
    )
    assert [
        (
            row["expected_key"],
            row["actual_key"],
            row["expected_value"],
            row["actual_value"],
            row["match"],
        )
        for row in rows
    ] == [
        ("groups[0].leaves[0].first", "groups[0].leaves[0].first", "a", "a", True),
        ("groups[0].leaves[0].second", "groups[0].leaves[0].second", "b", "x", False),
        ("groups[0].leaves[0].third", "groups[0].leaves[0].third", "c", "y", False),
    ]
    assert {entry["field_path"] for entry in result["non_matches"]} == {
        "groups[0].leaves[0].second",
        "groups[0].leaves[0].third",
    }


@pytest.mark.parametrize("absent", [None, float("nan")], ids=["none", "nan"])
@pytest.mark.parametrize("nested", [False, True])
def test_sparse_reordered_lists_reuse_the_correct_child_results(absent, nested):
    class CountingExact(BaseComparator):
        calls = 0

        def _compare(self, left, right):
            type(self).calls += 1
            return float(left == right)

    class Row(StructuredModel):
        match_threshold = 0.4
        code: str = ComparableField(comparator=CountingExact())
        detail: str = ComparableField(comparator=CountingExact())

    class Rows(StructuredModel):
        match_threshold = 0.4
        rows: list[Any]

    class Root(StructuredModel):
        groups: list[Any]

    gt = Rows(
        rows=[absent, Row(code="a", detail="aa"), absent, Row(code="b", detail="bb")]
    )
    pred = Rows(
        rows=[Row(code="b", detail="bb"), absent, absent, Row(code="a", detail="xx")]
    )
    prefix = ""
    if nested:
        gt, pred = Root(groups=[absent, gt]), Root(groups=[pred, absent])
        prefix = "groups[1]."
    baseline = gt.compare_with(pred, include_confusion_matrix=True)
    calls = CountingExact.calls
    CountingExact.calls = 0
    result = gt.compare_with(
        pred,
        include_confusion_matrix=True,
        document_non_matches=True,
        document_field_comparisons=True,
    )
    assert result["overall_score"] == baseline["overall_score"]
    assert result["confusion_matrix"] == baseline["confusion_matrix"]
    assert [entry["field_path"] for entry in result["non_matches"]] == [
        prefix + "rows[1].detail"
    ]
    expected_prefix = "groups[1]." if nested else ""
    actual_prefix = "groups[0]." if nested else ""
    assert [
        (
            row["expected_key"],
            row["actual_key"],
            row["expected_value"],
            row["actual_value"],
            row["match"],
        )
        for row in result["field_comparisons"]
    ] == [
        (
            expected_prefix + "rows[1].code",
            actual_prefix + "rows[3].code",
            "a",
            "a",
            True,
        ),
        (
            expected_prefix + "rows[1].detail",
            actual_prefix + "rows[3].detail",
            "aa",
            "xx",
            False,
        ),
        (
            expected_prefix + "rows[3].code",
            actual_prefix + "rows[0].code",
            "b",
            "b",
            True,
        ),
        (
            expected_prefix + "rows[3].detail",
            actual_prefix + "rows[0].detail",
            "bb",
            "bb",
            True,
        ),
    ]
    assert CountingExact.calls == calls
    assert "pair_results" not in json.dumps(result, default=str)
