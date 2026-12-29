"""Regression tests for the independent review of the decision-model branch."""

import gc
import json
import weakref
from typing import List, Optional

import pytest
from pydantic import create_model

import stickler
from stickler import ComparableField, StructuredModel
from stickler.decisions import Choice, Noul, confidence_intervals
from stickler.decisions.primitives import decision_paths, has_decision_fields
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
    BulkStructuredModelEvaluator,
)


def noul(p):
    return {"type": "noul", "noul": p}


def choice(a):
    return {"type": "choice", "probabilities": {"ask": a, "complain": round(1 - a, 6)}}


class Msg(StructuredModel):
    text: Optional[str] = ComparableField()
    intent: Optional[str] = Choice(criteria=["ask", "complain"])


class Cust(StructuredModel):
    vip: Optional[bool] = Noul()
    msgs: Optional[List[Msg]] = None


class Doc(StructuredModel):
    cust: Optional[Cust] = None
    msgs: Optional[List[Msg]] = None


class Flat(StructuredModel):
    urgent: Optional[bool] = Noul()
    intent: Optional[str] = Choice(criteria=["ask", "complain"])


def test_forward_reference_is_not_cached_empty():
    class Outer(StructuredModel):
        inner: Optional["Inner"] = None

    has_decision_fields(Outer)  # asked before Inner exists

    class Inner(StructuredModel):
        vip: Optional[bool] = Noul()

    Outer.model_rebuild()
    assert decision_paths(Outer) == {"inner.vip": decision_paths(Inner)["vip"]}
    pred = Outer.from_json({"inner": {"vip": noul(0.2)}})
    assert pred.inner.vip is False
    ev = BulkStructuredModelEvaluator(target_schema=Outer)
    assert "decision_metrics" in [a.name for a in ev._accumulators]


def test_path_cache_does_not_keep_classes_alive():
    refs = []
    for i in range(20):
        cls = create_model(
            f"M{i}", __base__=StructuredModel, a=(Optional[str], ComparableField())
        )
        cls.from_json({"a": "x"})
        refs.append(weakref.ref(cls))
        del cls
    gc.collect()
    assert sum(r() is not None for r in refs) == 0


def test_document_with_nothing_asked_has_no_evaluation_score():
    r = Flat().compare_with(Flat.from_json({}))

    assert r["overall_score"] == pytest.approx(1.0)
    assert r["unscored"] is True
    assert r["field_scores"] == {}
    assert Flat().compare(Flat.from_json({})) == pytest.approx(1.0)


def test_unasked_adds_no_counts_and_no_confidence_pair():
    gold = Flat(intent="ask")  # urgent not asked
    pred = Flat.from_json({"intent": choice(0.9), "urgent": noul(0.9)})
    r = gold.compare_with(
        pred, include_confusion_matrix=True, document_field_comparisons=True
    )
    overall = r["confusion_matrix"]["overall"]
    assert (overall["tp"], overall["fa"], overall["fp"], overall["tn"]) == (1, 0, 0, 0)
    assert [row["expected_key"] for row in r["field_comparisons"]] == ["intent"]


def test_list_inside_missing_nested_object_counts_as_missing():
    gold = Doc(
        cust=Cust(
            vip=True,
            msgs=[Msg(text="a", intent="ask"), Msg(text="b", intent="complain")],
        )
    )
    ev = BulkStructuredModelEvaluator(target_schema=Doc)
    ev.update(gold, Doc.from_json({}))
    fields = ev.compute().decision_metrics["fields"]
    assert fields["cust.vip"]["correctness"]["coverage"]["missing"] == 1
    assert fields["cust.msgs[].intent"]["correctness"]["coverage"] == {
        "ratio": 0.0,
        "ok": 0,
        "missing": 2,
        "rejected": 0,
    }


def test_alias_is_rejected():
    with pytest.raises(TypeError, match="alias"):
        Choice(criteria=["a", "b"], alias="queue.v2")


def test_non_optional_decision_field_is_rejected():
    with pytest.raises(TypeError, match="must be Optional"):

        class Bad(StructuredModel):
            urgent: bool = Noul()


@pytest.mark.parametrize("pred", [{}, {"msgs": [{"text": "a", "intent": choice(0.8)}]}])
def test_jsonl_round_trip_keeps_missing_decisions(tmp_path, pred):
    gold = Doc(msgs=[Msg(text="a", intent="ask"), Msg(text="b", intent="complain")])
    path = tmp_path / "results.jsonl"
    live = BulkStructuredModelEvaluator(
        target_schema=Doc, individual_results_jsonl=str(path)
    )
    live.update(gold, Doc.from_json(pred), doc_id="d1")
    expected = live.compute().decision_metrics["fields"]["msgs[].intent"]["records"]
    replay = BulkStructuredModelEvaluator(target_schema=Doc)
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        replay.update_from_comparison_result(
            rec["comparison_result"], doc_id=rec["doc_id"]
        )
    assert (
        replay.compute().decision_metrics["fields"]["msgs[].intent"]["records"]
        == expected
    )


def test_jsonl_unchanged_for_models_without_decisions(tmp_path):
    class Plain(StructuredModel):
        name: Optional[str] = ComparableField()

    path = tmp_path / "plain.jsonl"
    ev = BulkStructuredModelEvaluator(
        target_schema=Plain, individual_results_jsonl=str(path)
    )
    assert ev._has_decisions is False
    assert ev._jsonl_default(Plain(name="x")) == str(Plain(name="x"))


def test_confidence_intervals_unknown_field():
    ev = BulkStructuredModelEvaluator(target_schema=Flat)
    ev.update(Flat(intent="ask"), Flat.from_json({"intent": choice(0.9)}))
    with pytest.raises(ValueError, match="Unknown decision fields"):
        confidence_intervals(ev.compute(), fields=["nope"])


def test_public_evaluate_marks_document_with_nothing_asked_unscored():
    result = stickler.evaluate(Flat(), Flat.from_json({}))

    assert result.overall_score == pytest.approx(1.0)
    assert result.unscored is True
    assert result.field_scores == {}
    assert result.precision == pytest.approx(0.0)
    assert result.recall == pytest.approx(0.0)
    assert result.f1 == pytest.approx(0.0)
    assert result.accuracy == pytest.approx(0.0)
    assert result.matched is True
    assert "overall_score=1.000" in repr(result)
    assert "overall_score 1.000" in str(result)


def test_evaluator_format_returns_numeric_metrics_for_document_with_nothing_asked():
    result = Flat().compare_with(
        Flat.from_json({}),
        evaluator_format=True,
    )

    assert result["overall"] == {
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "accuracy": 1.0,
        "anls_score": 1.0,
    }
    assert result["fields"] == {}


def test_bulk_evaluator_excludes_unasked_document_from_weighted_overall_score():
    ev = BulkStructuredModelEvaluator(target_schema=Flat, keep_documents=True)
    # Wrong answer scores 0.0; the unasked document is excluded.
    ev.update(
        Flat(intent="ask"),
        Flat.from_json({"intent": choice(0.1)}),
        doc_id="d1",
    )
    ev.update(
        Flat(),
        Flat.from_json({"urgent": noul(0.9)}),
        doc_id="d2",
    )
    result = ev.compute()
    assert result.metrics["weighted_overall_score"] == pytest.approx(0.0)
    # The per-document rows say the same: no score, so no verdict.
    rows = {row.doc_id: (row.overall_score, row.matched) for row in result.documents}
    assert rows == {"d1": (pytest.approx(0.0), False), "d2": (None, None)}


def test_nested_unasked_decision_model_does_not_raise_in_compare_or_list():
    class Outer(StructuredModel):
        name: Optional[str] = ComparableField(default=None)
        inner: Optional[Flat] = ComparableField(default=None)

    class ListOfOuters(StructuredModel):
        items: Optional[List[Outer]] = ComparableField(default=None)

    outer_gt = Outer(name="a", inner=Flat())
    outer_pred = Outer.from_json({"name": "a", "inner": {}})
    assert outer_gt.compare(outer_pred) == pytest.approx(1.0)

    # An unscored nested model is left out of total_weight in compare() too.
    wrong_name_pred = Outer.from_json({"name": "b", "inner": {}})
    assert outer_gt.compare(wrong_name_pred) == pytest.approx(0.0)

    outer_cmp = outer_gt.compare_with(outer_pred)
    assert outer_cmp["overall_score"] == pytest.approx(1.0)
    assert outer_cmp["field_scores"] == {"name": pytest.approx(1.0)}

    list_gt = ListOfOuters(items=[Outer(name="a", inner=Flat())])
    list_pred = ListOfOuters.from_json({"items": [{"name": "a", "inner": {}}]})
    list_cmp = list_gt.compare_with(list_pred)
    assert list_cmp["overall_score"] == pytest.approx(1.0)
    assert list_cmp["field_scores"] == {"items": pytest.approx(1.0)}


def test_document_with_only_nested_unasked_decisions_scores_unscored():
    class OnlyInner(StructuredModel):
        inner: Optional[Flat] = ComparableField(default=None)

    gt = OnlyInner(inner=Flat())
    pred = OnlyInner.from_json({"inner": {}})

    cmp_result = gt.compare_with(pred, include_confusion_matrix=True)
    assert cmp_result["overall_score"] == pytest.approx(1.0)
    assert cmp_result["unscored"] is True
    assert cmp_result["field_scores"] == {}
    assert gt.compare(pred) == pytest.approx(1.0)

    eval_result = stickler.evaluate(gt, pred)
    assert eval_result.overall_score == pytest.approx(1.0)
    assert eval_result.unscored is True
    assert eval_result.field_scores == {}
    assert eval_result.matched is True
    # EvalResult rates follow the counts (overall.tp == 1 -> precision/recall/f1 == 1.0).
    assert eval_result.overall.tp == 1
    assert eval_result.precision == pytest.approx(1.0)
    assert eval_result.recall == pytest.approx(1.0)
    assert eval_result.f1 == pytest.approx(1.0)
    assert eval_result.accuracy == pytest.approx(1.0)


def test_list_item_any_field_with_unasked_model_of_different_class_does_not_raise():
    from typing import Any

    class ActionA(StructuredModel):
        urgent: Optional[bool] = Noul()

    class ActionB(StructuredModel):
        url: Optional[str] = ComparableField(default=None)

    class Item(StructuredModel):
        name: Optional[str] = ComparableField(default=None)
        action: Any = ComparableField(default=None)

    class DocWithAny(StructuredModel):
        items: Optional[List[Item]] = ComparableField(default=None)

    gt = DocWithAny(items=[Item(name="x", action=ActionA())])
    pred = DocWithAny(items=[Item(name="x", action=ActionB(url="u"))])

    result = gt.compare_with(pred, include_confusion_matrix=True)
    # Models of two classes are a false discovery whatever they hold, even when
    # the ground truth asked nothing.
    assert result["overall_score"] == pytest.approx(0.5)
    assert result["field_scores"] == {"items": pytest.approx(0.5)}
