"""Decision fields survive a ``to_stickler_config()`` / ``model_from_json()`` round trip."""

import json
import warnings
from typing import List, Optional

import pytest

from stickler import ComparableField, StructuredModel
from stickler.decisions import Choice, Noul, Score, decision_fields
from stickler.decisions.primitives import decision_paths
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
    BulkStructuredModelEvaluator,
)

pytestmark = pytest.mark.filterwarnings("ignore:Decision field .* answered decisions")


class Triage(StructuredModel):
    queue: Optional[str] = Choice(criteria=["billing", "sales"])
    urgent: Optional[bool] = Noul(on_invalid="missing")
    severity: Optional[int] = Score(criteria=["low", "mid", "high"], weight=2.0)


class Ticket(StructuredModel):
    title: str = ComparableField()
    triage: Optional[Triage] = None


class Queue(StructuredModel):
    tickets: List[Triage]


def _rebuild(model):
    """The model ``model_from_json()`` builds from a JSON-serialised export."""
    config = json.loads(json.dumps(model.to_stickler_config()))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return StructuredModel.model_from_json(config)


ANSWERS = {
    "queue": {"type": "choice", "probabilities": {"billing": 0.9, "sales": 0.1}},
    "urgent": {"type": "noul", "noul": 0.8},
    "severity": {"type": "score", "probabilities": {"low": 0.1, "mid": 0.7, "high": 0.2}},
}


def test_config_records_each_question():
    fields = Triage.to_stickler_config()["fields"]
    assert fields["queue"]["decision"] == {"type": "choice", "criteria": ["billing", "sales"]}
    assert fields["urgent"]["decision"] == {"type": "noul", "on_invalid": "missing"}
    assert fields["severity"]["decision"] == {"type": "score", "criteria": ["low", "mid", "high"]}


def test_round_trip_keeps_the_decision_specs():
    rebuilt = _rebuild(Triage)
    assert decision_fields(rebuilt) == decision_fields(Triage)
    assert rebuilt.model_fields["severity"].json_schema_extra is not None
    assert rebuilt._get_comparison_info("severity").weight == 2.0


def test_round_trip_leaves_an_unasked_question_out():
    rebuilt = _rebuild(Triage)
    expected = Triage(queue="billing").compare_with(Triage(queue="billing", urgent=True))
    got = rebuilt(queue="billing").compare_with(rebuilt(queue="billing", urgent=True))
    assert got["field_scores"] == expected["field_scores"] == {"queue": 1.0}
    assert got["overall_score"] == expected["overall_score"]


def test_round_trip_reads_answer_objects():
    rebuilt = _rebuild(Triage)
    pred = rebuilt.from_json(ANSWERS)
    assert (pred.queue, pred.urgent, pred.severity) == ("billing", True, 1)
    # on_invalid="missing" survives: a malformed answer scores as no answer.
    bad = dict(ANSWERS, urgent={"type": "noul", "noul": 1.5})
    assert rebuilt.from_json(bad).urgent is None


def test_round_trip_gives_the_same_decision_metrics():
    def run(model):
        ev = BulkStructuredModelEvaluator(target_schema=model)
        for i, gold in enumerate(
            [dict(queue="billing", urgent=True, severity=1), dict(queue="sales", urgent=False, severity=2)]
        ):
            ev.update(model(**gold), model.from_json(ANSWERS), doc_id=f"d{i}")
        return ev.compute().decision_metrics

    assert json.dumps(run(_rebuild(Triage)), sort_keys=True, default=str) == json.dumps(
        run(Triage), sort_keys=True, default=str
    )


@pytest.mark.parametrize("model", [Ticket, Queue], ids=["nested", "list"])
def test_round_trip_keeps_nested_and_list_decision_fields(model):
    assert {p: s.kind for p, s in decision_paths(_rebuild(model)).items()} == {
        p: s.kind for p, s in decision_paths(model).items()
    }


def _config(**field):
    return {"model_name": "M", "fields": {"q": {"type": "bool", "decision": {"type": "noul"}, **field}}}


@pytest.mark.parametrize(
    "field, message",
    [
        ({"comparator": "LevenshteinComparator"}, "scored by exact match at threshold 1.0"),
        ({"threshold": 0.5}, "scored by exact match at threshold 1.0"),
        ({"decision": "noul"}, "must be an object with a 'type'"),
        ({"decision": {"type": "vote"}}, "Invalid 'decision' on field 'q'"),
        ({"decision": {"type": "noul", "on_invalid": "skip"}}, "Invalid 'decision' on field 'q'"),
        ({"type": "str"}, "so its type is 'bool', got 'str'"),
    ],
    ids=["comparator", "threshold", "not-an-object", "unknown-kind", "bad-on-invalid", "wrong-type"],
)
def test_a_decision_key_that_cannot_hold_is_refused(field, message):
    with pytest.raises(ValueError, match=message):
        StructuredModel.model_from_json(_config(**field))


def test_an_optional_type_is_accepted():
    m = StructuredModel.model_from_json(_config(type="Optional[bool]"))
    assert decision_fields(m)["q"].kind == "noul"


class WithDefaults(StructuredModel):
    queue: Optional[str] = Choice(criteria=["billing", "sales"], default="billing")
    severity: Optional[int] = Score(criteria=["low", "mid", "high"], default=1)
    note: str = ComparableField()


def test_round_trip_keeps_a_decision_default():
    rebuilt = _rebuild(WithDefaults)
    for model in (WithDefaults, rebuilt):
        got = model(note="x").compare_with(model(queue="sales", note="x"))["field_scores"]
        assert got == {"queue": 0.0, "severity": 1.0, "note": 1.0}
    assert rebuilt(note="x").queue == "billing"
    # and a second export writes the same default
    assert _rebuild(rebuilt).model_fields["queue"].default == "billing"


class WithRequired(StructuredModel):
    c: Optional[str] = Choice(criteria=["x", "y"], default=...)
    note: str = ComparableField()


def test_round_trip_keeps_a_required_decision_field():
    rebuilt = _rebuild(WithRequired)
    for model in (WithRequired, rebuilt, _rebuild(rebuilt)):
        assert model.model_fields["c"].is_required()
        with pytest.raises(ValueError, match="c"):
            model(note="x")
        assert model(c=None, note="x").c is None  # required, but may be unasked


@pytest.mark.parametrize(
    "field, required",
    [({}, False), ({"required": False}, False), ({"required": True}, True),
     ({"required": True, "default": "x"}, True)],
    ids=["unset", "false", "true", "true-beats-default"],
)
def test_a_choice_config_reads_required_as_a_plain_field_does(field, required):
    config = {"model_name": "M", "fields": {"q": {
        "type": "str", "decision": {"type": "choice", "criteria": ["x", "y"]}, **field}}}
    assert StructuredModel.model_from_json(config).model_fields["q"].is_required() is required


@pytest.mark.parametrize(
    "field, message",
    [
        ({"alias": "Q"}, "does not support 'alias'"),
        ({"default": "retail"}, "Invalid default for decision field 'q'"),
    ],
    ids=["alias", "default-not-an-option"],
)
def test_a_choice_config_that_cannot_hold_is_refused(field, message):
    config = {"model_name": "M", "fields": {"q": {
        "type": "str", "decision": {"type": "choice", "criteria": ["billing", "sales"]}, **field}}}
    with pytest.raises(ValueError, match=message):
        StructuredModel.model_from_json(config)


def _schema(**prop):
    return {"type": "object", "title": "M", "properties": {"q": {
        "type": ["string", "null"], "x-aws-stickler-decision": {"type": "choice", "criteria": ["billing", "sales"]},
        **prop}}}


def test_the_schema_importer_reads_a_decision_default():
    m = StructuredModel.from_json_schema(_schema(default="sales"))
    assert m().q == "sales"


def test_the_schema_importer_refuses_a_default_that_is_not_an_answer():
    with pytest.raises(ValueError, match="Invalid default for decision field 'q'"):
        StructuredModel.from_json_schema(_schema(default="retail"))
