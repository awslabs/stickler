"""``required_match`` through both exports and both imports."""

from typing import List, Optional

import pytest

from stickler.decisions import Choice
from stickler.structured_object_evaluator import ComparableField, StructuredModel

from .test_required_match import (
    MATCHED_PAIR,
    UNMATCHED_PAIR,
    LooseFrame,
    compared,
    detection,
    exact,
    list_counts,
)

SCHEMA_KEY = "x-aws-stickler-required-match"

ROUND_TRIPS = [
    pytest.param(
        lambda cls: StructuredModel.from_json_schema(cls.to_json_schema()), id="schema"
    ),
    pytest.param(
        lambda cls: StructuredModel.model_from_json(cls.to_stickler_config()),
        id="config",
    ),
]


class Item(StructuredModel):
    match_threshold = 0.5
    label: str = exact(required_match=True)
    x: Optional[float] = exact(required_match=True)
    y: float = exact()
    note: str = exact()


class Batch(StructuredModel):
    detections: List[Item] = ComparableField()


def schema_with(prop):
    return {"type": "object", "properties": {"value": prop}}


def config_with(field):
    return {"fields": {"value": {"comparator": "ExactComparator", **field}}}


@pytest.mark.parametrize("round_trip", ROUND_TRIPS)
@pytest.mark.parametrize(
    "changed", [{"label": "car"}, {"x": 9.0}, {"x": None}, {"y": 9.0}, {}]
)
def test_a_round_trip_scores_as_the_original_does(round_trip, changed):
    gt = [detection(), detection(label="bus", x=5.0)]
    pred = [{**detection(), **changed}, detection(label="bus", x=5.0)]

    rebuilt = round_trip(Batch)

    assert compared(rebuilt, gt, pred) == compared(Batch, gt, pred)


@pytest.mark.parametrize("round_trip", ROUND_TRIPS)
def test_a_second_round_trip_keeps_the_veto(round_trip):
    rebuilt = round_trip(round_trip(Batch))

    assert list_counts(rebuilt, [detection()], [detection(label="car")]) == (
        UNMATCHED_PAIR
    )


@pytest.mark.parametrize("round_trip", ROUND_TRIPS)
def test_a_required_decision_field_survives_a_round_trip(round_trip):
    class Asked(StructuredModel):
        label: Optional[str] = Choice(["person", "car"], required_match=True)
        note: str = exact(weight=9.0)

    class Batch(StructuredModel):
        detections: List[Asked] = ComparableField()

    gt, pred = [{"label": "person", "note": "n"}], [{"label": "car", "note": "n"}]

    rebuilt = round_trip(Batch)

    assert list_counts(rebuilt, gt, gt) == MATCHED_PAIR
    assert list_counts(rebuilt, gt, pred) == UNMATCHED_PAIR


def test_only_a_field_that_sets_it_exports_the_key():
    properties = Item.to_json_schema()["properties"]
    fields = Item.to_stickler_config()["fields"]

    assert {name for name in properties if SCHEMA_KEY in properties[name]} == {
        "label",
        "x",
    }
    assert {name for name in fields if "required_match" in fields[name]} == {
        "label",
        "x",
    }
    assert "required_match" not in str(LooseFrame.to_stickler_config())


NESTED = {"type": "object", "properties": {"a": {"type": "string"}}}


@pytest.mark.parametrize(
    "prop",
    [
        {"type": "array", "items": {"type": "string"}},
        {"type": "array", "items": NESTED},
        {"type": "object"},
        {"type": ["string", "integer"]},
        NESTED,
    ],
)
def test_the_schema_import_refuses_a_field_that_cannot_be_required(prop):
    with pytest.raises(ValueError, match="'value' sets required_match=True"):
        StructuredModel.from_json_schema(schema_with({**prop, SCHEMA_KEY: True}))


@pytest.mark.parametrize("type_string", ["List[str]", "dict", "Union[str, int]"])
def test_the_config_import_refuses_a_field_that_cannot_be_required(type_string):
    with pytest.raises(ValueError, match="'value' sets required_match=True"):
        StructuredModel.model_from_json(
            config_with({"type": type_string, "required_match": True})
        )


@pytest.mark.parametrize("type_string", ["structured_model", "list_structured_model"])
def test_the_config_import_refuses_a_nested_model_field(type_string):
    config = {
        "type": type_string,
        "required_match": True,
        "fields": {"a": {"type": "str", "comparator": "ExactComparator"}},
    }

    with pytest.raises(ValueError, match="'value' sets required_match=True"):
        StructuredModel.model_from_json({"fields": {"value": config}})


def test_both_imports_refuse_a_nested_object_with_a_required_field():
    schema = schema_with(
        {"type": "object", "properties": {"a": {"type": "string", SCHEMA_KEY: True}}}
    )
    leaf = {"type": "str", "comparator": "ExactComparator", "required_match": True}
    config = {"fields": {"value": {"type": "structured_model", "fields": {"a": leaf}}}}

    with pytest.raises(ValueError, match="is a nested"):
        StructuredModel.from_json_schema(schema)
    with pytest.raises(ValueError, match="is a nested"):
        StructuredModel.model_from_json(config)


@pytest.mark.parametrize("value", ["true", 1, None])
def test_both_imports_refuse_a_value_that_is_not_a_boolean(value):
    decision = {"x-aws-stickler-decision": {"type": "choice", "criteria": ["a", "b"]}}
    for extra in ({}, decision):
        with pytest.raises(ValueError, match=f"{SCHEMA_KEY} must be a boolean"):
            StructuredModel.from_json_schema(
                schema_with({"type": "string", SCHEMA_KEY: value, **extra})
            )
    with pytest.raises(ValueError, match="'required_match' must be boolean"):
        StructuredModel.model_from_json(
            config_with({"type": "str", "required_match": value})
        )
