"""A fixed-length tuple in JSON Schema: ``prefixItems``, written and read.

``to_json_schema()`` writes ``Tuple[...]`` as an array with one ``prefixItems``
schema per element, and ``from_json_schema()`` reads that form back.
"""

import json
import warnings
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

import pytest
from pydantic import BaseModel

from stickler import (
    BBoxIoUComparator,
    ComparableField,
    PointDistanceComparator,
    StructuredModel,
)

NUMBER = {"type": "number"}
PAIR = {"type": "array", "prefixItems": [NUMBER, NUMBER]}


class Plain(BaseModel):
    a: str


class Card(StructuredModel):
    a: str = ComparableField(default=...)


def _import(prop, required=True, **root):
    return StructuredModel.from_json_schema(
        {
            "type": "object",
            "properties": {"value": prop},
            "required": ["value"] if required else [],
            **root,
        }
    )


def _annotation(model):
    return model.model_fields["value"].annotation


@pytest.mark.parametrize(
    "annotation, gt, pred, rebuilt_as",
    [
        (Tuple[float, float], (1.0, 2.0), (1.0, 3.0), None),
        (Tuple[float, int, str], (1.0, 2, "a"), (1.0, 2, "b"), None),
        (Tuple[Tuple[int, int], str], ((1, 2), "a"), ((1, 3), "a"), None),
        (Tuple[Optional[int], int], (None, 2), (1, 2), None),
        (Tuple[List[int], int], ([1], 2), ([1], 3), None),
        (Optional[Tuple[int, int]], (1, 2), (1, 3), None),
        (List[Tuple[int, int]], [(1, 2), (3, 4)], [(1, 2), (3, 5)], None),
        (List[Optional[Tuple[int, int]]], [(1, 2), None], [(1, 3), None], None),
        (List[List[Tuple[int, int]]], [[(1, 2)]], [[(1, 3)]], None),
        (
            Tuple[Dict[str, int], int],
            ({"a": 1}, 2),
            ({"a": 2}, 2),
            Tuple[dict, int],
        ),
        (Tuple[Plain, int], (Plain(a="x"), 1), (Plain(a="y"), 1), Tuple[dict, int]),
        (Tuple[Card, int], (Card(a="x"), 1), (Card(a="y"), 1), Tuple[dict, int]),
        (
            Tuple[Optional[Card], int],
            (None, 1),
            (Card(a="y"), 1),
            Tuple[Optional[dict], int],
        ),
    ],
)
def test_a_tuple_field_round_trips_with_its_type_and_scores(
    annotation, gt, pred, rebuilt_as
):
    class Holder(StructuredModel):
        value: annotation = ComparableField(default=...)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        schema = Holder.to_json_schema()
    rebuilt = StructuredModel.from_json_schema(json.loads(json.dumps(schema)))
    assert _annotation(rebuilt) == (rebuilt_as or annotation)

    def score(model, left, right):
        # Through JSON, as a document loaded from disk is.
        left, right = (
            Holder(value=value).model_dump(mode="json", include={"value"})
            if model is rebuilt
            else {"value": value}
            for value in (left, right)
        )
        return model(**left).compare_with(model(**right))["overall_score"]

    assert score(rebuilt, gt, pred) == score(Holder, gt, pred) < 1.0
    assert score(rebuilt, gt, gt) == score(Holder, gt, gt) == 1.0


def test_the_export_fixes_the_length():
    class Holder(StructuredModel):
        value: Tuple[float, int] = ComparableField(default=...)

    exported = Holder.to_json_schema()["properties"]["value"]
    assert (exported["minItems"], exported["maxItems"]) == (2, 2)


def test_a_tuple_keeps_its_comparator():
    class Shapes(StructuredModel):
        box: Tuple[float, float, float, float] = ComparableField(
            comparator=BBoxIoUComparator(), threshold=0.5
        )
        point: Tuple[float, float] = ComparableField(
            comparator=PointDistanceComparator(max_distance=10)
        )

    gt = {"box": (0.0, 0.0, 10.0, 10.0), "point": (0.0, 0.0)}
    pred = {"box": (0.0, 0.0, 10.0, 8.0), "point": (3.0, 0.0)}
    rebuilt = StructuredModel.from_json_schema(Shapes.to_json_schema())
    for model in (Shapes, rebuilt):
        scores = model(**gt).compare_with(model(**pred))["field_scores"]
        assert scores == pytest.approx({"box": 0.8, "point": 0.7})


@pytest.mark.parametrize(
    "annotation",
    [
        Tuple[int, ...],
        tuple,
        Tuple[Decimal, int],
        Tuple[Tuple[int, ...], int],
        Tuple[Any, int],
    ],
)
def test_a_tuple_with_no_json_type_is_still_a_string_and_warns(annotation):
    class Holder(StructuredModel):
        value: annotation = ComparableField()

    with pytest.warns(UserWarning, match="field 'Holder.value' has no export type"):
        schema = Holder.to_json_schema()
    assert schema["properties"]["value"]["type"] == "string"


@pytest.mark.parametrize(
    "prop, expected",
    [
        (PAIR, Tuple[float, float]),
        ({**PAIR, "items": False}, Tuple[float, float]),
        ({**PAIR, "minItems": 2, "maxItems": 2}, Tuple[float, float]),
        ({"prefixItems": [NUMBER, NUMBER]}, Tuple[float, float]),
        ({**PAIR, "type": ["array", "null"]}, Optional[Tuple[float, float]]),
        ({"anyOf": [PAIR, {"type": "null"}]}, Optional[Tuple[float, float]]),
        ({"$ref": "#/$defs/Pair"}, Tuple[float, float]),
        ({"type": "array", "items": {"$ref": "#/$defs/Pair"}}, List[Tuple[float, float]]),
        (
            {
                "type": "array",
                "prefixItems": [{"$ref": "#/$defs/Pair"}, {"$ref": "#/$defs/Leaf"}],
            },
            Tuple[Tuple[float, float], dict],
        ),
        (
            # Widened as any property is, so an invalid value is scored.
            {
                "type": "array",
                "prefixItems": [
                    {"type": "string", "format": "date"},
                    {"enum": ["a", "b"]},
                ],
            },
            Tuple[str, str],
        ),
        # An `items` schema allows further elements, so this is a list.
        ({**PAIR, "items": NUMBER}, List[float]),
    ],
)
def test_prefix_items_import_as_a_tuple(prop, expected):
    defs = {
        "Pair": PAIR,
        "Leaf": {"type": "object", "properties": {"a": {"type": "string"}}},
    }
    assert _annotation(_import(prop, **{"$defs": defs})) == expected


def test_a_pydantic_tuple_schema_imports():
    class Shape(BaseModel):
        value: Tuple[float, float]
        label: Optional[Tuple[int, str]] = None

    rebuilt = StructuredModel.from_json_schema(Shape.model_json_schema())
    assert _annotation(rebuilt) == Tuple[float, float]
    assert rebuilt(value=[1, 2]).label is None


def test_an_imported_tuple_defaults_to_an_exact_comparison_of_the_whole():
    info = _import(PAIR)._get_comparison_info("value")
    assert type(info.comparator).__name__ == "ExactComparator"
    assert info.threshold == 1.0


def test_field_keys_description_and_default_are_read():
    model = _import(
        {
            **PAIR,
            "description": "a point",
            "default": [3, 4],
            "x-aws-stickler-weight": 2.0,
            "x-aws-stickler-comparator": "PointDistanceComparator",
            "x-aws-stickler-comparator-config": {"max_distance": 10},
        },
        required=False,
    )
    info = model._get_comparison_info("value")
    assert (type(info.comparator).__name__, info.weight) == (
        "PointDistanceComparator",
        2.0,
    )
    assert model.model_fields["value"].description == "a point"
    assert model().value == (3, 4)
    # The stand-in object the schema library parses does not reach the model.
    assert "internal" not in json.dumps(model.model_json_schema())
    assert "item_0" not in json.dumps(model.model_json_schema())


@pytest.mark.parametrize(
    "prop, message",
    [
        ({"type": "array", "prefixItems": []}, "one schema object per element"),
        ({"type": "array", "prefixItems": [True]}, "one schema object per element"),
        ({**PAIR, "maxItems": 3}, "disagrees with its 2 elements"),
        ({**PAIR, "minItems": 3}, "disagrees with its 2 elements"),
        (
            {"type": "array", "prefixItems": [{**NUMBER, "x-aws-stickler-weight": 2}]},
            "is not read on tuple element 'value.prefixItems\\[0\\]'. It belongs on "
            "the property that holds the tuple",
        ),
        (
            {"type": "array", "prefixItems": [{**NUMBER, "x-aws-stickler-wieght": 2}]},
            "Unrecognized Stickler extension",
        ),
    ],
)
def test_a_tuple_schema_that_cannot_be_read_raises(prop, message):
    with pytest.raises(ValueError, match=message):
        _import(prop)


KEYED = {
    "field": {
        "type": "object",
        "properties": {
            "a": {"type": "string", "x-aws-stickler-comparator": "ExactComparator"}
        },
    },
    "model": {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "x-aws-stickler-match-threshold": 0.9,
    },
}


@pytest.mark.parametrize("key", KEYED)
@pytest.mark.parametrize(
    "wrap",
    [
        lambda node: {"type": "object", "properties": {"b": node}},
        lambda node: {"type": "array", "items": node},
        lambda node: {"anyOf": [node, {"type": "null"}]},
        lambda node: {"allOf": [node]},
        lambda node: {"type": "array", "prefixItems": [node]},
    ],
    ids=["property", "items", "anyOf", "allOf", "tuple"],
)
def test_a_key_anywhere_inside_an_element_raises(wrap, key):
    """An object inside a tuple is a ``dict``, so nothing there reads a key."""
    with pytest.raises(ValueError, match="is not read on tuple element"):
        _import({"type": "array", "prefixItems": [wrap(KEYED[key])]})


@pytest.mark.parametrize("key", KEYED)
@pytest.mark.parametrize(
    "wrap",
    [
        lambda ref: ref,
        lambda ref: {"type": "object", "properties": {"b": ref}},
        lambda ref: {"type": "array", "items": ref},
        lambda ref: {"$ref": "#/$defs/Alias"},
        lambda ref: {"$ref": "#/$defs/Holder"},
    ],
    ids=["element", "property", "items", "alias", "nested"],
)
def test_a_key_in_a_definition_only_an_element_uses_raises(wrap, key):
    ref = {"$ref": "#/$defs/D"}
    definitions = {
        "D": KEYED[key],
        "Alias": ref,
        "Holder": {"type": "object", "properties": {"d": ref, "h": {"$ref": "#/$defs/Holder"}}},
    }
    with pytest.raises(ValueError, match="is not read on tuple element .*D"):
        _import(
            {"type": "array", "prefixItems": [wrap(ref)]}, **{"$defs": definitions}
        )


def test_a_tuple_under_all_of_in_a_definition_an_element_uses_raises():
    with pytest.raises(ValueError, match="Unsupported allOf .* fixed-length tuple"):
        _import(
            {"type": "array", "prefixItems": [{"$ref": "#/$defs/D"}]},
            **{"$defs": {"D": {"allOf": [PAIR]}}},
        )


@pytest.mark.parametrize("ref", ["#/properties/c", "#/$defs/Holder/properties/d"])
def test_a_property_an_element_also_references_keeps_its_keys(ref):
    """The class is built where the property is, whatever else points at it."""
    StructuredModel.from_json_schema(
        {
            "type": "object",
            "properties": {
                "t": {"type": "array", "prefixItems": [{"$ref": ref}]},
                "c": KEYED["model"],
                "h": {"$ref": "#/$defs/Holder"},
            },
            "$defs": {
                "Holder": {"type": "object", "properties": {"d": KEYED["model"]}},
                # Nothing uses this one, so nothing it holds is checked.
                "Unused": {"type": "array", "prefixItems": [{"$ref": "#/$defs/E"}]},
                "E": KEYED["model"],
            },
        }
    )


def test_a_definition_shared_with_an_element_keeps_its_keys():
    card = {"$ref": "#/$defs/Card"}
    model = _import(
        {
            "type": "object",
            "properties": {"c": card, "t": {"type": "array", "prefixItems": [card]}},
            "required": ["t"],
        },
        **{"$defs": {"Card": KEYED["model"]}},
    )
    fields = _annotation(model).model_fields
    assert fields["t"].annotation == Tuple[dict]
    assert "0.9" in json.dumps(model.to_json_schema())


@pytest.mark.parametrize(
    "arm",
    [
        PAIR,
        {"$ref": "#/$defs/Pair"},
        {"$ref": "#/$defs/Alias"},
        {**PAIR, "type": ["array", "null"]},
        {"anyOf": [PAIR, {"type": "null"}]},
    ],
    ids=["inline", "ref", "alias", "nullable", "anyOf"],
)
@pytest.mark.parametrize(
    "wrap",
    [
        lambda node: node,
        lambda node: {"type": "array", "items": node},
        lambda node: {"type": "array", "prefixItems": [node]},
    ],
    ids=["property", "items", "tuple"],
)
def test_a_tuple_under_all_of_raises(wrap, arm):
    """The arms merge into an object, which would reject every array."""
    definitions = {"Pair": PAIR, "Alias": {"$ref": "#/$defs/Pair"}}
    with pytest.raises(ValueError, match="Unsupported allOf .* fixed-length tuple"):
        _import(wrap({"allOf": [arm], "description": "x"}), **{"$defs": definitions})


def test_a_property_named_prefix_items_is_a_name():
    model = StructuredModel.from_json_schema(
        {"type": "object", "properties": {"prefixItems": {"type": "string"}}}
    )
    assert model(prefixItems="a").prefixItems == "a"
