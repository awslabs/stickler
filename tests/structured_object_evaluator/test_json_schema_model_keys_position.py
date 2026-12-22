"""Object-level keys raise on a node that generates no class, wherever it is."""

import re

import pytest

from stickler import StructuredModel

MODEL_KEYS = {
    "x-aws-stickler-match-threshold": 0.8,
    "x-aws-stickler-model-name": "Address",
    "x-aws-stickler-infer-unspecified": True,
}
CLASS = {"type": "object", "properties": {"street": {"type": "string"}}}
CLASSLESS = {
    "free_form": {"type": "object"},
    "mapping": {"type": "object", "additionalProperties": {"type": "string"}},
    "nullable": {"type": ["object", "null"]},
    "scalar": {"type": "string"},
    "enum": {"enum": ["a", "b"]},
    "array": {"type": "array", "items": CLASS},
    "any_of": {"anyOf": [CLASS, {"type": "null"}]},
}
POSITIONS = {
    "property": (lambda node: node, "v"),
    "items": (lambda node: {"type": "array", "items": node}, "v[]"),
    "arm": (lambda node: {"oneOf": [node, {"type": "null"}]}, "v[0]"),
    "arm_of_items": (
        lambda node: {"type": "array", "items": {"anyOf": [node, {"type": "null"}]}},
        "v[][0]",
    ),
    "definition": (None, "$defs.Node"),
}


def _import(position, node):
    schema = {"type": "object", "properties": {"v": {"$ref": "#/$defs/Node"}}}
    if position == "definition":
        schema["$defs"] = {"Node": node}
    else:
        schema["properties"]["v"] = POSITIONS[position][0](node)
    return StructuredModel.from_json_schema(schema)


@pytest.mark.parametrize("key", MODEL_KEYS)
@pytest.mark.parametrize("shape", CLASSLESS)
@pytest.mark.parametrize("position", POSITIONS)
def test_a_model_key_raises_where_no_class_is_generated(position, shape, key):
    _import(position, CLASSLESS[shape])
    path = re.escape(POSITIONS[position][1])
    with pytest.raises(ValueError, match=f"'{key}' is not read on .*'{path}'"):
        _import(position, {**CLASSLESS[shape], key: MODEL_KEYS[key]})


@pytest.mark.parametrize("position", POSITIONS)
def test_model_keys_are_accepted_where_a_class_is_generated(position):
    _import(position, {**CLASS, **MODEL_KEYS})


def test_field_keys_are_still_read_on_a_free_form_object():
    node = {
        "type": "object",
        "x-aws-stickler-comparator": "ANLSStarComparator",
        "x-aws-stickler-threshold": 0.9,
        "x-aws-stickler-weight": 2.0,
    }
    info = _import("property", node)._get_comparison_info("v")
    assert (type(info.comparator).__name__, info.threshold, info.weight) == (
        "ANLSStarComparator",
        0.9,
        2.0,
    )


def test_a_model_key_raises_on_a_free_form_target_under_an_extension_key():
    schema = {
        "type": "object",
        "properties": {"v": {"$ref": "#/x-shared/properties/node"}},
        "x-shared": {
            "properties": {
                "node": {"type": "object", "x-aws-stickler-match-threshold": 0.8}
            }
        },
    }
    with pytest.raises(ValueError, match="is not read on field"):
        StructuredModel.from_json_schema(schema)
