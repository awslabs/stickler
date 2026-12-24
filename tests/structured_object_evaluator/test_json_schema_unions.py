"""A union in JSON Schema: written as a type list or ``anyOf``, and read back."""

import warnings
from decimal import Decimal
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import pytest
from pydantic import BaseModel

from stickler import ComparableField, StructuredModel


class Plain(BaseModel):
    a: str


class Card(StructuredModel):
    a: str = ComparableField(default=...)


STRING, INTEGER, OBJECT = {"type": "string"}, {"type": "integer"}, {"type": "object"}
INTEGERS = {"type": "array", "items": INTEGER}


def _holder(annotation, **field):
    class Holder(StructuredModel):
        value: annotation = ComparableField(**field)

    return Holder


def _export(annotation):
    """The field's exported type keys, and the unmapped-type warnings."""
    holder = _holder(annotation)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exported = holder.to_json_schema()["properties"]["value"]
    return (
        {k: v for k, v in exported.items() if k in ("type", "anyOf", "items")},
        [str(w.message) for w in caught if "has no export type" in str(w.message)],
    )


def _arms_sorted(schema):
    """``schema`` with its union arms in a fixed order.

    ``typing`` caches equal unions, so ``Optional[Union[int, str]]`` can be the
    ``Union[str, int, None]`` some other module wrote first, arms in that order.
    """
    if isinstance(schema, dict):
        return {key: _arms_sorted(value) for key, value in schema.items()}
    if isinstance(schema, list):
        return sorted(map(_arms_sorted, schema), key=repr)
    return schema


@pytest.mark.parametrize(
    "annotation, written, values",
    [
        (Union[int, str], {"type": ["integer", "string"]}, [1, "ab", "ax"]),
        (
            Optional[Union[int, str]],
            {"type": ["integer", "string", "null"]},
            [1, "ab", None],
        ),
        (Union[Literal["ab"], int], {"type": ["string", "integer"]}, ["ab", 1]),
        (Union[Dict[str, str], str], {"anyOf": [OBJECT, STRING]}, [{"k": "ab"}, "ab"]),
        (
            Optional[Union[List[int], str]],
            {"anyOf": [INTEGERS, STRING, {"type": "null"}]},
            [[1, 2], [1, 3], "ab", None],
        ),
    ],
)
@pytest.mark.parametrize("depth", [0, 1, 2])
def test_a_union_round_trips(annotation, written, values, depth):
    for _ in range(depth):
        annotation = List[annotation]
        written = {"type": "array", "items": written}
        values = [[value] for value in values]
    exported, unmapped = _export(annotation)
    assert (_arms_sorted(exported), unmapped) == (_arms_sorted(written), [])

    original = _holder(annotation)
    rebuilt = StructuredModel.from_json_schema(original.to_json_schema())
    for gt in values:
        for pred in values:
            assert (
                rebuilt(value=gt).compare_with(rebuilt(value=pred))["overall_score"]
                == original(value=gt).compare_with(original(value=pred))[
                    "overall_score"
                ]
            )


@pytest.mark.parametrize(
    "annotation",
    [
        Union[Tuple[int, int], int],
        Union[Decimal, int],
        Union[List[Card], str],
        Union[List[Plain], str],
        Union[int, Any],
    ],
)
def test_a_union_with_an_arm_that_does_not_round_trip_is_a_string(annotation):
    exported, unmapped = _export(annotation)
    assert exported == STRING
    assert len(unmapped) == 1


@pytest.mark.parametrize(
    "leaf", [Decimal, Tuple[int, ...], Union[Tuple[int, int], int]]
)
def test_an_unmapped_leaf_of_a_nested_list_warns(leaf):
    exported, unmapped = _export(List[List[leaf]])
    assert exported == {"type": "array", "items": {"type": "array", "items": STRING}}
    assert len(unmapped) == 1
    assert f"field 'Holder.value' has no export type for {leaf!r}" in unmapped[0]


def test_a_union_of_string_types_is_a_plain_string():
    assert _export(Union[str, Literal["a"]]) == (STRING, [])
    assert _export(List[List[Optional[Union[str, Literal["a"]]]]]) == (
        {
            "type": "array",
            "items": {"type": "array", "items": {"type": ["string", "null"]}},
        },
        [],
    )


def test_an_aliased_union_re_imports():
    original = _holder(Union[Dict[str, str], str], alias="theValue")
    schema = original.to_json_schema()
    assert schema["properties"]["value"]["alias"] == "theValue"
    rebuilt = StructuredModel.from_json_schema(schema)
    assert rebuilt(value={"k": "a"}).value == {"k": "a"}
