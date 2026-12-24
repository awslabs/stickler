"""Variable-length, listed and nested tuples keep their names in a config.

`to_stickler_config()` writes `Tuple[float, ...]`, `List[Tuple[...]]` and
nested tuples by name, so the model `model_from_json()` rebuilds keeps their
length and element checks. A tuple with an element that has no config name
is still written as `tuple`. Every score-parity test declares its comparator:
an undeclared tuple field hits #391.
"""

import json
import warnings
from typing import Any, List, Optional, Tuple

import pytest
from pydantic import ValidationError

from stickler import BBoxIoUComparator, ComparableField, StructuredModel
from stickler.comparators import ExactComparator
from stickler.structured_object_evaluator.models.type_resolver import (
    resolve_type_string,
)

Box = Tuple[float, float, float, float]
GT_BOX = (0.0, 0.0, 10.0, 10.0)
# IoU 0.5 against GT_BOX.
PRED_BOX = (0.0, 0.0, 10.0, 5.0)


def _export_and_rebuild(model):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config = model.to_stickler_config()
    return config, StructuredModel.model_from_json(json.loads(json.dumps(config)))


def _scores(model, gt, pred):
    result = model(**gt).compare_with(model(**pred))
    return result["field_scores"], result["overall_score"]


@pytest.mark.parametrize("annotation", [Tuple[float, ...], Optional[Tuple[float, ...]]])
def test_a_variable_length_tuple_keeps_its_element_type(annotation):
    class Holder(StructuredModel):
        box: annotation = ComparableField(comparator=BBoxIoUComparator(), threshold=0.5)

    config, Rebuilt = _export_and_rebuild(Holder)
    assert config["fields"]["box"]["type"] == "Tuple[float, ...]"
    with pytest.raises(ValidationError):
        Rebuilt(box=("a", "b"))
    gt, pred = {"box": GT_BOX}, {"box": PRED_BOX}
    assert _scores(Rebuilt, gt, pred) == _scores(Holder, gt, pred)


@pytest.mark.parametrize("annotation", [List[Box], Optional[List[Box]]])
def test_a_list_of_boxes_keeps_the_box_type(annotation):
    class Holder(StructuredModel):
        boxes: annotation = ComparableField(
            comparator=BBoxIoUComparator(), threshold=0.5
        )

    config, Rebuilt = _export_and_rebuild(Holder)
    assert (
        config["fields"]["boxes"]["type"] == "List[Tuple[float, float, float, float]]"
    )
    with pytest.raises(ValidationError):
        Rebuilt(boxes=[(0.0, 0.0, 1.0)])
    gt = {"boxes": [GT_BOX, (20.0, 20.0, 30.0, 30.0)]}
    pred = {"boxes": [(20.0, 20.0, 30.0, 30.0), PRED_BOX]}
    assert _scores(Rebuilt, gt, pred) == _scores(Holder, gt, pred)


def test_a_list_of_optional_boxes_keeps_none_elements():
    class Holder(StructuredModel):
        boxes: List[Optional[Box]] = ComparableField(
            comparator=BBoxIoUComparator(), threshold=0.5
        )

    config, Rebuilt = _export_and_rebuild(Holder)
    assert (
        config["fields"]["boxes"]["type"]
        == "List[Optional[Tuple[float, float, float, float]]]"
    )
    assert Rebuilt(boxes=[GT_BOX, None]).boxes == [GT_BOX, None]


def test_corner_pairs_export_by_nested_name():
    Corners = Tuple[Tuple[float, float], Tuple[float, float]]

    class Holder(StructuredModel):
        corners: Corners = ComparableField(comparator=ExactComparator())

    config, Rebuilt = _export_and_rebuild(Holder)
    assert (
        config["fields"]["corners"]["type"]
        == "Tuple[Tuple[float, float], Tuple[float, float]]"
    )
    value = ((0.0, 0.0), (10.0, 10.0))
    assert Rebuilt(corners=value).corners == value
    with pytest.raises(ValidationError):
        Rebuilt(corners=((0.0, 0.0), (10.0,)))
    for pred in (value, ((0.0, 0.0), (10.0, 5.0))):
        gt, pred = {"corners": value}, {"corners": pred}
        assert _scores(Rebuilt, gt, pred) == _scores(Holder, gt, pred)


@pytest.mark.parametrize(
    "annotation",
    [
        Tuple[Optional[float], float],
        tuple,
        # One unnamed leaf keeps the whole tuple unnamed.
        Tuple[Tuple[Optional[float], float], float],
    ],
)
def test_a_tuple_with_an_unnamed_element_stays_tuple_without_a_warning(annotation):
    class Holder(StructuredModel):
        value: annotation = ComparableField(comparator=ExactComparator())

    config, _ = _export_and_rebuild(Holder)
    assert config["fields"]["value"]["type"] == "tuple"


@pytest.mark.parametrize(
    "type_string, expected",
    [
        ("Tuple[int, ...]", Tuple[int, ...]),
        ("Optional[Tuple[float, ...]]", Optional[Tuple[float, ...]]),
        ("List[Tuple[float, ...]]", List[Tuple[float, ...]]),
        ("Tuple[Any, ...]", Tuple[Any, ...]),
    ],
)
def test_an_ellipsis_is_read_as_a_variable_length_tuple(type_string, expected):
    assert resolve_type_string(type_string) == expected


@pytest.mark.parametrize(
    "type_string",
    [
        "Tuple[..., int]",
        "List[...]",
        "Tuple[int, ..., int]",
        "Tuple[...]",
        "Tuple[..., ...]",
        "Dict[str, ...]",
    ],
)
def test_an_ellipsis_anywhere_else_is_refused(type_string):
    with pytest.raises(ValueError) as excinfo:
        resolve_type_string(type_string)
    assert f"Invalid type '{type_string}'" in str(excinfo.value)
    assert "second of two Tuple arguments" in str(excinfo.value)


def test_a_variable_length_tuple_default_reimports_as_a_tuple():
    class Holder(StructuredModel):
        value: Tuple[float, ...] = ComparableField(
            comparator=ExactComparator(), default=(1.0, 2.0, 3.0)
        )

    config = json.loads(json.dumps(Holder.to_stickler_config()))
    assert config["fields"]["value"]["default"] == [1.0, 2.0, 3.0]
    assert StructuredModel.model_from_json(config)().value == (1.0, 2.0, 3.0)


@pytest.mark.parametrize(
    "annotation, default",
    [
        (Tuple[Tuple[float, float], Tuple[float, float]], ((0.0, 0.0), (1.0, 1.0))),
        (Tuple[Tuple[int, ...], ...], ((1, 2), (3,))),
        # No argument list to follow: only the outer level becomes a tuple.
        (tuple, (1, 2)),
    ],
)
def test_a_nested_tuple_default_reimports_as_tuples(annotation, default):
    class Holder(StructuredModel):
        value: annotation = ComparableField(
            comparator=ExactComparator(), default=default
        )

    config = json.loads(json.dumps(Holder.to_stickler_config()))
    Rebuilt = StructuredModel.model_from_json(config)
    assert Rebuilt().value == default
    assert all(
        isinstance(level, tuple)
        for level in (Rebuilt().value, *Rebuilt().value)
        if isinstance(level, (list, tuple))
    )
    score = Rebuilt().compare_with(Rebuilt(value=default))["overall_score"]
    assert score == 1.0


@pytest.mark.parametrize(
    "annotation, default",
    [
        (List[Tuple[int, int]], [(1, 2), (3, 4)]),
        (List[Tuple[int, ...]], [(1, 2, 3)]),
        (List[Optional[Tuple[int, int]]], [(1, 2), None]),
        (Optional[List[Tuple[int, int]]], [(1, 2), (3, 4)]),
    ],
)
def test_a_list_of_tuples_default_reimports_as_tuples(annotation, default):
    # The list field infers ExactComparator, so inner lists scored 0.0 (#695).
    class Holder(StructuredModel):
        value: annotation = ComparableField(default=default)

    _, Rebuilt = _export_and_rebuild(Holder)
    assert Rebuilt().value == default
    assert all(isinstance(item, tuple) for item in Rebuilt().value if item)
    original = Holder().compare_with(Holder(value=default))["overall_score"]
    rebuilt = Rebuilt().compare_with(Rebuilt(value=default))["overall_score"]
    assert rebuilt == original == 1.0


@pytest.mark.parametrize(
    "type_string",
    ["Union[List[int], Tuple[int, int]]", "List[Union[List[int], Tuple[int, int]]]"],
)
def test_a_list_default_under_a_multi_arm_union_stays_a_list(type_string):
    # Picking the first arm that converts turned a List[int] default into a tuple.
    default = [1, 2] if type_string.startswith("Union") else [[1, 2]]
    Rebuilt = StructuredModel.model_from_json(
        {
            "model_name": "Holder",
            "fields": {
                "value": {
                    "type": type_string,
                    "default": default,
                    "comparator": "ExactComparator",
                }
            },
        }
    )
    assert Rebuilt().value == default
    score = Rebuilt().compare_with(Rebuilt(value=default))["overall_score"]
    assert score == 1.0


def test_an_optional_tuple_default_in_a_hand_written_config_reimports_as_a_tuple():
    # Export drops the Optional, so only a hand-written config reaches this path.
    Rebuilt = StructuredModel.model_from_json(
        {
            "model_name": "Holder",
            "fields": {
                "value": {
                    "type": "Optional[Tuple[int, int]]",
                    "default": [1, 2],
                    "comparator": "ExactComparator",
                }
            },
        }
    )
    assert Rebuilt().value == (1, 2)
    assert isinstance(Rebuilt().value, tuple)
    score = Rebuilt().compare_with(Rebuilt(value=(1, 2)))["overall_score"]
    assert score == 1.0


@pytest.mark.parametrize(
    "type_string, raw_default, expected",
    [
        ("Set[Tuple[int, int]]", [[1, 2]], {(1, 2)}),
        ("Dict[str, Tuple[int, int]]", {"a": [1, 2]}, {"a": (1, 2)}),
        ("Union[List[str], List[Tuple[int, int]]]", [[1, 2]], [(1, 2)]),
        ("Union[List[int], Tuple[int, int]]", [1, 2], [1, 2]),
    ],
    ids=[
        "set-of-tuples",
        "dict-of-tuples",
        "union-list-of-tuples",
        "union-preserves-list-arm",
    ],
)
def test_container_and_union_defaults_rebuild_and_score_one(
    type_string, raw_default, expected
):
    Rebuilt = StructuredModel.model_from_json(
        {
            "model_name": "R",
            "fields": {
                "value": {
                    "type": type_string,
                    "default": raw_default,
                    "comparator": "auto",
                }
            },
        }
    )
    default_val = Rebuilt().value
    assert default_val == expected
    assert type(default_val) is type(expected)
    assert Rebuilt().compare_with(Rebuilt(value=default_val))["overall_score"] == 1.0


def test_invalid_default_is_kept_raw_on_validation_error():
    Rebuilt = StructuredModel.model_from_json(
        {
            "model_name": "RawFallback",
            "fields": {
                "count": {
                    "type": "int",
                    "default": "not-an-int",
                    "comparator": "ExactComparator",
                }
            },
        }
    )
    assert Rebuilt().count == "not-an-int"


def test_invalid_tuple_default_falls_back_to_tuple_walker():
    Rebuilt = StructuredModel.model_from_json(
        {
            "model_name": "TupleFallback",
            "fields": {
                "pairs": {
                    "type": "List[Tuple[int, int]]",
                    "default": [[1, 2], [3, "x"]],
                    "comparator": "ExactComparator",
                }
            },
        }
    )
    assert Rebuilt().pairs == [(1, 2), (3, "x")]
    assert Rebuilt().compare_with(Rebuilt(pairs=[(1, 2), (3, 4)]))["overall_score"] == 0.5


@pytest.mark.parametrize(
    "type_string, raw_default",
    [
        ("int", "5"),
        ("bool", "false"),
        ("List[int]", ["1", "2"]),
        ("Dict[str, int]", {"a": "1"}),
        ("bytes", "abc"),
    ],
    ids=["int-str", "bool-str", "list-int-str", "dict-int-str", "bytes-str"],
)
def test_non_tuple_or_set_defaults_are_left_uncoerced(type_string, raw_default):
    Rebuilt = StructuredModel.model_from_json(
        {
            "model_name": "RawDefaults",
            "fields": {
                "value": {
                    "type": type_string,
                    "default": raw_default,
                    "comparator": "ExactComparator",
                }
            },
        }
    )
    assert Rebuilt().value == raw_default
    assert type(Rebuilt().value) is type(raw_default)


@pytest.mark.parametrize(
    "type_string, raw_default, expected_default",
    [
        ("Dict[str, Set[int]]", {"a": [1]}, {"a": {1}}),
        ("List[Set[int]]", [[1]], [{1}]),
    ],
    ids=["dict-of-set", "list-of-set"],
)
def test_nested_set_defaults_rebuild_and_serialize_to_json(
    type_string, raw_default, expected_default
):
    import json

    Rebuilt = StructuredModel.model_from_json(
        {
            "model_name": "NestedSetDefaults",
            "fields": {
                "value": {
                    "type": type_string,
                    "default": raw_default,
                    "comparator": "auto",
                }
            },
        }
    )
    assert Rebuilt().value == expected_default
    dumped = json.dumps(Rebuilt.to_stickler_config())
    assert json.loads(dumped)["fields"]["value"]["default"] == raw_default


def test_coerce_default_falls_back_when_mapping_keys_collapse():
    Rebuilt = StructuredModel.model_from_json(
        {
            "model_name": "CollapsedKeys",
            "fields": {
                "value": {
                    "type": "Dict[int, Tuple[int, int]]",
                    "default": {"1": [1, 2], "01": [3, 4]},
                    "comparator": "auto",
                }
            },
        }
    )
    assert Rebuilt().value == {"1": [1, 2], "01": [3, 4]}


def test_coerce_default_falls_back_when_coercion_introduces_bytes():
    import json

    Rebuilt = StructuredModel.model_from_json(
        {
            "model_name": "TupleBytes",
            "fields": {
                "value": {
                    "type": "Tuple[bytes, int]",
                    "default": ["hello", 1],
                    "comparator": "auto",
                }
            },
        }
    )
    assert Rebuilt().value == ("hello", 1)
    dumped = json.dumps(Rebuilt.to_stickler_config())
    assert json.loads(dumped)["fields"]["value"]["default"] == ["hello", 1]
