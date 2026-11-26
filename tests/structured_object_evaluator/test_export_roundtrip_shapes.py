"""Plain models, lists of lists and model unions are not exported as scalars (#349).

`to_json_schema()` and `to_stickler_config()` fell back to `"string"` / `"str"`
for any annotation missing from their type tables. A plain `BaseModel`, a list
of them, a list of lists and a union of models all took that fallback, so the
re-imported model could not load the data the original model accepted.

A plain model is scored as one object, as a mapping is, so it now exports as a
free-form object and comes back as `dict`, and a list of lists exports as nested
arrays. The exporters have no type for a union with a model arm or for a
StructuredModel inside a nested list. 1.0.x wrote those as a string, and 1.0.1
and 1.0.2 also warned; from 1.1.0 both exporters raise `ValueError` naming the
field. `Optional` and `Annotated` are stripped first, so a nested model under
`Field(...)` on an optional field exports as the model.

The check reads the field, its list levels and the arms of a union, not other
containers, so `Union[List[Card], str]` is not refused: it takes the
unmapped-type warning instead and still exports as `"string"`.

A tuple exports to a Stickler config as `Tuple[...]` when every element, nested
tuples and `...` included, has a config name, and as `tuple` otherwise, which
`model_from_json()` reads back. Any other field type
with no export mapping is still written as a string, with a warning naming the
model, field and type when the re-imported string field rejects some of its
values (#636).

Those, and the other shapes model-export.md names as not round-tripping, are
pinned here, so a test fails when one starts working and the page needs
updating.
"""

import enum
import json
import warnings
from decimal import Decimal
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Literal,
    NewType,
    Optional,
    Tuple,
    Union,
)

import pytest
from pydantic import BaseModel, Field, ValidationError
from typing_extensions import TypeAliasType

from stickler.comparators import BBoxIoUComparator, ExactComparator
from stickler.structured_object_evaluator.models.comparable_field import ComparableField
from stickler.structured_object_evaluator.models.configuration_helper import (
    ConfigurationHelper,
)
from stickler.structured_object_evaluator.models.json_schema_field_converter import (
    JsonSchemaFieldConverter,
)
from stickler.structured_object_evaluator.models.structured_model import StructuredModel


class Level(enum.IntEnum):
    """A string field rejects the raw ``1`` this enum accepts."""

    LOW = 1


NumericId = NewType("NumericId", int)


class Plain(BaseModel):
    a: str
    b: str


class Counted(BaseModel):
    n: int


class Card(StructuredModel):
    pan: str = ComparableField(threshold=0.9)


class Bank(StructuredModel):
    iban: str = ComparableField(threshold=0.9)


class Shapes(StructuredModel):
    child: Plain = ComparableField(threshold=0.9)
    maybe_child: Optional[Plain] = ComparableField(threshold=0.9)
    children: List[Plain] = ComparableField(threshold=0.9)
    nested: List[List[float]] = ComparableField(threshold=0.9)
    nested_maps: List[List[Dict[str, str]]] = ComparableField(threshold=0.9)


FIELDS = [name for name in Shapes.model_fields if name != "extra_fields"]

# One value wrong per field, so every field scores between 0 and 1.
GT = {
    "child": {"a": "x", "b": "y"},
    "maybe_child": {"a": "x", "b": "y"},
    "children": [{"a": "x", "b": "y"}],
    "nested": [[1.0, 2.0], [3.0]],
    "nested_maps": [[{"a": "x", "b": "y"}], [{"c": "d"}]],
}
PRED = {
    "child": {"a": "x", "b": "z"},
    "maybe_child": {"a": "x", "b": "z"},
    "children": [{"a": "x", "b": "z"}],
    "nested": [[1.0, 2.0], [4.0]],
    "nested_maps": [[{"a": "x", "b": "y"}], [{"c": "e"}]],
}

REIMPORT = {
    "json_schema": lambda model: StructuredModel.from_json_schema(
        model.to_json_schema()
    ),
    "stickler_config": lambda model: StructuredModel.model_from_json(
        model.to_stickler_config()
    ),
}


@pytest.mark.parametrize("path", REIMPORT)
def test_reimported_model_loads_the_original_data_and_scores_the_same(path):
    Reimported = REIMPORT[path](Shapes)
    original = Shapes(**GT).compare_with(Shapes(**PRED), include_confusion_matrix=True)
    rebuilt = Reimported(**GT).compare_with(
        Reimported(**PRED), include_confusion_matrix=True
    )
    assert rebuilt["field_scores"] == pytest.approx(original["field_scores"])
    assert rebuilt["overall_score"] == pytest.approx(original["overall_score"])
    assert (
        rebuilt["confusion_matrix"]["overall"]
        == original["confusion_matrix"]["overall"]
    )


@pytest.mark.parametrize("path", REIMPORT)
@pytest.mark.parametrize("name", FIELDS)
def test_reimported_field_resolves_like_the_original(path, name):
    Reimported = REIMPORT[path](Shapes)
    original = ConfigurationHelper.get_comparison_info(Shapes, name)
    rebuilt = ConfigurationHelper.get_comparison_info(Reimported, name)
    assert type(rebuilt.comparator) is type(original.comparator)
    assert rebuilt.threshold == original.threshold
    assert rebuilt.weight == original.weight
    assert rebuilt.clip_under_threshold is original.clip_under_threshold


@pytest.mark.parametrize(
    "name, expected",
    [
        ("child", {"type": "object"}),
        ("maybe_child", {"type": ["object", "null"]}),
        ("children", {"type": "array", "items": {"type": "object"}}),
        (
            "nested",
            {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
        ),
        (
            "nested_maps",
            {"type": "array", "items": {"type": "array", "items": {"type": "object"}}},
        ),
    ],
)
def test_json_schema_writes_the_structure(name, expected):
    prop = Shapes.to_json_schema()["properties"][name]
    assert {key: prop[key] for key in expected} == expected


@pytest.mark.parametrize(
    "name, expected",
    [
        ("child", "dict"),
        ("children", "List[dict]"),
        # Pins the documented limit: the inner element type is not written.
        ("nested", "List[List]"),
    ],
)
def test_stickler_config_writes_the_type(name, expected):
    assert Shapes.to_stickler_config()["fields"][name]["type"] == expected


def test_value_types_are_not_exported():
    """Pins the documented limit: the re-imported field is a `dict`."""

    class Typed(StructuredModel):
        counted: Counted = ComparableField()

    for Reimported in (REIMPORT[path](Typed) for path in REIMPORT):
        assert Typed(counted={"n": "5"}).counted == Counted(n=5)
        assert Reimported(counted={"n": "5"}).counted == {"n": "5"}


def test_an_annotated_scalar_exports_as_its_own_type():
    class Holder(StructuredModel):
        count: Optional[Annotated[int, Field(description="d")]] = ComparableField()

    assert Holder.to_json_schema()["properties"]["count"]["type"] == ["integer", "null"]
    assert Holder.to_stickler_config()["fields"]["count"]["type"] == "int"


# Pydantic keeps `Annotated` inside `Optional`, so `Annotated[Card, Field(...)] | None`
# wraps the type the exporters dispatch on. Card's threshold is 0.9, so 0.9375 on
# the first pan is a partial match.
ANNOTATED_MODELS = {
    "Optional[Annotated[Card, Field]]": (
        Optional[Annotated[Card, Field(description="d")]],
        {"pan": "pan-000000000001"},
        {"pan": "pan-000000000002"},
    ),
    "List[Annotated[Card]]": (
        List[Annotated[Card, "m"]],
        [{"pan": "pan-000000000001"}, {"pan": "pan-000000000099"}],
        [{"pan": "pan-000000000002"}, {"pan": "pan-000000000099"}],
    ),
    "Optional[Annotated[List[Card], Field]]": (
        Optional[Annotated[List[Card], Field(description="d")]],
        [{"pan": "pan-000000000001"}, {"pan": "pan-000000000099"}],
        [{"pan": "pan-000000000002"}, {"pan": "pan-000000000099"}],
    ),
}


@pytest.mark.parametrize("path", REIMPORT)
@pytest.mark.parametrize("spelling", ANNOTATED_MODELS)
def test_an_annotated_nested_model_round_trips(path, spelling):
    annotation, gt, pred = ANNOTATED_MODELS[spelling]

    class Holder(StructuredModel):
        held: annotation = ComparableField()

    Reimported = REIMPORT[path](Holder)
    original = Holder(held=gt).compare_with(
        Holder(held=pred), include_confusion_matrix=True
    )
    rebuilt = Reimported(held=gt).compare_with(
        Reimported(held=pred), include_confusion_matrix=True
    )
    assert rebuilt["field_scores"] == pytest.approx(original["field_scores"])
    assert rebuilt["overall_score"] == pytest.approx(original["overall_score"])
    assert (
        rebuilt["confusion_matrix"]["overall"]
        == original["confusion_matrix"]["overall"]
    )


UNION_ANNOTATIONS = {
    "Union[Card, Bank]": Union[Card, Bank],
    "Optional[Union[Card, Bank]]": Optional[Union[Card, Bank]],
    "Card | Bank": Card | Bank,
    "Union[Plain, str]": Union[Plain, str],
    "List[Union[Card, Bank]]": List[Union[Card, Bank]],
    "List[List[Union[Card, Bank]]]": List[List[Union[Card, Bank]]],
    "Optional[Annotated[Union[Card, Bank]]]": Optional[
        Annotated[Union[Card, Bank], "m"]
    ],
    "Union[Annotated[Card], Bank]": Union[Annotated[Card, "m"], Bank],
    "Union[Annotated[Card], str]": Union[Annotated[Card, "m"], str],
    "List[Annotated[Union[Card, Bank]]]": List[Annotated[Union[Card, Bank], "m"]],
}


def _export(model, path):
    if path == "json_schema":
        return model.to_json_schema()
    return model.to_stickler_config()


@pytest.mark.parametrize("path", REIMPORT)
@pytest.mark.parametrize("spelling", UNION_ANNOTATIONS)
def test_a_union_with_a_model_arm_is_refused(path, spelling):
    annotation = UNION_ANNOTATIONS[spelling]

    class Holder(StructuredModel):
        either: annotation = ComparableField(threshold=0.9)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError) as raised:
            _export(Holder, path)
    message = str(raised.value)
    method = "to_json_schema()" if path == "json_schema" else "to_stickler_config()"
    assert message.startswith(
        f"{method} field 'Holder.either' cannot export {annotation!r}"
    )
    assert "no type for a union with a model arm" in message
    assert "Declare the field (or its list element) as a single model type" in message


NESTED_MODEL_LISTS = {
    "List[List[Card]]": List[List[Card]],
    "Optional[List[List[Card]]]": Optional[List[List[Card]]],
    "List[List[Optional[Card]]]": List[List[Optional[Card]]],
    "List[List[List[Card]]]": List[List[List[Card]]],
    "List[List[Annotated[Card]]]": List[List[Annotated[Card, "m"]]],
}


@pytest.mark.parametrize("path", REIMPORT)
@pytest.mark.parametrize("spelling", NESTED_MODEL_LISTS)
def test_a_structured_model_in_a_nested_list_is_refused(path, spelling):
    annotation = NESTED_MODEL_LISTS[spelling]

    class Holder(StructuredModel):
        grid: annotation = ComparableField()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError) as raised:
            _export(Holder, path)
    message = str(raised.value)
    method = "to_json_schema()" if path == "json_schema" else "to_stickler_config()"
    assert message.startswith(
        f"{method} field 'Holder.grid' cannot export {annotation!r}"
    )
    assert "no type for a StructuredModel inside a nested list" in message
    assert (
        "Wrap each inner list in its own StructuredModel, so that no list "
        "directly holds a list of models" in message
    )


NESTED_MODEL_UNIONS = {
    "List[List[Union[Card, Bank]]]": List[List[Union[Card, Bank]]],
    "Optional[List[List[Union[Card, Bank]]]]": Optional[List[List[Union[Card, Bank]]]],
    "list[list[Card | Bank]] | None": list[list[Card | Bank]] | None,
    "List[Annotated[List[Union[Annotated[Card], Bank]]]]": List[
        Annotated[List[Union[Annotated[Card, "m"], Bank]], "m"]
    ],
    "List[List[Union[Annotated[Card], str]]]": List[
        List[Union[Annotated[Card, "m"], str]]
    ],
}


@pytest.mark.parametrize("path", REIMPORT)
@pytest.mark.parametrize("spelling", NESTED_MODEL_UNIONS)
def test_a_model_union_in_a_nested_list_gets_both_hints(path, spelling):
    """A single StructuredModel there would still be a model in a nested list."""
    annotation = NESTED_MODEL_UNIONS[spelling]

    class Holder(StructuredModel):
        grid: annotation = ComparableField()

    with pytest.raises(ValueError) as raised:
        _export(Holder, path)
    message = str(raised.value)
    assert "no type for a union with a model arm" in message
    assert (
        "Declare the field (or its list element) as a single model type, and if "
        "you choose a StructuredModel, wrap each inner list in its own "
        "StructuredModel" in message
    )


@pytest.mark.parametrize("path", REIMPORT)
def test_a_plain_model_union_in_a_nested_list_gets_only_the_union_hint(path):
    """`List[List[Plain]]` exports, so a single plain model is enough there."""

    class Holder(StructuredModel):
        grid: List[List[Union[Plain, str]]] = ComparableField()

    with pytest.raises(ValueError) as raised:
        _export(Holder, path)
    message = str(raised.value)
    assert "no type for a union with a model arm" in message
    assert "Declare the field (or its list element) as a single model type" in message
    assert "wrap each inner list" not in message


@pytest.mark.parametrize("path", REIMPORT)
@pytest.mark.parametrize("spelling", ["Union[Card, Bank]", "List[Union[Card, Bank]]"])
def test_a_union_under_one_list_level_gets_only_the_union_hint(path, spelling):
    annotation = UNION_ANNOTATIONS[spelling]

    class Holder(StructuredModel):
        either: annotation = ComparableField()

    with pytest.raises(ValueError) as raised:
        _export(Holder, path)
    assert "wrap each inner list" not in str(raised.value)


class _Row(StructuredModel):
    cards: List[Card] = ComparableField()


class _Plane(StructuredModel):
    rows: List[_Row] = ComparableField()


@pytest.mark.parametrize("path", REIMPORT)
def test_following_the_nested_list_hint_exports_at_any_depth(path):
    """Wrapping one level of `List[List[List[Card]]]` is still refused;
    wrapping each inner list, as the message says, exports and reloads."""

    class OneWrap(StructuredModel):
        grid: List[List[_Row]] = ComparableField()

    with pytest.raises(ValueError, match="inside a nested list"):
        _export(OneWrap, path)

    class Grid(StructuredModel):
        planes: List[_Plane] = ComparableField()

    data = {"planes": [{"rows": [{"cards": [{"pan": "1"}]}]}]}
    rebuilt = REIMPORT[path](Grid)
    assert rebuilt(**data).compare_with(rebuilt(**data))["overall_score"] == 1.0


@pytest.mark.parametrize("path", REIMPORT)
def test_only_the_export_is_refused(path):
    """The model still builds and scores; only writing it out raises."""

    class Holder(StructuredModel):
        either: Union[Card, Bank] = ComparableField()
        grid: List[List[Card]] = ComparableField()

    gt = Holder(either={"pan": "1"}, grid=[[{"pan": "1"}]])
    pred = Holder(either={"pan": "1"}, grid=[[{"pan": "1"}]])
    assert gt.compare_with(pred)["overall_score"] == 1.0
    with pytest.raises(ValueError, match="'Holder.either'"):
        _export(Holder, path)


# Shapes model-export.md names as still not round-tripping. Each test below asserts
# the stated limitation, so it fails (and the page needs updating) once a shape works.
OTHER_CONTAINERS = {
    "Union[List[Card], str]": (Union[List[Card], str], [{"pan": "4111"}]),
    "Union[Dict[str, Card], str]": (
        Union[Dict[str, Card], str],
        {"main": {"pan": "4111"}},
    ),
}


def _holder(annotation):
    class Holder(StructuredModel):
        other: annotation = ComparableField()

    return Holder


@pytest.mark.parametrize("path", REIMPORT)
@pytest.mark.parametrize("spelling", OTHER_CONTAINERS)
def test_other_containers_are_not_refused(path, spelling):
    """The check reads only the field, its list levels and a union's arms.

    Such a field takes the unmapped-type warning (#636) instead of the refusal.
    """
    annotation, data = OTHER_CONTAINERS[spelling]
    Holder = _holder(annotation)
    Holder(other=data)

    with pytest.warns(UserWarning, match=r"field 'Holder\.other' has no export type"):
        exported = _export(Holder, path)
    fields = exported["properties"] if path == "json_schema" else exported["fields"]
    assert fields["other"]["type"] == ("string" if path == "json_schema" else "str")
    with pytest.warns(UserWarning), pytest.raises(ValidationError):
        REIMPORT[path](Holder)(other=data)


@pytest.mark.parametrize("path", REIMPORT)
def test_a_tuple_of_models_is_not_refused_and_loses_its_schema(path):
    """Named in model-export.md: a string in JSON Schema, `tuple` in a config."""
    Holder = _holder(Tuple[Card, ...])
    data = ({"pan": "4111"},)
    Holder(other=data)

    if path == "json_schema":
        with pytest.warns(
            UserWarning, match=r"field 'Holder\.other' has no export type"
        ):
            exported = Holder.to_json_schema()
        assert exported["properties"]["other"]["type"] == "string"
        with pytest.warns(UserWarning), pytest.raises(ValidationError):
            REIMPORT[path](Holder)(other=data)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            exported = Holder.to_stickler_config()
        assert exported["fields"]["other"]["type"] == "tuple"
        reimported = REIMPORT[path](Holder)(other=data).other
        assert isinstance(reimported, tuple)
        assert type(reimported[0]) is dict


@pytest.mark.parametrize("path", REIMPORT)
def test_a_nested_list_of_scalar_unions_round_trips_only_through_the_config(path):
    Holder = _holder(List[List[Union[str, int]]])
    data = [["a", 1]]
    Holder(other=data)
    Reimported = REIMPORT[path](Holder)

    if path == "json_schema":
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            exported = Holder.to_json_schema()["properties"]["other"]
        assert exported["items"] == {"type": "array", "items": {"type": "string"}}
        with pytest.raises(ValidationError):
            Reimported(other=data)
    else:
        assert Holder.to_stickler_config()["fields"]["other"]["type"] == "List[List]"
        assert Reimported(other=data).other == data


@pytest.mark.parametrize("path", REIMPORT)
def test_a_model_in_a_mapping_in_a_nested_list_loses_its_schema(path):
    Holder = _holder(List[List[Dict[str, Card]]])
    gt = [[{"main": {"pan": "4111111"}}]]
    pred = [[{"main": {"pan": "4111112"}}]]
    Reimported = REIMPORT[path](Holder)

    if path == "json_schema":
        exported = Holder.to_json_schema()["properties"]["other"]
        assert exported["items"] == {"type": "array", "items": {"type": "object"}}
    assert isinstance(Holder(other=gt).other[0][0]["main"], Card)
    assert type(Reimported(other=gt).other[0][0]["main"]) is dict
    original = Holder(other=gt).compare_with(Holder(other=pred))["overall_score"]
    rebuilt = Reimported(other=gt).compare_with(Reimported(other=pred))["overall_score"]
    assert rebuilt != pytest.approx(original)


@pytest.mark.parametrize("path", REIMPORT)
def test_a_union_built_from_a_schema_is_refused_on_export(path):
    """The schema-only loop from #349 C: import builds the union, export refuses it."""
    schema = {
        "type": "object",
        "properties": {
            "payload": {
                "anyOf": [
                    {
                        "type": "object",
                        "x-aws-stickler-model-name": "Card",
                        "properties": {"pan": {"type": "string"}},
                        "required": ["pan"],
                    },
                    {
                        "type": "object",
                        "x-aws-stickler-model-name": "Bank",
                        "properties": {"iban": {"type": "string"}},
                        "required": ["iban"],
                    },
                ]
            }
        },
        "required": ["payload"],
    }
    Imported = StructuredModel.from_json_schema(schema)
    Imported(payload={"iban": "DE89"})
    with pytest.raises(ValueError, match="no type for a union with a model arm"):
        _export(Imported, path)


class TestFieldToProperty:
    """The converter itself, which the issue measured directly."""

    field_info = Shapes.model_fields["child"]

    def _convert(self, annotation):
        return JsonSchemaFieldConverter({}).field_to_property(
            annotation, self.field_info
        )

    def _to_config(self, annotation):
        return JsonSchemaFieldConverter({}).field_to_stickler_config(
            annotation, self.field_info
        )

    @pytest.mark.parametrize(
        ("method", "annotation", "what"),
        [
            ("field_to_property", Union[Card, Bank], "a union with a model arm"),
            ("field_to_stickler_config", Union[Card, Bank], "a union with a model arm"),
            (
                "field_to_property",
                List[List[Card]],
                "a StructuredModel inside a nested list",
            ),
            (
                "field_to_stickler_config",
                List[List[Card]],
                "a StructuredModel inside a nested list",
            ),
        ],
    )
    def test_the_converters_refuse_these_shapes_and_name_the_type(
        self, method, annotation, what
    ):
        convert = self._convert if method == "field_to_property" else self._to_config
        with pytest.raises(ValueError) as raised:
            convert(annotation)
        message = str(raised.value)
        assert message.startswith(f"{method}() cannot export {annotation!r}:")
        assert f"no type for {what}" in message
        assert message.endswith("or remove the field from the model you export.")

    @pytest.mark.parametrize(
        "method", ["field_to_property", "field_to_stickler_config"]
    )
    def test_both_converters_name_the_type_as_passed(self, method):
        """field_to_property() unwraps Optional, but names the type it was given."""
        convert = self._convert if method == "field_to_property" else self._to_config
        annotation = Optional[List[List[Card]]]
        with pytest.raises(ValueError) as raised:
            convert(annotation)
        assert str(raised.value).startswith(f"{method}() cannot export {annotation!r}:")

    def test_a_structured_model_is_still_refused(self):
        with pytest.raises(ValueError, match="StructuredModel"):
            self._convert(Card)

    def test_a_single_list_of_models_is_not_called_a_nested_list(self):
        with pytest.raises(ValueError, match="as a scalar"):
            self._convert(Optional[Annotated[List[Card], Field(description="d")]])

    @pytest.mark.parametrize(
        ("method", "written"),
        [("field_to_property", "string"), ("field_to_stickler_config", "str")],
    )
    def test_a_list_of_lists_is_written_as_a_string_by_the_converters(
        self, method, written
    ):
        """Named in model-export.md; to_json_schema() writes the same field correctly."""
        convert = self._convert if method == "field_to_property" else self._to_config
        with pytest.warns(UserWarning, match=rf"{method}\(\) has no export type"):
            assert convert(List[List[float]])["type"] == written
        assert Shapes.to_json_schema()["properties"]["nested"]["items"] == {
            "type": "array",
            "items": {"type": "number"},
        }

    def test_a_plain_model_is_written_as_an_object(self):
        assert self._convert(Plain)["type"] == "object"


class Boxed(StructuredModel):
    box: Tuple[float, float, float, float] = ComparableField(
        comparator=BBoxIoUComparator(), threshold=0.5
    )
    ids: Tuple[int, ...] = ComparableField(comparator=ExactComparator())


def test_a_tuple_round_trips_through_stickler_config():
    config = Boxed.to_stickler_config()
    assert config["fields"]["box"]["type"] == "Tuple[float, float, float, float]"
    assert config["fields"]["ids"]["type"] == "Tuple[int, ...]"
    Reimported = StructuredModel.model_from_json(config)
    gt = {"box": (0.0, 0.0, 10.0, 10.0), "ids": (1, 2)}
    pred = {"box": (0.0, 0.0, 10.0, 5.0), "ids": (1, 2)}
    original = Boxed(**gt).compare_with(Boxed(**pred))
    rebuilt = Reimported(**gt).compare_with(Reimported(**pred))
    assert original["field_scores"] == {"box": 0.5, "ids": 1.0}
    assert rebuilt["field_scores"] == original["field_scores"]
    assert rebuilt["overall_score"] == original["overall_score"]


def _unmapped_warnings(export):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exported = export()
    unmapped = [w for w in caught if "has no export type" in str(w.message)]
    # One warning, attributed to the caller's file rather than to stickler.
    assert [w.filename for w in unmapped] == [__file__]
    return exported, str(unmapped[0].message)


def test_json_schema_writes_a_tuple_as_a_string_and_warns():
    class Holder(StructuredModel):
        ids: Tuple[int, ...] = ComparableField(comparator=ExactComparator())

    exported, message = _unmapped_warnings(Holder.to_json_schema)
    assert exported["properties"]["ids"]["type"] == "string"
    assert (
        f"to_json_schema() field 'Holder.ids' has no export type for "
        f'{Tuple[int, ...]!r}. It is written as "string"' in message
    )


@pytest.mark.parametrize(
    "path, written_as", [("json_schema", "string"), ("stickler_config", "str")]
)
@pytest.mark.parametrize(
    "annotation",
    [
        Decimal,
        Any,
        Union[int, str],
        Level,
        Literal[Level.LOW],
        NumericId,
        # One arm a string field rejects makes the whole union warn.
        Union[str, Level],
        Union[str, Any],
        Optional[Union[str, Level]],
    ],
)
def test_an_unmapped_type_is_written_as_a_string_and_warns(
    path, written_as, annotation
):
    class Holder(StructuredModel):
        value: annotation = ComparableField(comparator=ExactComparator())

    if path == "json_schema":
        export = lambda: Holder.to_json_schema()["properties"]  # noqa: E731
    else:
        export = lambda: Holder.to_stickler_config()["fields"]  # noqa: E731
    exported, message = _unmapped_warnings(export)
    assert exported["value"]["type"] == written_as
    assert f"field 'Holder.value' has no export type for {annotation!r}" in message
    assert f'It is written as "{written_as}"' in message


@pytest.mark.parametrize(
    "annotation, json_schema, stickler_type",
    [
        (str, {"type": "string"}, "str"),
        (int, {"type": "integer"}, "int"),
        (float, {"type": "number"}, "float"),
        (bool, {"type": "boolean"}, "bool"),
        (Optional[int], {"type": ["integer", "null"]}, "int"),
        (
            Dict[str, int],
            {"type": "object", "additionalProperties": {"type": "integer"}},
            "Dict[str, int]",
        ),
        (Plain, {"type": "object"}, "dict"),
    ],
)
def test_a_mapped_type_exports_as_before_without_a_warning(
    annotation, json_schema, stickler_type
):
    class Holder(StructuredModel):
        value: annotation = None

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        prop = Holder.to_json_schema()["properties"]["value"]
        field = Holder.to_stickler_config()["fields"]["value"]
    # Serialized, so key order is pinned too.
    assert json.dumps(prop) == json.dumps(json_schema)
    assert json.dumps(field) == json.dumps(
        {"type": stickler_type, "required": False, "default": None}
    )


class Letter(str, enum.Enum):
    A = "a"


class Colour(enum.Enum):
    RED = "red"


@pytest.mark.parametrize(
    "annotation",
    [
        Literal["a", "b"],
        Letter,
        Colour,
        Literal[Colour.RED],
        NewType("UserId", str),
        TypeAliasType("Code", str),
        Union[Letter, Colour],
        Letter | Literal["b"],
        Union[Letter, NewType("UserId", str)],
        TypeAliasType("Codes", Union[Letter, Colour]),
        # A None arm is skipped, as Optional[Letter] is judged by Letter.
        Optional[Union[Letter, Colour]],
    ],
)
def test_a_type_a_string_field_holds_is_written_as_a_string_without_a_warning(
    annotation,
):
    class Holder(StructuredModel):
        value: annotation = ComparableField(comparator=ExactComparator())

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert Holder.to_json_schema()["properties"]["value"]["type"] == "string"
        assert Holder.to_stickler_config()["fields"]["value"]["type"] == "str"


@pytest.mark.parametrize(
    "annotation, json_schema_warns, stickler_config_warns",
    [
        # String items reject a Decimal; `List[Decimal]` is no config type.
        (List[Decimal], True, True),
        # String items reject a tuple; `List[Tuple]` holds one.
        (List[Tuple[int, int]], True, False),
        # String items hold "a"; `List[Literal]` is no config type.
        (List[Literal["a"]], False, True),
    ],
)
def test_a_list_element_warns_by_the_same_rule(
    annotation, json_schema_warns, stickler_config_warns
):
    class Holder(StructuredModel):
        items: annotation = ComparableField(comparator=ExactComparator())

    for export, warns in (
        (Holder.to_json_schema, json_schema_warns),
        (Holder.to_stickler_config, stickler_config_warns),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            export()
        messages = [str(w.message) for w in caught]
        unmapped = [m for m in messages if "has no export type" in m]
        assert len(unmapped) == int(warns)
        if warns:
            assert "field 'Holder.items'" in unmapped[0]


@pytest.mark.parametrize(
    "annotation, comparator, default",
    [
        (Tuple[int, int], ExactComparator(), (1, 2)),
        (Tuple[int, ...], ExactComparator(), (1, 2, 3)),
        (
            Tuple[float, float, float, float],
            BBoxIoUComparator(),
            (0.0, 0.0, 1.0, 1.0),
        ),
    ],
)
def test_a_tuple_default_round_trips_as_a_tuple(annotation, comparator, default):
    class Holder(StructuredModel):
        value: annotation = ComparableField(comparator=comparator, default=default)

    config = json.loads(json.dumps(Holder.to_stickler_config()))
    assert config["fields"]["value"]["default"] == list(default)
    Reimported = StructuredModel.model_from_json(config)
    assert Reimported().value == default
    original = Holder().compare_with(Holder(value=default))["overall_score"]
    rebuilt = Reimported().compare_with(Reimported(value=default))["overall_score"]
    assert rebuilt == original == 1.0


# Each raised, built a field that accepts any value unvalidated, or built one
# that rejects every value, depending on the Python version.
@pytest.mark.parametrize(
    "type_string",
    [
        "Union",
        "Optional",
        "List[Union]",
        "list[Union]",
        "list[Optional]",
        "Dict[str, Union]",
        "List[List[Union]]",
        "Tuple[Union, int]",
        "Tuple[Optional, int]",
    ],
)
def test_a_bare_union_or_optional_raises_value_error(type_string):
    config = {
        "model_name": "Holder",
        "fields": {"value": {"type": type_string, "comparator": "ExactComparator"}},
    }
    with pytest.raises(ValueError, match="give its arguments"):
        StructuredModel.model_from_json(config)
