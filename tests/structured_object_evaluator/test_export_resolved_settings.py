"""Both exports write the comparison settings the engine scores a field with.

The settings stored on a field are not always those: a bare annotation stores
none, and a field whose type resolved after its class was defined stores the
ones chosen before the type was known. Each test exports, re-imports, and
compares the rebuilt field with the original.
"""

import json
from typing import Any, Dict, List, Optional

import pytest
from pydantic import BaseModel, Field

from stickler import ComparableField, StructuredModel


class Leaf(StructuredModel):
    code: str
    name: str


class Plain(BaseModel):
    a: str


class Bare(StructuredModel):
    """No ``ComparableField`` anywhere, so nothing is stored to export."""

    match_threshold = 0.6

    text: str
    maybe: Optional[str]
    number: float
    tags: List[str]
    meta: Dict[str, Any]
    plain: Plain
    plains: List[Plain]
    leaf: Leaf
    leaves: List[Leaf]


class Deferred(StructuredModel):
    """The types resolve after the class is defined."""

    one: "Later" = ComparableField(threshold=0.9)
    many: "List[Later]" = ComparableField(threshold=0.9)


class Later(BaseModel):
    a: str
    b: str


Deferred.model_rebuild()

ROUND_TRIPS = {
    "json_schema": lambda model: StructuredModel.from_json_schema(
        json.loads(json.dumps(model.to_json_schema()))
    ),
    "config": lambda model: StructuredModel.model_from_json(
        json.loads(json.dumps(model.to_stickler_config()))
    ),
}


def _settings(model, name):
    """What the engine reads. A nested model is scored field by field, so its
    comparator is not read, and a list of models pairs at the element class's
    ``match_threshold``, so neither is its threshold."""
    info = model._get_comparison_info(name)
    settings = (info.weight, info.clip_under_threshold)
    if name == "leaves":
        return settings
    if name == "leaf":
        return (info.threshold, *settings)
    return (type(info.comparator).__name__, info.threshold, *settings)


def _fields(model):
    return [name for name in model.model_fields if name != "extra_fields"]


@pytest.mark.parametrize("path", ROUND_TRIPS)
@pytest.mark.parametrize(
    "model, name",
    [(model, name) for model in (Bare, Deferred) for name in _fields(model)],
    ids=lambda value: getattr(value, "__name__", value),
)
def test_a_rebuilt_field_has_the_settings_of_the_original(path, model, name):
    rebuilt = ROUND_TRIPS[path](model)
    assert _settings(rebuilt, name) == _settings(model, name)


@pytest.mark.parametrize("path", ROUND_TRIPS)
def test_a_bare_model_scores_the_same_after_a_round_trip(path):
    gt = {
        "text": "abcdefghij",
        "maybe": "abcdefghij",
        "number": 1000.0,
        "tags": ["abcdefghij"],
        "meta": {"k": "abcdefghij", "j": "x"},
        "plain": {"a": "abcdefghij"},
        "plains": [{"a": "abcdefghij"}],
        "leaf": {"code": "abcdefghij", "name": "same"},
        "leaves": [{"code": "abcdefghij", "name": "same"}],
    }
    # `text` scores 0.6 and `tags` 0.4: either side of the class threshold, and
    # on the other side of the importers' own defaults.
    pred = {
        **gt,
        "text": "abcdefXXXX",
        "tags": ["abcdXXXXXX"],
        "meta": {"k": "abcdefghij", "j": "y"},
        "leaf": {"code": "abcdefghXX", "name": "same"},
        "leaves": [{"code": "abcdefghXX", "name": "same"}],
    }

    def result(model):
        scored = model(**gt).compare_with(model(**pred), include_confusion_matrix=True)
        overall = scored["confusion_matrix"]["overall"]
        return scored["field_scores"], {k: overall[k] for k in ("tp", "fd", "fp")}

    assert result(ROUND_TRIPS[path](Bare)) == result(Bare)


def test_a_plain_default_factory_field_exports_json_and_reloads():
    class Holder(StructuredModel):
        tags: List[str] = Field(default_factory=list)
        built: List[str] = Field(default_factory=lambda: ["a"])

    fields = json.loads(json.dumps(Holder.to_stickler_config()))["fields"]
    assert fields["tags"]["default"] == []
    assert "default" not in fields["built"]
    assert ROUND_TRIPS["config"](Holder)().tags == []
