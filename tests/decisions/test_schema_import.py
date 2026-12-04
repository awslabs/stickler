"""from_json_schema() on decision fields: a type that disagrees with the
decision kind is rejected, not dropped, and `required` imports as on any
field (#707)."""

from typing import List, Optional

import pytest

from stickler import StructuredModel
from stickler.decisions import Choice, Noul, Score
from stickler.decisions.primitives import decision_paths

QUESTIONS = {
    "choice": ({"type": "choice", "criteria": ["a", "b"]}, "string"),
    "score": ({"type": "score", "criteria": ["low", "high"]}, "integer"),
    "noul": ({"type": "noul"}, "boolean"),
}


def schema(question, prop_type, required=False):
    return {
        "type": "object",
        "required": ["q"] if required else [],
        "properties": {"q": {"type": prop_type, "x-aws-stickler-decision": question}},
    }


@pytest.mark.parametrize(
    "kind, wrong",
    [
        (kind, wrong)
        for kind, (_, json_type) in QUESTIONS.items()
        for wrong in ("string", "integer", "number", "boolean")
        if wrong != json_type
    ],
)
def test_type_of_another_kind_is_rejected(kind, wrong):
    question, json_type = QUESTIONS[kind]
    with pytest.raises(
        ValueError,
        match=f"Field 'q' is a {kind} decision field, so its type must import as '{json_type}'",
    ):
        StructuredModel.from_json_schema(schema(question, wrong))
    with pytest.raises(ValueError, match="so its type must import as"):
        StructuredModel.from_json_schema(schema(question, [wrong, "null"]))


@pytest.mark.parametrize("kind", QUESTIONS)
@pytest.mark.parametrize("nullable", [False, True])
def test_required_imports(kind, nullable):
    # ["<type>", "null"] plus required is "must be present, may be null",
    # which is what to_json_schema() writes for a required decision field.
    question, json_type = QUESTIONS[kind]
    model = StructuredModel.from_json_schema(
        schema(question, [json_type, "null"] if nullable else json_type, required=True)
    )
    assert decision_paths(model)["q"].kind == kind
    assert model(q=None).q is None


def test_nested_field_is_named_by_its_path():
    nested = {
        "type": "object",
        "properties": {
            "items": {"type": "array", "items": schema(QUESTIONS["score"][0], "string")}
        },
    }
    with pytest.raises(
        ValueError, match=r"Field 'items\[\]\.q' is a score decision field"
    ):
        StructuredModel.from_json_schema(nested)


@pytest.mark.parametrize(
    "extra",
    [{"enum": ["a", "b"]}, {"const": "a"}, {"format": "date"}, {"format": "date-time"}],
    ids=["enum", "const", "format-date", "format-date-time"],
)
def test_property_that_imports_as_another_type_is_rejected(extra):
    s = schema(QUESTIONS["choice"][0], "string")
    s["properties"]["q"].update(extra)
    with pytest.raises(
        ValueError,
        match="an enum, a const or a format such as date-time imports as another type",
    ):
        StructuredModel.from_json_schema(s)


def test_plain_wrong_type_error_leaves_out_enum_const_and_format():
    with pytest.raises(ValueError) as exc_info:
        StructuredModel.from_json_schema(schema(QUESTIONS["choice"][0], "integer"))
    assert "enum" not in str(exc_info.value)


def test_format_that_imports_as_a_string_is_accepted():
    s = schema(QUESTIONS["choice"][0], "string")
    s["properties"]["q"]["format"] = "email"
    model = StructuredModel.from_json_schema(s)
    assert decision_paths(model)["q"].kind == "choice"


def test_ref_to_a_wrong_type_definition_is_rejected():
    s = schema(QUESTIONS["score"][0], "string")
    prop = s["properties"]["q"]
    s["$defs"] = {"Answer": {"type": prop.pop("type")}}
    prop["$ref"] = "#/$defs/Answer"
    with pytest.raises(ValueError, match="Field 'q' is a score decision field"):
        StructuredModel.from_json_schema(s)


@pytest.mark.parametrize("kind", QUESTIONS)
@pytest.mark.parametrize("nullable", [False, True])
def test_matching_type_imports(kind, nullable):
    question, json_type = QUESTIONS[kind]
    model = StructuredModel.from_json_schema(
        schema(question, [json_type, "null"] if nullable else json_type)
    )
    assert decision_paths(model)["q"].kind == kind
    assert model().q is None


class Item(StructuredModel):
    intent: Optional[str] = Choice(["ask", "complain"])


class Plain(StructuredModel):
    queue: Optional[str] = Choice(["billing", "tech"])
    severity: Optional[int] = Score(["low", "high"])
    urgent: Optional[bool] = Noul()


class Described(StructuredModel):
    queue: Optional[str] = Choice(
        {"billing": "Money", "tech": None}, weight=2.0, description="Queue"
    )
    severity: Optional[int] = Score(["low", "high"], weight=0.5, description="How bad")
    urgent: Optional[bool] = Noul(
        "Act today?", weight=3.0, description="Urgent", on_invalid="missing"
    )
    items: Optional[List[Item]] = None
    note: str


@pytest.mark.parametrize("model", [Plain, Described])
def test_exported_schema_round_trips(model):
    exported = model.to_json_schema()
    assert not set(decision_paths(model)) & set(exported.get("required", []))
    rebuilt = StructuredModel.from_json_schema(exported)
    original, again = decision_paths(model), decision_paths(rebuilt)
    assert {
        p: (s.kind, s.labels, s.criteria, s.on_invalid) for p, s in again.items()
    } == {p: (s.kind, s.labels, s.criteria, s.on_invalid) for p, s in original.items()}
    again_props = rebuilt.to_json_schema()["properties"]
    for name in ("queue", "severity", "urgent"):
        assert again_props[name] == exported["properties"][name]
    if "items" in exported["properties"]:
        assert again_props["items"]["items"] == exported["properties"]["items"]["items"]


class WithRequired(StructuredModel):
    q: Optional[str] = Choice(["a", "b"], default=...)
    note: str


def test_exported_required_decision_field_round_trips():
    exported = WithRequired.to_json_schema()
    assert exported["required"] == ["q", "note"]
    assert exported["properties"]["q"]["type"] == ["string", "null"]
    rebuilt = StructuredModel.from_json_schema(exported)
    assert (
        decision_paths(rebuilt)["q"].labels == decision_paths(WithRequired)["q"].labels
    )
    assert rebuilt(q=None, note="x").q is None
    again = StructuredModel.from_json_schema(rebuilt.to_json_schema())
    assert again.to_json_schema()["properties"]["q"] == exported["properties"]["q"]
