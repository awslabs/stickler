"""Contract and optional end-to-end checks for the Promptfoo guide."""

import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ASSERTION = ROOT / "integrations/promptfoo/stickler_assert.py"
GUIDE = (ROOT / "docs/docs/Guides/Integrations/promptfoo.md").read_text()
get_assert = runpy.run_path(str(ASSERTION))["get_assert"]
REFERENCE = {"invoice_id": "A1", "vendor": "Acme"}


def example(language):
    return GUIDE.split("```" + language + "\n")[1].split("```")[0]


@pytest.fixture
def context():
    return {
        "config": {"schema": json.loads(example("json"))},
        "vars": {"expected": REFERENCE},
    }


@pytest.mark.parametrize("encode", [dict, json.dumps])
def test_weighted_fields(context, encode):
    context["vars"]["expected"] = encode(REFERENCE)
    grade = get_assert(encode(dict(REFERENCE, vendor="Beta")), context)
    assert grade["pass"] is True
    assert grade["score"] == 0.75
    assert grade["namedScores"] == {"invoice_id": 1, "vendor": 0}
    assert grade["namedScoreWeights"] == {"invoice_id": 3, "vendor": 1}
    assert grade["metadata"]["fieldScores"] == grade["namedScores"]
    json.dumps(grade, allow_nan=False)


def test_exact_id_and_threshold(context):
    assert get_assert(REFERENCE, context)["score"] == 1
    wrong = get_assert(dict(REFERENCE, invoice_id="A2"), context)
    assert wrong["score"] == 0.25
    assert wrong["pass"] is False
    assert (
        get_assert(dict(REFERENCE, vendor="Acma"), context)["namedScores"]["vendor"]
        == 0
    )


@pytest.mark.parametrize("bad", ["{", "null", [], None, 2, {}, {"invoice_id": "A1"}])
def test_bad_output_fails_without_echoing_input(context, bad):
    grade = get_assert(bad, context)
    assert grade["pass"] is False
    assert grade["score"] == 0
    assert "A1" not in grade["reason"]
    assert grade["namedScores"] == {"invoice_id": 0, "vendor": 0}
    assert grade["namedScoreWeights"] == {"invoice_id": 3, "vendor": 1}
    assert grade["metadata"]["fieldScores"] == grade["namedScores"]


def test_bad_reference_is_not_a_model_failure(context):
    context["vars"]["expected"] = "not json"
    with pytest.raises(ValueError):
        get_assert(REFERENCE, context)


def test_missing_schema(context):
    context["config"]["schema"] = "file://absent.schema.json"
    with pytest.raises(FileNotFoundError):
        get_assert(REFERENCE, context)


def run_promptfoo(tmp_path, schema, config):
    if not shutil.which("promptfoo"):
        pytest.skip("Promptfoo CLI not installed")
    project = tmp_path / "project"
    project.mkdir()
    shutil.copy(ASSERTION, project)
    (project / "invoice.schema.json").write_text(json.dumps(schema))
    (project / "promptfooconfig.yaml").write_text(config)
    run = subprocess.run(
        [
            "promptfoo",
            "eval",
            "-c",
            "project/promptfooconfig.yaml",
            "--no-cache",
            "--no-write",
            "-o",
            "result.json",
        ],
        cwd=tmp_path,
        env=dict(
            os.environ,
            PROMPTFOO_CONFIG_DIR=str(tmp_path / ".pf"),
            PROMPTFOO_DISABLE_AJV_STRICT_MODE="true",
            PROMPTFOO_PYTHON=sys.executable,
            PROMPTFOO_DISABLE_TELEMETRY="1",
            PROMPTFOO_DISABLE_UPDATE="1",
        ),
        check=False,
        timeout=90,
    )
    results = json.loads((tmp_path / "result.json").read_text())["results"]
    assert run.returncode == 100  # One intentional assertion failure.
    return results


def test_promptfoo_metrics(tmp_path):
    config = example("yaml")
    invalid = config.split("tests:\n")[1].replace(',"vendor":"Beta"', "")
    results = run_promptfoo(tmp_path, json.loads(example("json")), config + invalid)
    rows = sorted(results["results"], key=lambda row: row["testIdx"])
    grade, failed = [row["gradingResult"] for row in rows]
    assert failed["pass"] is False
    assert failed["namedScores"] == {"invoice_id": 0, "vendor": 0}
    assert len(grade["componentResults"]) == 2
    component = next(
        c for c in grade["componentResults"] if c["assertion"]["type"] == "python"
    )
    assert component["metadata"]["fieldScores"] == grade["namedScores"]
    assert grade["score"] == 0.875
    assert grade["namedScores"] == {"invoice_id": 1, "vendor": 0}
    assert grade["namedScoreWeights"] == {"invoice_id": 3, "vendor": 1}
    metrics = results["prompts"][0]["metrics"]
    assert metrics["namedScores"] == {"invoice_id": 3, "vendor": 0}
    assert metrics["namedScoreWeights"] == {"invoice_id": 6, "vendor": 2}
    assert metrics["namedScoresCount"] == {"invoice_id": 2, "vendor": 2}


@pytest.mark.parametrize("weight", [0, -1])
def test_invalid_weight_is_configuration_error(context, weight):
    context["config"]["schema"]["properties"]["vendor"]["x-aws-stickler-weight"] = (
        weight
    )
    with pytest.raises(ValueError, match="weight"):
        get_assert(REFERENCE, context)


def test_nested_fields_and_reordered_lists(context):
    context["config"]["schema"]["properties"].update(
        address={"type": "object", "properties": {"city": {"type": "string"}}},
        tags={"type": "array", "items": {"type": "string"}},
    )
    context["vars"]["expected"] = dict(
        REFERENCE, address={"city": "東京"}, tags=["a", "b"]
    )
    grade = get_assert(dict(context["vars"]["expected"], tags=["b", "a"]), context)
    assert grade["namedScores"] == {
        "invoice_id": 1,
        "vendor": 1,
        "address": 1,
        "tags": 1,
    }
    assert grade["namedScoreWeights"]["address"] == 1


def test_literal_names_and_collisions(context):
    fields = ["_id", "id", "a.b", "pfkey_612e62"]
    schema = {
        "type": "object",
        "properties": {
            k: {"type": "string", "x-aws-stickler-weight": i}
            for i, k in enumerate(fields, 1)
        },
        "required": fields,
    }
    context["config"]["schema"] = schema
    context["vars"]["expected"] = dict.fromkeys(fields, "x")
    actual = dict.fromkeys(fields, "x")
    actual["a.b"] = "y"
    grade = get_assert(actual, context)
    assert grade["namedScores"] == {"_id": 1, "id": 1, "a.b": 0, "pfkey_612e62": 1}
    assert grade["namedScoreWeights"] == dict(zip(fields, range(1, 5)))
    assert grade["metadata"]["fieldScores"] == grade["namedScores"]
    del actual["_id"]
    failed = get_assert(actual, context)
    assert failed["namedScores"] == dict.fromkeys(fields, 0)
    assert failed["namedScoreWeights"] == grade["namedScoreWeights"]


def test_nested_literal_keys(context):
    context["config"]["schema"]["properties"]["lines"] = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {"_sku.id": {"type": "string"}},
            "required": ["_sku.id"],
        },
    }
    context["vars"]["expected"] = dict(REFERENCE, lines=[{"_sku.id": "x"}])
    assert get_assert(context["vars"]["expected"], context)["namedScores"]["lines"] == 1
    assert get_assert({}, context)["namedScores"]["lines"] == 0


@pytest.mark.parametrize("absolute", [False, True])
def test_schema_is_relative_to_assertion(tmp_path, monkeypatch, context, absolute):
    project = tmp_path / "project"
    project.mkdir()
    script = shutil.copy(ASSERTION, project)
    path = project / "invoice.schema.json"
    path.write_text(example("json"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / path.name).write_text("invalid shadow file")
    context["config"]["schema"] = "file://" + str(path if absolute else path.name)
    assert runpy.run_path(str(script))["get_assert"](REFERENCE, context)["score"] == 1


@pytest.fixture
def sparse():
    schema = {
        "type": "object",
        "properties": {f"f{i}": {"type": "string"} for i in range(10)},
    }
    return {
        "config": {"schema": schema},
        "vars": {"expected": {"f0": "ACME", "f1": "42"}},
    }


def test_sparse_prediction_needs_recall(sparse):
    grade = get_assert({}, sparse)
    assert grade["score"] == 0.8
    assert grade["metadata"]["f1"] == 0
    assert grade["pass"] is False
    partial = {"f0": "ACME"}
    assert get_assert(partial, sparse)["pass"] is False
    sparse["config"]["schema"]["x-aws-stickler-match-threshold"] = 0.5
    assert get_assert(partial, sparse)["pass"] is True


def test_empty_reference_rejects_false_alarms(sparse):
    sparse["vars"]["expected"] = {}
    assert get_assert({}, sparse)["pass"] is True
    assert get_assert({"f1": "extra"}, sparse)["pass"] is False


def test_promptfoo_sparse_exit(tmp_path, sparse):
    config = (
        example("yaml")
        .replace('{"invoice_id":"A1","vendor":"Beta"}', "{}")
        .replace("{invoice_id: A1, vendor: Acme}", '{f0: ACME, f1: "42"}')
    )
    results = run_promptfoo(tmp_path, sparse["config"]["schema"], config)
    grade = results["results"][0]["gradingResult"]
    assert grade["pass"] is False
    assert grade["score"] == 0.9
    assert results["prompts"][0]["metrics"]["assertPassCount"] == 1
    assert results["prompts"][0]["metrics"]["assertFailCount"] == 1


@pytest.mark.parametrize("use_ref", [True, False])
def test_nested_dotted_property(use_ref):
    child = {
        "type": "object",
        "properties": {"a.b": {"type": "string"}},
        "required": ["a.b"],
    }
    schema = {"type": "object", "properties": {}}
    if use_ref:
        schema["$defs"] = {"Child": child}
        schema["properties"]["v"] = {"$ref": "#/$defs/Child"}
    else:
        schema["properties"]["v"] = {"anyOf": [child, {"type": "null"}]}
    expected = {"v": {"a.b": "x"}}
    context = {"config": {"schema": schema}, "vars": {"expected": expected}}
    assert get_assert(expected, context)["score"] == 1
    assert get_assert({"v": {"a.b": "y"}}, context)["score"] == 0


def test_sparse_all_wrong_values_fail(sparse):
    grade = get_assert({"f0": "xxxx", "f1": "00"}, sparse)
    assert grade["score"] == 0.8
    assert grade["pass"] is False


@pytest.mark.parametrize("key", ["_id", "a.b"])
@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize(
    "form", ["allOf", "oneOf", "anyOf", "chain", "nullable", "pointer"]
)
def test_wrapped_customer_values(form, required, key):
    customer = {"type": "object", "properties": {key: {"type": "string"}}}
    if required:
        customer["required"] = [key]
    definitions = {"Customer": customer}
    ref = {"$ref": "#/$defs/Customer"}
    if form == "chain":
        definitions["Alias"] = ref
        field = {"$ref": "#/$defs/Alias"}
    elif form == "nullable":
        definitions["Alias"] = {"anyOf": [ref, {"type": "null"}]}
        field = {"$ref": "#/$defs/Alias"}
    elif form == "pointer":
        definitions["P"] = {"type": "object", "properties": {"k": customer}}
        field = {"$ref": "#/$defs/P/properties/k"}
    else:
        field = {form: [ref]}
    schema = {"type": "object", "$defs": definitions, "properties": {"customer": field}}
    expected = {"customer": {key: "C-1001"}}
    context = {"config": {"schema": schema}, "vars": {"expected": expected}}
    wrong = get_assert({"customer": {key: "WRONG"}}, context)
    assert wrong["namedScores"] == {"customer": 0}
    assert wrong["pass"] is False
    assert get_assert(expected, context)["namedScores"] == {"customer": 1}


@pytest.mark.parametrize("key", ["_id", "a.b", "id"])
@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize("as_list", [False, True], ids=["value", "list"])
@pytest.mark.parametrize("form", ["anyOf", "oneOf", "object-or-string", "allOf"])
def test_wrong_value_fails_when_a_combiner_has_several_branches(
    form, as_list, required, key
):
    def model(*names):
        node = {"type": "object", "properties": {n: {"type": "string"} for n in names}}
        return {**node, "required": list(names)} if required else node

    person, company = {"$ref": "#/$defs/Person"}, {"$ref": "#/$defs/Company"}
    field = {
        "anyOf": {"anyOf": [person, company]},
        "oneOf": {"oneOf": [person, company]},
        "object-or-string": {"anyOf": [person, {"type": "string"}]},
        "allOf": {"allOf": [person, {"description": "Who placed the order"}]},
    }[form]
    if as_list:
        field = {"type": "array", "items": field}
    schema = {
        "type": "object",
        "$defs": {"Person": model(key, "name"), "Company": model(key, "vat")},
        "properties": {"customer": field},
    }

    def data(value):
        customer = {key: value, "name": "Acme"}
        return {"customer": [customer] if as_list else customer}

    expected = data("C-1001")
    context = {"config": {"schema": schema}, "vars": {"expected": expected}}
    wrong = get_assert(data("WRONG"), context)["namedScores"]["customer"]
    assert get_assert(expected, context)["namedScores"] == {"customer": 1}
    assert wrong < 1, wrong


def test_promptfoo_optional_customer_id(tmp_path):
    schema = {
        "type": "object",
        "properties": {"customer": {"allOf": [{"$ref": "#/$defs/Customer"}]}},
        "$defs": {
            "Customer": {"type": "object", "properties": {"_id": {"type": "string"}}}
        },
    }
    config = (
        example("yaml")
        .replace('{"invoice_id":"A1","vendor":"Beta"}', '{"customer":{"_id":"WRONG"}}')
        .replace("{invoice_id: A1, vendor: Acme}", "{customer: {_id: C-1001}}")
    )
    results = run_promptfoo(tmp_path, schema, config)
    grade = results["results"][0]["gradingResult"]
    assert grade["pass"] is False
    assert grade["namedScores"] == {"customer": 0}
    assert results["prompts"][0]["metrics"]["assertPassCount"] == 1
