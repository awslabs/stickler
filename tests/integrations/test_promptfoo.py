"""Contract and optional end-to-end checks for the Promptfoo guide."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from stickler.integrations.promptfoo import get_assert

ROOT = Path(__file__).resolve().parents[2]
GUIDE = (ROOT / "docs/docs/Guides/Integrations/promptfoo.md").read_text()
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


@pytest.mark.parametrize("bad", ["{", "null", [], None, 2, "[1]", '{"vendor": NaN}'])
def test_bad_output_fails_without_echoing_input(context, bad):
    grade = get_assert(bad, context)
    assert grade["pass"] is False
    assert grade["score"] == 0
    assert "A1" not in grade["reason"]
    assert grade["namedScores"] == {"invoice_id": 0, "vendor": 0}
    assert grade["namedScoreWeights"] == {"invoice_id": 3, "vendor": 1}
    assert grade["metadata"]["fieldScores"] == grade["namedScores"]
    assert grade["reason"] == "The output is not a JSON object"


ORDER_SCHEMA = {
    "type": "object",
    "required": ["id", "total", "status", "lines"],
    "properties": {
        "id": {"type": "string"},
        "total": {"type": "number"},
        "status": {"enum": ["open", "paid"]},
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["sku", "qty"],
                "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}},
            },
        },
        "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    },
}
ORDER = {
    "id": "SECRET-1",
    "total": 10.0,
    "status": "open",
    "lines": [{"sku": "x", "qty": 1}, {"sku": "y", "qty": 2}],
}


@pytest.mark.parametrize(
    "change, field, score, reason",
    [
        ({"total": ...}, "total", 0, "`total` is missing"),
        ({"total": None}, "total", 0, "`total` is not of type number"),
        ({"id": 777}, "id", 0, "`id` is not of type string"),
        ({"status": "zzz"}, "status", 0, "`status` is not one of the allowed values"),
        ({"lines": "zzz"}, "lines", 0, "`lines` is not of type array"),
        # The reference has no note, so leaving this out must not score 1.
        ({"note": 777}, "note", 0, "`note` fits none of the shapes the schema allows"),
        (
            {"lines": [{"sku": "x", "qty": "zzz"}, {"sku": "y", "qty": 2}]},
            "lines",
            0.75,
            "`lines[0].qty` is not of type integer",
        ),
        ({"lines": [{"sku": "x"}, {"sku": "y", "qty": 2}]}, "lines", 0.75, "`lines[0].qty` is missing"),
    ],
)
def test_one_bad_field_fails_the_row_and_keeps_the_other_scores(
    change, field, score, reason
):
    output = {k: v for k, v in {**ORDER, **change}.items() if v is not ...}
    context = {"config": {"schema": ORDER_SCHEMA}, "vars": {"expected": ORDER}}
    grade = get_assert(output, context)
    names = ORDER_SCHEMA["properties"]
    assert grade["namedScores"] == {**dict.fromkeys(names, 1), field: score}
    assert grade["score"] == pytest.approx((4 + score) / 5)
    assert grade["pass"] is False
    assert grade["reason"].startswith(reason)
    # Reasons are stored with the results, so they do not repeat values.
    assert not any(v in grade["reason"] for v in ("SECRET", "777", "zzz"))


def test_reason_names_wrong_fields(context):
    reason = get_assert(dict(REFERENCE, vendor="Beta"), context)["reason"]
    assert reason == "`vendor` scored 0.00; similarity 0.750, recall 1.000, pass at 0.7"


def test_threshold_sets_the_pass_bar(context):
    output = dict(REFERENCE, vendor="Beta")
    for threshold, passed in ((0.75, True), (0.8, False)):
        context["config"]["threshold"] = threshold
        assert get_assert(output, context)["pass"] is passed
    context["config"]["threshold"] = 1
    assert get_assert(REFERENCE, context)["pass"] is True


@pytest.mark.parametrize("threshold", [-0.1, 1.1, "0.9", True, None])
def test_invalid_threshold_is_configuration_error(context, threshold):
    context["config"]["threshold"] = threshold
    with pytest.raises(ValueError, match="config.threshold"):
        get_assert(REFERENCE, context)


@pytest.mark.parametrize("expected", ["not json", {"invoice_id": "A1"}, {}])
def test_bad_reference_is_not_a_model_failure(context, expected):
    context["vars"]["expected"] = expected
    with pytest.raises(ValueError):
        get_assert(REFERENCE, context)


def test_missing_setup_is_named(context):
    with pytest.raises(ValueError, match="vars.expected"):
        get_assert(REFERENCE, {**context, "vars": {}})
    with pytest.raises(ValueError, match="config.schema"):
        get_assert(REFERENCE, {**context, "config": {}})


def test_missing_schema_file_says_where_it_looked(context, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    context["config"]["schema"] = "absent.schema.json"
    with pytest.raises(FileNotFoundError, match="where you run promptfoo") as error:
        get_assert(REFERENCE, context)
    assert str(tmp_path.resolve() / "absent.schema.json") in str(error.value)


def run_promptfoo(tmp_path, schema, config):
    if not shutil.which("promptfoo"):
        pytest.skip("Promptfoo CLI not installed")
    project = tmp_path / "project"
    project.mkdir()
    (project / "invoice.schema.json").write_text(json.dumps(schema))
    (project / "promptfooconfig.yaml").write_text(config)
    run = subprocess.run(
        [
            "promptfoo",
            "eval",
            "-c",
            "promptfooconfig.yaml",
            "--no-cache",
            "--no-write",
            "-o",
            "result.json",
        ],
        cwd=project,
        env=dict(
            os.environ,
            PROMPTFOO_CONFIG_DIR=str(tmp_path / ".pf"),
            PYTHONPATH=str(ROOT / "src"),
            PROMPTFOO_PYTHON=sys.executable,
            PROMPTFOO_DISABLE_TELEMETRY="1",
            PROMPTFOO_DISABLE_UPDATE="1",
        ),
        check=False,
        timeout=90,
    )
    results = json.loads((project / "result.json").read_text())["results"]
    assert run.returncode == 100  # One intentional assertion failure.
    return results


def test_promptfoo_metrics(tmp_path):
    """The guide's own files: a wrong vendor passes, a missing one fails."""
    results = run_promptfoo(tmp_path, json.loads(example("json")), example("yaml"))
    rows = sorted(results["results"], key=lambda row: row["testIdx"])
    wrong, missing = [row["gradingResult"] for row in rows]
    assert (wrong["pass"], wrong["score"]) == (True, 0.75)
    assert (missing["pass"], missing["score"]) == (False, 0.75)
    assert missing["reason"].startswith("`vendor` is missing")
    for grade in (wrong, missing):
        assert grade["namedScores"] == {"invoice_id": 1, "vendor": 0}
        assert grade["namedScoreWeights"] == {"invoice_id": 3, "vendor": 1}
        (component,) = grade["componentResults"]
        assert component["metadata"]["fieldScores"] == grade["namedScores"]
    metrics = results["prompts"][0]["metrics"]
    assert metrics["namedScores"] == {"invoice_id": 6, "vendor": 0}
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
    assert failed["namedScores"] == {**grade["namedScores"], "_id": 0}
    assert failed["reason"].startswith("`_id` is missing; `a.b` scored 0.00")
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
@pytest.mark.parametrize("prefix", ["", "file://"])
def test_schema_path(tmp_path, monkeypatch, context, prefix, absolute):
    """A relative path starts from the working directory, as Promptfoo runs it."""
    path = tmp_path / "invoice.schema.json"
    path.write_text(example("json"))
    monkeypatch.chdir(tmp_path)
    context["config"]["schema"] = prefix + str(path if absolute else path.name)
    assert get_assert(REFERENCE, context)["score"] == 1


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


def one_test_config(output, expected):
    head = example("yaml").split("tests:\n")[0]
    test = {"vars": {"payload": json.dumps(output), "expected": expected}}
    return f"{head}tests: {json.dumps([test])}\n"


def test_promptfoo_sparse_exit(tmp_path, sparse):
    config = one_test_config({}, sparse["vars"]["expected"])
    results = run_promptfoo(tmp_path, sparse["config"]["schema"], config)
    grade = results["results"][0]["gradingResult"]
    assert grade["pass"] is False
    assert grade["score"] == 0.8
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
        # `oneOf` allows exactly one match, so its members must differ.
        strict = required or form == "oneOf"
        return {**node, "required": list(names)} if strict else node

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
    config = one_test_config({"customer": {"_id": "WRONG"}}, {"customer": {"_id": "C-1001"}})
    results = run_promptfoo(tmp_path, schema, config)
    grade = results["results"][0]["gradingResult"]
    assert grade["pass"] is False
    assert grade["namedScores"] == {"customer": 0}
    assert results["prompts"][0]["metrics"]["assertFailCount"] == 1
