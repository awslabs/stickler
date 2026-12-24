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
    assert grade["componentResults"][0]["metadata"] == grade["metadata"]
    json.dumps(grade, allow_nan=False)


def test_exact_id_and_threshold(context):
    assert get_assert(REFERENCE, context)["score"] == 1
    assert get_assert(dict(REFERENCE, invoice_id="A2"), context)["score"] == 0.25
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
    assert grade["componentResults"][0]["metadata"] == grade["metadata"]


def test_bad_reference_is_not_a_model_failure(context):
    context["vars"]["expected"] = "not json"
    with pytest.raises(ValueError):
        get_assert(REFERENCE, context)


def test_missing_schema(context):
    context["config"]["schema"] = "file://absent.schema.json"
    with pytest.raises(FileNotFoundError):
        get_assert(REFERENCE, context)


@pytest.mark.skipif(not shutil.which("promptfoo"), reason="Promptfoo CLI not installed")
def test_promptfoo_metrics(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    shutil.copy(ASSERTION, project)
    (project / "invoice.schema.json").write_text(example("json"))
    config = example("yaml")
    invalid = config.split("tests:\n")[1].replace(',"vendor":"Beta"', "")
    (project / "promptfooconfig.yaml").write_text(config + invalid)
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
    rows = sorted(results["results"], key=lambda row: row["testIdx"])
    grade, failed = [row["gradingResult"] for row in rows]
    assert failed["pass"] is False
    assert failed["namedScores"] == {"invoice_id": 0, "vendor": 0}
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
