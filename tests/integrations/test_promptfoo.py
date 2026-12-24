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
    shutil.copy(ASSERTION, tmp_path)
    (tmp_path / "invoice.schema.json").write_text(example("json"))
    (tmp_path / "promptfooconfig.yaml").write_text(example("yaml"))
    subprocess.run(
        ["promptfoo", "eval", "--no-cache", "--no-write", "-o", "result.json"],
        cwd=tmp_path,
        env=dict(
            os.environ,
            PROMPTFOO_CONFIG_DIR=str(tmp_path / ".pf"),
            PROMPTFOO_DISABLE_AJV_STRICT_MODE="true",
            PROMPTFOO_PYTHON=sys.executable,
            PROMPTFOO_DISABLE_TELEMETRY="1",
            PROMPTFOO_DISABLE_UPDATE="1",
        ),
        check=True,
        timeout=90,
    )
    results = json.loads((tmp_path / "result.json").read_text())["results"]
    grade = results["results"][0]["gradingResult"]
    assert grade["score"] == 0.875
    assert grade["namedScores"] == {"invoice_id": 1, "vendor": 0}
    assert grade["namedScoreWeights"] == {"invoice_id": 3, "vendor": 1}
    metrics = results["prompts"][0]["metrics"]
    assert metrics["namedScores"] == {"invoice_id": 3, "vendor": 0}
    assert metrics["namedScoreWeights"] == grade["namedScoreWeights"]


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
