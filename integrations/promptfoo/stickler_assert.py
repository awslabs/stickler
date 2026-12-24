"""Compare Promptfoo JSON output to vars.expected using a Stickler schema."""

import json
from pathlib import Path

from stickler import StructuredModel, eval_for


def _object(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise TypeError("Expected a JSON object")
    return value


def _key(name):
    # Dots delimit Stickler paths and Pydantic reserves leading underscores.
    # Escape the prefix too so user fields cannot impersonate an encoded key.
    if "." in name or name.startswith(("_", "pfkey_")):
        return "pfkey_" + name.encode().hex()
    return name


def _schema(node):
    if not isinstance(node, dict):
        return node
    result = node.copy()
    if "properties" in node:
        result["properties"] = {
            _key(k): _schema(v) for k, v in node["properties"].items()
        }
        if "required" in node:
            result["required"] = [_key(k) for k in node["required"]]
    if "items" in node:
        result["items"] = _schema(node["items"])
    return result


def _values(value, schema):
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        return [_values(item, schema["items"]) for item in value]
    if isinstance(value, dict) and "properties" in schema:
        fields = schema["properties"]
        return {_key(k): _values(v, fields.get(k, {})) for k, v in value.items()}
    return value


def get_assert(output, context):
    """Return a Promptfoo GradingResult. Configuration errors fail the run."""
    schema = context["config"]["schema"]
    if isinstance(schema, str):
        path = Path(__file__).resolve().parent / schema.removeprefix("file://")
        schema = json.loads(path.read_text(encoding="utf-8"))
    if not _object(schema).get("properties"):
        raise ValueError("config.schema needs object properties")

    model = StructuredModel.from_json_schema(_schema(schema))
    spec = eval_for(model)
    names = {_key(name): name for name in schema["properties"]}
    expected = model.model_validate(
        _values(_object(context["vars"]["expected"]), schema)
    )
    try:
        actual = model.model_validate(_values(_object(output), schema))
    except (TypeError, ValueError):
        # Promptfoo omits absent metrics from averages. Count this row once.
        fields = spec.explain()
        scores = {name: 0.0 for name in names.values()}
        weights = {name: fields[key]["weight"] for key, name in names.items()}
        passed, score, f1 = False, 0.0, 0.0
        reason = "Invalid JSON output for schema"
    else:
        result = spec.evaluate(expected, actual)
        scores = {names[k]: value for k, value in result.field_scores.items()}
        weights = {names[k]: result[k].weight for k in result.field_scores}
        passed, score, f1 = result.matched, result.overall_score, result.f1
        reason = f"Stickler similarity {score:.3f}"

    grade = {
        "pass": passed,
        "score": score,
        "reason": reason,
        "metadata": {"fieldScores": scores, "f1": f1},
    }
    return {
        **grade,
        "namedScores": scores,
        "namedScoreWeights": weights,
        "componentResults": [grade],
    }


if __name__ == "__main__":
    print(Path(__file__).resolve())
