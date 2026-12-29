"""Grade Promptfoo JSON output against ``vars.expected`` with a Stickler schema.

The schema decides whether an output is valid, and Stickler decides how right it
is. An output that breaks the schema always fails, but the fields it got right
keep their scores.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from jsonschema.validators import validator_for
from pydantic import ValidationError

from stickler.auto import eval_for
from stickler.structured_object_evaluator.models.structured_model import StructuredModel
from stickler.structured_object_evaluator.models.threshold_helper import ThresholdHelper

COMBINERS = ("anyOf", "oneOf", "allOf")
_FAULTS = {
    "enum": "is not one of the allowed values",
    "anyOf": "fits none of the shapes the schema allows",
}


def _object(value: Any) -> Dict[str, Any]:
    """``value`` as a dict, parsed first if it is JSON text."""
    if isinstance(value, str):
        value = json.loads(value, parse_constant=_not_json)
    if not isinstance(value, dict):
        raise TypeError("Expected a JSON object")
    return value


def _not_json(name: str) -> None:
    raise ValueError(f"{name} is not JSON")


def _key(name):
    # Dots delimit Stickler paths and Pydantic reserves leading underscores.
    # Escape the prefix too so user fields cannot impersonate an encoded key.
    if "." in name or name.startswith(("_", "pfkey_")):
        return "pfkey_" + name.encode().hex()
    return name


def _schema(node):
    """``node`` for building the model: keys encoded, and nothing required.

    A missing field then scores as missing, where a required one would stop the
    whole output from being scored. ``_problems`` checks ``required`` instead.
    """
    if not isinstance(node, dict):
        return node
    result = {k: v for k, v in node.items() if k != "required"}
    if "properties" in node:
        result["properties"] = {
            _key(k): _schema(v) for k, v in node["properties"].items()
        }
    for group in ("$defs", "definitions"):
        if group in node:
            result[group] = {k: _schema(v) for k, v in node[group].items()}
    for group in COMBINERS:
        if group in node:
            result[group] = [_schema(branch) for branch in node[group]]
    if "items" in node:
        result["items"] = _schema(node["items"])
    return result


def _branches(schema, root, seen=()):
    """Follow local pointers and combiners to every possible value schema."""
    if not isinstance(schema, dict):
        return []
    ref = schema.get("$ref", "")
    if "properties" not in schema and ref.startswith("#/"):
        if ref in seen:
            raise ValueError(f"Circular schema reference: {ref}")
        target = root
        for token in ref[2:].split("/"):
            part = token.replace("~1", "/").replace("~0", "~")
            target = target[int(part)] if isinstance(target, list) else target[part]
        return _branches(target, root, (*seen, ref))
    nested = [
        found
        for group in COMBINERS
        for branch in schema.get(group, [])
        for found in _branches(branch, root, seen)
    ]
    return [schema, *nested]


def _values(value, schema, root=None):
    if root is None:
        root = schema
    branches = _branches(schema, root)
    if isinstance(value, list):
        items = [b["items"] for b in branches if isinstance(b.get("items"), dict)]
        return [_values(item, {"anyOf": items}, root) for item in value]
    fields = [b["properties"] for b in branches if "properties" in b]
    if isinstance(value, dict) and fields:
        return {
            _key(k): _values(v, {"anyOf": [f[k] for f in fields if k in f]}, root)
            for k, v in value.items()
        }
    return value


def _load_schema(schema: Any) -> Dict[str, Any]:
    if isinstance(schema, str):
        path = Path(schema.removeprefix("file://"))
        if not path.is_file():
            raise FileNotFoundError(
                f"No schema file at {path.resolve()}. A relative path starts from "
                "the directory where you run promptfoo."
            )
        schema = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(schema, dict) or not schema.get("properties"):
        raise ValueError("config.schema must be an object schema with properties")
    return schema


def _problems(value: Any, schema: Dict[str, Any]) -> List[str]:
    """How ``value`` breaks ``schema``, without repeating any of its values."""
    found = []
    validator = validator_for(schema)(schema)
    for error in validator.iter_errors(value):
        where = "".join(
            f"[{part}]" if isinstance(part, int) else f".{part}"
            for part in error.absolute_path
        ).lstrip(".")
        if error.validator == "required":
            prefix = f"{where}." if where else ""
            found += [
                f"`{prefix}{name}` is missing"
                for name in error.validator_value
                if name not in error.instance
            ]
        elif error.validator == "type":
            kinds = error.validator_value
            kinds = kinds if isinstance(kinds, list) else [kinds]
            found.append(f"`{where}` is not of type {' or '.join(kinds)}")
        else:
            subject = f"`{where}`" if where else "the output"
            fault = _FAULTS.get(
                error.validator, f"breaks the schema's `{error.validator}` rule"
            )
            found.append(f"{subject} {fault}")
    return list(dict.fromkeys(found))


def _drop(data: Any, location: Tuple[Any, ...]) -> bool:
    """Remove the value at a validation error's location, or as near as exists."""
    holder = key = None
    for part in location:
        # Pydantic also names the union member it tried, which is not in the data.
        inside = (isinstance(data, dict) and part in data) or (
            isinstance(data, list) and isinstance(part, int) and part < len(data)
        )
        if inside:
            holder, key, data = data, part, data[part]
    if holder is None:
        return False
    del holder[key]
    return True


def _usable(model: Any, data: Dict[str, Any]) -> Tuple[Any, set]:
    """The model from what is usable in ``data``, and the fields left out whole."""
    before = set(data)
    while True:
        try:
            return model.model_validate(data), before - set(data)
        except ValidationError as error:
            # Last first, so removing a list item leaves earlier positions right.
            locations = sorted({e["loc"] for e in error.errors()}, key=str, reverse=True)
            if not any([_drop(data, location) for location in locations]):
                raise


def _threshold(config: Dict[str, Any], default: float) -> float:
    threshold = config.get("threshold", default)
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not 0 <= threshold <= 1
    ):
        raise ValueError(
            f"config.threshold must be a number from 0 to 1, not {threshold!r}"
        )
    return threshold


def get_assert(output: Any, context: Dict[str, Any]) -> Dict[str, Any]:
    """Grade one output, as a Promptfoo ``GradingResult``.

    Args:
        output: The provider's response, a JSON object or JSON text.
        context: Promptfoo's assertion context. ``vars.expected`` holds the
            reference. ``config.schema`` holds the JSON Schema or a path to it,
            and ``config.threshold`` the optional pass bar.

    Raises:
        ValueError, FileNotFoundError: The schema, threshold or reference is
            wrong. A bad output never raises: it fails with a reason.
    """
    config = context.get("config") or {}
    if "schema" not in config:
        raise ValueError("Set config.schema to a JSON Schema or a path to one")
    if "expected" not in context.get("vars", {}):
        raise ValueError("Set vars.expected to the reference for this test")
    schema = _load_schema(config["schema"])
    model = StructuredModel.from_json_schema(_schema(schema))
    threshold = _threshold(config, model.match_threshold)
    names = {_key(name): name for name in schema["properties"]}
    spec = eval_for(model)
    fields = spec.explain()
    weights = {name: fields[key]["weight"] for key, name in names.items()}

    reference = _object(context["vars"]["expected"])
    if wrong := _problems(reference, schema):
        raise ValueError("vars.expected does not fit the schema: " + ", ".join(wrong))
    expected = model.model_validate(_values(reference, schema))

    try:
        data = _object(output)
        actual, unusable = _usable(model, _values(data, schema))
    except (TypeError, ValueError):
        # Promptfoo leaves absent metrics out of its averages, so give them all.
        scores = dict.fromkeys(weights, 0.0)
        return _grade(False, 0.0, 0.0, "The output is not a JSON object", scores, weights)

    result = spec.evaluate(expected, actual)
    scores = {names[k]: value for k, value in result.field_scores.items()}
    score = result.overall_score
    # A value of the wrong type was left out. Where the reference has none
    # either, that would score as a correct blank.
    for name in {names[k] for k in unusable if k in names}:
        score = max(0.0, score - scores[name] * weights[name] / sum(weights.values()))
        scores[name] = 0.0

    problems = _problems(data, schema)
    # Fields blank on both sides raise the score, so finding enough of the
    # reference's values is a separate condition.
    counts = result.confusion_matrix["overall"]
    if counts["tp"] + counts["fn"] + counts["fd"]:
        found = ThresholdHelper.is_above_threshold(result.recall, threshold)
        summary = f"similarity {score:.3f}, recall {result.recall:.3f}"
    else:
        found = counts["fa"] == 0
        summary = f"similarity {score:.3f}"
        if not found:
            problems.append("values where the reference has none")
    passed = (
        not problems and found and ThresholdHelper.is_above_threshold(score, threshold)
    )
    low = [
        f"`{name}` scored {value:.2f}"
        for name, value in scores.items()
        if value < 1 and not any(p.startswith(f"`{name}` ") for p in problems)
    ]
    reason = "; ".join([*problems, *low, f"{summary}, pass at {threshold:g}"])
    return _grade(passed, score, result.f1, reason, scores, weights)


def _grade(passed, score, f1, reason, scores, weights) -> Dict[str, Any]:
    return {
        "pass": passed,
        "score": score,
        "reason": reason[0].upper() + reason[1:],
        "metadata": {"fieldScores": scores, "f1": f1},
        "namedScores": scores,
        "namedScoreWeights": weights,
    }
