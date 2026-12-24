"""Compare Promptfoo JSON output to vars.expected using a Stickler schema."""

import json
from pathlib import Path

from stickler import StructuredModel, evaluate


def _object(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise TypeError("Expected a JSON object")
    return value


def get_assert(output, context):
    """Return a Promptfoo GradingResult. Configuration errors fail the run."""
    schema = context["config"]["schema"]
    if isinstance(schema, str):
        path = Path(schema.removeprefix("file://"))
        schema = json.loads(path.read_text(encoding="utf-8"))
    if not _object(schema).get("properties"):
        raise ValueError("config.schema needs object properties")
    model = StructuredModel.from_json_schema(schema)
    expected = model.model_validate(_object(context["vars"]["expected"]))
    try:
        actual = model.model_validate(_object(output))
    except (TypeError, ValueError):
        return {"pass": False, "score": 0.0, "reason": "Invalid JSON output for schema"}

    result = evaluate(expected, actual)
    scores = result.field_scores
    metadata = {"fieldScores": scores, "f1": result.f1}
    grade = {
        "pass": result.matched,
        "score": result.overall_score,
        "reason": f"Stickler similarity {result.overall_score:.3f}",
        "metadata": metadata,
    }
    return {
        **grade,
        "namedScores": scores,
        "namedScoreWeights": {name: result[name].weight for name in scores},
        "componentResults": [grade],
    }


if __name__ == "__main__":
    print(Path(__file__).resolve())
