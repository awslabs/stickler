"""``stickler_evaluator``: a stickler evaluator for Langfuse experiments."""

from typing import TYPE_CHECKING, Any, Callable, List, Type

from pydantic import BaseModel, ValidationError

from stickler.auto import EvalSpec, eval_for
from stickler.decisions.primitives import decision_fields

if TYPE_CHECKING:
    from langfuse import Evaluation

_METRICS = ("overall", "precision", "recall", "f1")


def stickler_evaluator(
    model: Type[BaseModel], *, prefix: str = "stickler"
) -> Callable[..., List["Evaluation"]]:
    """Build an evaluator for Langfuse's ``evaluators=[...]``.

    Works in ``run_experiment`` and ``run_batched_evaluation``. Each row gets
    one score per top-level field (``<prefix>.<field>``) plus
    ``<prefix>.overall``, ``.precision``, ``.recall`` and ``.f1``. The overall
    score's metadata holds the confusion-matrix counts.

    A prediction that fails validation scores 0.0 on all of them, with the
    reason in the overall score's comment. It does not raise: Langfuse drops
    a row whose evaluator raised, which would inflate the averages. A missing
    ``expected_output`` raises, and so does an invalid one when the prediction
    is valid, because both are dataset errors.

    Args:
        model: Anything ``stickler.eval_for()`` accepts: a pydantic model
            (comparators inferred) or a ``StructuredModel`` (used as
            configured).
        prefix: Starts every score name. Give each evaluator its own prefix
            when using several at once.

    Raises:
        ValueError: If a field is named ``overall``, ``precision``, ``recall``
            or ``f1``, because two scores would share one name.
    """
    spec = eval_for(model)
    clash = sorted(set(_METRICS) & set(spec.eval_model.model_fields))
    if clash:
        raise ValueError(
            f"model field(s) {', '.join(clash)} share a name with a stickler "
            "metric. Rename the field; a pydantic alias keeps the JSON name, "
            "e.g. overall_rating: str = Field(alias='overall')."
        )

    def evaluate(
        *, output: Any, expected_output: Any = None, **kwargs: Any
    ) -> List["Evaluation"]:
        # Imported here so this module loads without Langfuse. Plain dicts
        # would avoid the import, but run_batched_evaluation rejects them.
        from langfuse import Evaluation

        if expected_output is None:
            raise ValueError("stickler_evaluator needs an expected_output")

        # Check the prediction on its own, so an invalid expected_output is not
        # mistaken for an invalid prediction.
        error = None
        if isinstance(output, (BaseModel, dict)):
            try:
                output = spec._coerce(output)
                spec._to_eval_model(output)
            except ValidationError as exc:
                error = str(exc)
        else:
            error = (
                f"expected a {spec.source_cls.__name__} instance or a dict, "
                f"got {type(output).__name__}"
            )

        if error is None:
            result = spec.evaluate(expected_output, output)
            scores = {
                **result.field_scores,
                "overall": result.overall_score,
                "precision": result.precision,
                "recall": result.recall,
                "f1": result.f1,
            }
            details = {
                "metadata": {"confusion_matrix": result.confusion_matrix["overall"]}
            }
        else:
            names = [*_scored_fields(spec, expected_output), *_METRICS]
            scores = dict.fromkeys(names, 0.0)
            details = {"comment": f"prediction failed validation: {error}"}

        return [
            Evaluation(
                name=f"{prefix}.{name}",
                value=value,
                **(details if name == "overall" else {}),
            )
            for name, value in scores.items()
        ]

    # Langfuse labels its logs and statistics with the function's name.
    evaluate.__name__ = prefix
    return evaluate


def _scored_fields(spec: EvalSpec, expected_output: Any) -> List[str]:
    """The fields a valid prediction would be scored on.

    A decision field (``Choice``, ``Score``, ``Noul``) is scored only when the
    ground truth answers it.
    """
    try:
        expected_output = spec._coerce(expected_output)
    except (ValidationError, TypeError):
        pass  # Both sides are invalid; the row scores 0 either way.
    decisions = decision_fields(spec.source_cls)
    return [
        field
        for field in spec.eval_model.model_fields
        if field != "extra_fields"
        and (
            field not in decisions or getattr(expected_output, field, None) is not None
        )
    ]
