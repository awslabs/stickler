"""``SticklerScorer``: a stickler scorer for ``mlflow.genai.evaluate``.

MLflow's built-in genai scorers are almost all LLM judges, so evaluating
structured extraction in MLflow today means paying a model call per row to
judge a dict, or getting one boolean back. This scorer instead runs
stickler's deterministic field-by-field comparison and returns one numeric
``Feedback`` per field, so MLflow's aggregation and ``result_df``
construction fan the fields out into their own metrics and columns.

The one way to get this wrong is packing ``field_scores`` into a single
dict-valued ``Feedback``: MLflow only aggregates numeric values, so every
per-field aggregate would be silently dropped.
"""

import json
from typing import Any, List, Optional, Type, Union

from pydantic import BaseModel, PrivateAttr, ValidationError

try:
    from mlflow.entities.assessment import Feedback
    from mlflow.genai.scorers import Scorer
except ImportError as exc:  # pragma: no cover - exercised without MLflow
    raise ImportError(
        "stickler.integrations.mlflow requires MLflow. "
        'Install it with: pip install "stickler-eval[mlflow]"'
    ) from exc

from stickler.auto import EvalSpec, eval_for


class SticklerScorer(Scorer):
    """Score structured output field by field inside MLflow GenAI evaluation.

    Args:
        model: The model class to score against, anything
            ``stickler.eval_for()`` accepts: a pydantic ``BaseModel``
            subclass (comparators inferred) or a ``StructuredModel``
            subclass (used as configured). The evaluation spec is built
            once here, not per row.
        name: Scorer name MLflow shows for this scorer. It also prefixes
            every ``Feedback`` name (``<name>/<field>``), so two scorers
            in one ``evaluate`` call keep separate metrics. The default
            keeps the ``stickler/<field>`` names.
        expectation_key: Which key of ``expectations`` holds the ground
            truth. Leave unset when ``expectations`` is the ground-truth
            dict itself, as in a dataset ``expectations`` column. Set it
            when expectations come from assessments logged on a trace,
            where MLflow passes them keyed by expectation name, e.g.
            ``{"expected_invoice": {...}}``.
        match_threshold: Passed through to ``stickler.eval_for()``. It
            drives list pairing and field thresholds for a plain pydantic
            model; it does not change per-field similarity scores.
        **kwargs: Forwarded to MLflow's ``Scorer`` (``aggregations``,
            ``description``, ``timeout``, ...).

    Each row returns one numeric ``Feedback`` per top-level field
    (``<name>/<field>``), plus ``<name>/overall``,
    ``<name>/precision``, ``<name>/recall`` and ``<name>/f1``. The
    overall feedback carries the confusion-matrix rollup as JSON in its
    ``confusion_matrix`` metadata. No pass/fail ``matched`` feedback is
    emitted: an empty prediction can clear the match threshold on a
    sparse schema while recall is 0.

    A prediction that fails validation (a missing field, a wrong type,
    a raw JSON string instead of a dict) scores 0.0 on every field and
    on overall/precision/recall/f1, with the validation error in the
    overall feedback's rationale and ``error`` metadata. It must not
    raise: MLflow averages only the rows that scored, so raising would
    drop the broken row from every mean and inflate the metrics. With a
    valid prediction, an invalid ground truth still raises, so dataset
    errors are not masked as model failures; when both are invalid the
    row scores 0 like any other broken prediction.

    ``field_scores`` covers top-level fields only, so a nested
    ``address: Address`` field scores as ``stickler/address``, not
    ``stickler/address.city`` (see issue #249 for per-field scores under
    ``List[StructuredModel]``).

    This scorer works in-process in ``mlflow.genai.evaluate`` with no
    MLflow change. ``.register()`` (scheduled and online scoring) is not
    reachable: MLflow only deserialises third-party scorers from its own
    allowlist, so that needs an upstream MLflow change. Configuration by
    JSON Schema or dotted path is likewise not supported yet; pass the
    model class.
    """

    _spec: EvalSpec = PrivateAttr()
    _expectation_key: Optional[str] = PrivateAttr(default=None)

    def __init__(
        self,
        model: Type[BaseModel],
        *,
        name: str = "stickler",
        expectation_key: Optional[str] = None,
        match_threshold: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self._spec = eval_for(model, match_threshold=match_threshold)
        self._expectation_key = expectation_key

    def __call__(
        self,
        *,
        outputs: Union[BaseModel, dict],
        expectations: Optional[dict] = None,
    ) -> List[Feedback]:
        ground_truth = self._ground_truth(expectations)
        # Validate the prediction on its own, before scoring. A broken
        # prediction scores 0 (see class docstring); validating here,
        # rather than catching errors from spec.evaluate, keeps an
        # invalid ground truth raising instead of scoring 0 too.
        if not isinstance(outputs, (BaseModel, dict)):
            return self._zero_feedback(
                TypeError(
                    f"expected a {self._spec.source_cls.__name__} instance "
                    f"or a dict, got {type(outputs).__name__}"
                )
            )
        try:
            prediction = self._validate_prediction(outputs)
        except ValidationError as exc:
            # Only validation failures score 0. A TypeError from inside a
            # user's own validator is a bug in their model, not a wrong
            # prediction, so it propagates instead of being scored.
            return self._zero_feedback(exc)
        result = self._spec.evaluate(ground_truth, prediction)
        feedback = [
            Feedback(name=f"{self.name}/{field}", value=score)
            for field, score in result.field_scores.items()
        ]
        feedback.append(
            Feedback(
                name=f"{self.name}/overall",
                value=result.overall_score,
                metadata={
                    # Only the rollup: the full matrix grows with list
                    # length, and MLflow stores metadata on every row.
                    # Metadata values must be strings, hence json.dumps.
                    "confusion_matrix": json.dumps(
                        result.confusion_matrix.get("overall", {})
                    )
                },
            )
        )
        feedback.append(Feedback(name=f"{self.name}/precision", value=result.precision))
        feedback.append(Feedback(name=f"{self.name}/recall", value=result.recall))
        feedback.append(Feedback(name=f"{self.name}/f1", value=result.f1))
        return feedback

    def _validate_prediction(self, outputs: Any) -> BaseModel:
        """Coerce ``outputs`` the way ``EvalSpec.evaluate`` would.

        A model instance passes, a dict is validated into the source
        class (the caller has already rejected anything else). The
        prediction is then rebuilt the way ``EvalSpec.evaluate`` builds
        it -- through the eval model, from the JSON dump:
        ``StructuredModel`` fields default to ``None`` without
        validation, so a prediction missing a field passes the first
        pass and only fails on that rebuild, which would raise out of
        the scorer and drop the row from MLflow's means, the exact
        failure this validation exists to prevent.

        Re-validating against the source class instead would break
        valid predictions: ``model_dump()`` writes field names, so a
        model with field aliases (camelCase JSON from an LLM) and no
        ``populate_by_name`` fails its own dump; a non-idempotent
        ``mode="before"`` validator would run twice; and a
        ``@computed_field`` would trip ``extra="forbid"``. The eval
        model is built from field names, so none of that applies.
        """
        if isinstance(outputs, BaseModel):
            prediction = outputs
        else:
            prediction = self._spec.source_cls.model_validate(outputs)
        self._spec.eval_model.from_json(prediction.model_dump(mode="json"))
        return prediction

    def _zero_feedback(self, exc: Exception) -> List[Feedback]:
        """0.0 for every field and derived metric, error attached."""
        summary = f"prediction failed validation: {exc}"
        feedback = [
            Feedback(name=f"{self.name}/{field}", value=0.0)
            # exclude=True drops StructuredModel's internal
            # extra_fields, which field_scores never reports.
            for field, info in self._spec.source_cls.model_fields.items()
            if not info.exclude
        ]
        feedback.append(
            Feedback(
                name=f"{self.name}/overall",
                value=0.0,
                rationale=summary,
                metadata={"error": summary},
            )
        )
        for metric in ("precision", "recall", "f1"):
            feedback.append(Feedback(name=f"{self.name}/{metric}", value=0.0))
        return feedback

    def _ground_truth(self, expectations: Optional[dict]) -> Any:
        if expectations is None:
            raise ValueError(
                "SticklerScorer needs expectations (the ground truth) to "
                "score against; got None. Provide an expectations column "
                "in the evaluation data, or log an expectation assessment "
                "on the trace and name it with expectation_key."
            )
        if self._expectation_key is None:
            return expectations
        if self._expectation_key not in expectations:
            raise KeyError(
                f"expectation_key {self._expectation_key!r} not in "
                f"expectations; available keys: {sorted(expectations)}"
            )
        return expectations[self._expectation_key]
