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
from stickler.decisions.primitives import decision_fields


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

    A prediction that fails validation (a missing required field, a
    wrong type, a raw JSON string instead of a dict) scores 0.0 on
    every field and
    on overall/precision/recall/f1, with the validation error in the
    overall feedback's rationale and ``error`` metadata. It must not
    raise: MLflow averages only the rows that scored, so raising would
    drop the broken row from every mean and inflate the metrics. With a
    valid prediction, an invalid ground truth still raises, so dataset
    errors are not masked as model failures; when both are invalid the
    row scores 0 like any other broken prediction. An omitted
    ``ComparableField`` on a ``StructuredModel`` is not a validation
    failure: ``EvalSpec.evaluate`` scores the fields that are present,
    and so does this scorer.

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
        # A field named like a derived metric would emit two Feedbacks
        # with the same name, and MLflow would average the field score
        # and the derived metric into one blended mean that is neither
        # (review on PR #822). Reject rather than rename the derived
        # metrics, whose names are the agreed shape (#372).
        clash = {"overall", "precision", "recall", "f1"} & set(
            self._spec.eval_model.model_fields
        )
        if clash:
            raise ValueError(
                f"model field(s) {', '.join(sorted(clash))} collide with "
                "SticklerScorer's derived metric names "
                "(overall/precision/recall/f1): their feedback would "
                "share a name with the derived metric, and MLflow would "
                "average the two into one blended mean. Rename the "
                "field(s) -- a pydantic alias keeps the JSON name, e.g. "
                "overall_rating: str = Field(alias='overall')."
            )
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
                ),
                ground_truth,
            )
        try:
            prediction = self._validate_prediction(outputs)
        except ValidationError as exc:
            # Only validation failures score 0. A TypeError from inside a
            # user's own validator is a bug in their model, not a wrong
            # prediction, so it propagates instead of being scored.
            return self._zero_feedback(exc, ground_truth)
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
        prediction is then run through the same conversion
        ``EvalSpec.evaluate`` itself uses, so the two cannot differ on
        what is valid: since #810 ``evaluate`` compares a
        ``StructuredModel`` directly instead of dumping it and reading
        it back, so a dump-and-read-back check here rejected
        predictions ``evaluate`` scores -- aliased ``StructuredModel``s,
        required ``exclude=True`` fields, custom serializers -- and
        they scored 0 (review on PR #822). Re-validating against the
        source class from a dump would likewise break aliased plain
        models, run a non-idempotent ``mode="before"`` validator
        twice, and trip ``extra="forbid"`` on a ``@computed_field``.
        """
        if isinstance(outputs, BaseModel):
            prediction = outputs
        else:
            prediction = self._spec.source_cls.model_validate(outputs)
        self._spec._to_eval_model(prediction)
        return prediction

    def _zero_feedback(self, exc: Exception, ground_truth: Any) -> List[Feedback]:
        """0.0 for every field and derived metric, error attached.

        The field set must match what a valid row reports, or the
        missing field's mean averages only the rows that scored --
        the inflation scoring 0 exists to prevent, one field wide.
        So the fields come from the eval model -- the fields
        ``field_scores`` can report -- except its internal
        ``extra_fields``. That keeps a ``StructuredModel`` field
        declared ``exclude=True`` (graded on valid rows) in the zero
        feedback, and keeps a plain model's ``exclude=True`` field
        (left out of evaluation since #810) out of both. Decision
        fields (Choice/Score/Noul) are reported only when the ground
        truth asked them -- a ``None`` or absent ground truth value
        means not asked, and a valid row omits the field. The ground
        truth is first built the way ``evaluate()`` builds it, so an
        aliased decision field keyed by alias in a dict ground truth
        still reads as asked (review on PR #822).
        """
        try:
            ground_truth = self._spec._coerce(ground_truth)
        except (ValidationError, TypeError):
            pass  # both invalid: the row scores 0 either way
        summary = f"prediction failed validation: {exc}"
        decisions = decision_fields(self._spec.source_cls)
        feedback = [
            Feedback(name=f"{self.name}/{field}", value=0.0)
            for field in self._spec.eval_model.model_fields
            if field != "extra_fields"
            and not (
                field in decisions
                and self._ground_truth_value(ground_truth, field) is None
            )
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

    @staticmethod
    def _ground_truth_value(ground_truth: Any, field: str) -> Any:
        """One field of the ground truth, dict or model instance.

        Anything else (a malformed ground truth on a both-invalid row)
        reads as absent; that row scores 0 either way.
        """
        if isinstance(ground_truth, dict):
            return ground_truth.get(field)
        return getattr(ground_truth, field, None)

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
