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

from pydantic import BaseModel, PrivateAttr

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
        name: Scorer name MLflow shows for this scorer. The per-field
            ``Feedback`` names are always ``stickler/<field>`` regardless.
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
    (``stickler/<field>``), plus ``stickler/overall``,
    ``stickler/precision``, ``stickler/recall`` and ``stickler/f1``. The
    overall feedback carries the confusion-matrix rollup as JSON in its
    ``confusion_matrix`` metadata. No pass/fail ``matched`` feedback is
    emitted: an empty prediction can clear the match threshold on a
    sparse schema while recall is 0.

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
        result = self._spec.evaluate(ground_truth, outputs)
        feedback = [
            Feedback(name=f"stickler/{field}", value=score)
            for field, score in result.field_scores.items()
        ]
        feedback.append(
            Feedback(
                name="stickler/overall",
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
        feedback.append(Feedback(name="stickler/precision", value=result.precision))
        feedback.append(Feedback(name="stickler/recall", value=result.recall))
        feedback.append(Feedback(name="stickler/f1", value=result.f1))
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
