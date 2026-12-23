"""Public zero-config evaluation surface.

The dead-simple entry point for evaluating structured output from a Strands
agent (or any pydantic-producing system):

    >>> import stickler
    >>> pred = agent.structured_output(Invoice, "Extract the invoice: ...")
    >>> result = stickler.evaluate(ground_truth, pred)
    >>> print(result.f1, result.recall, result.field_scores)

No ``StructuredModel`` subclass, no JSON schema, no ``x-aws-stickler-*``
annotations. Both arguments are ordinary pydantic instances; the comparison
config is inferred from their class (see :mod:`.inference`).

For a batch loop, compile once with :func:`eval_for` and reuse the returned
:class:`EvalSpec`.
"""

from __future__ import annotations

import copy
from functools import cached_property
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    FrozenSet,
    List,
    Literal,
    Optional,
    Type,
    Union,
)

from pydantic import BaseModel, ConfigDict, PrivateAttr

from ..results import (
    Counts,
    FieldComparison,
    FieldResult,
    _ByPath,
    build_field_comparisons,
    build_fields,
    render,
)
from ..structured_object_evaluator.models.null_helper import NullHelper
from ..structured_object_evaluator.models.structured_list_comparator import (
    StructuredListComparator,
)
from ..structured_object_evaluator.models.structured_model import (
    StructuredModel,
    _annotation_is_list,
)
from ..structured_object_evaluator.models.threshold_helper import ThresholdHelper
from ..utils.optional_annotation import unwrap_optional
from .builder import (
    _field_kind,
    _list_element,
    _runtime_match_threshold,
    is_left_out,
    mirrored_model,
    specs_for,
    structured_model_for,
)

#: Object-level match threshold applied when neither the caller nor the model
#: declares one. ``None`` is the "caller said nothing" sentinel on the public
#: entry points, which lets a ``StructuredModel``'s own declaration win.
DEFAULT_MATCH_THRESHOLD = 0.7

#: The keys that hold the compared values, in a ``non_matches`` record and in a
#: ``field_comparisons`` row.
_REPORTED_VALUES = frozenset(
    {"ground_truth_value", "prediction_value", "expected_value", "actual_value"}
)


class EvalResult(_ByPath, BaseModel):
    """The result of evaluating one document.

    Every attribute is always present, whatever the data holds. ``print(result)``
    shows the verdict, what failed and every field. ``result["billing.city"]`` is
    short for ``result.fields["billing.city"]``.

    ``model_dump_json()`` saves it and ``EvalResult.model_validate_json()`` loads it
    back. A loaded result has every field listed here, but ``raw``,
    ``confusion_matrix``, ``non_matches`` and ``explain()`` need the original
    comparison and raise ``AttributeError``.

    Two results are equal only when they are the same object. Compare
    ``model_dump()`` to compare contents.
    """

    model_config = ConfigDict(use_attribute_docstrings=True)

    schema_version: Literal[1] = 1
    """Version of this shape. Changes only when a field is removed or changes
    meaning."""
    doc_id: Optional[Union[str, int]] = None
    """The id passed to ``evaluate()``, if any."""
    overall_score: Optional[float]
    """Weighted mean of ``field_scores``, from 0.0 to 1.0, or ``None`` when no field was scored."""
    match_threshold: float
    """The ``overall_score`` at or above which the document matches."""
    matched: bool
    """Whether ``overall_score`` meets ``match_threshold`` (``False`` when ``overall_score`` is ``None``). Not a promise about every
    field: check ``failures`` for that."""
    precision: Optional[float] = 0.0
    """``tp / (tp + fp)`` over ``overall``, or ``None`` when ``overall_score`` is ``None``."""
    recall: Optional[float] = 0.0
    """``tp / (tp + fn)`` over ``overall``, or ``None`` when ``overall_score`` is ``None``. A wrong value does not lower it, only a
    missing one does."""
    f1: Optional[float] = 0.0
    """Harmonic mean of ``precision`` and ``recall``, or ``None`` when ``overall_score`` is ``None``."""
    accuracy: Optional[float] = 0.0
    """``(tp + tn) / (tp + tn + fp + fn)`` over ``overall``, or ``None`` when ``overall_score`` is ``None``."""
    field_scores: Dict[str, float] = {}
    """Top-level field name to its score after the threshold. Leaves out a decision
    question that was not asked."""
    overall: Counts = Counts()
    """Counts over the top-level fields, where a list counts its items. Also counts
    one ``fa`` for each predicted key the model does not declare."""
    aggregate: Counts = Counts()
    """Counts over the individual values at every depth. Inside a list, covers matched
    items only."""
    fields: Dict[str, FieldResult] = {}
    """Dotted path to that field's result. Holds every path the model declares, even
    when this document has no data there, plus any path found only in the data."""
    field_comparisons: List[FieldComparison] = []
    """Each expected value next to the value it was compared with. A nested object or
    list inside a list item is one row, not one per value."""

    _raw: Optional[Dict[str, Any]] = PrivateAttr(None)
    _confusion_matrix: Dict[str, Any] = PrivateAttr(default_factory=dict)
    _spec: Any = PrivateAttr(None)
    # Kept only to compute `non_matches` lazily; see that property.
    _ground_truth: Any = PrivateAttr(None)
    _prediction: Any = PrivateAttr(None)
    _non_matches: Optional[List[Dict[str, Any]]] = PrivateAttr(None)

    def __init__(
        self,
        raw: Optional[Dict[str, Any]] = None,
        spec: Optional["EvalSpec"] = None,
        *,
        ground_truth: Any = None,
        prediction: Any = None,
        **data: Any,
    ):
        """Build from a ``compare_with()`` dict and its spec, or from saved fields.

        ``evaluate()`` and ``model_validate_json()`` call this for you.
        """
        if raw is None:
            super().__init__(**data)
            return
        cm = raw.get("confusion_matrix", {}) or {}
        derived = (cm.get("overall", {}) or {}).get("derived", {}) or {}
        overall_score = raw.get("overall_score", 0.0)
        comparisons = build_field_comparisons(
            data.pop("field_comparisons", None) or raw.get("field_comparisons", [])
        )
        super().__init__(
            overall_score=overall_score,
            match_threshold=spec._match_threshold,
            # The model-level verdict, defined on the score beside it so the two
            # cannot disagree (#287). The test is the one list pairing uses for the
            # same threshold (#417).
            matched=bool(
                overall_score is not None
                and ThresholdHelper.is_above_threshold(
                    overall_score, spec._match_threshold
                )
            ),
            precision=(
                derived.get("cm_precision", 0.0) if overall_score is not None else None
            ),
            recall=(
                derived.get("cm_recall", 0.0) if overall_score is not None else None
            ),
            f1=derived.get("cm_f1", 0.0) if overall_score is not None else None,
            accuracy=(
                derived.get("cm_accuracy", 0.0) if overall_score is not None else None
            ),
            field_scores=raw.get("field_scores", {}),
            overall=Counts._of(cm.get("overall")),
            aggregate=Counts._of(cm.get("aggregate")),
            fields=build_fields(
                spec._schema_fields, raw, comparisons, spec._decision_fields
            ),
            field_comparisons=comparisons,
            **data,
        )
        self._raw = raw
        self._confusion_matrix = cm
        self._spec = spec
        self._ground_truth = ground_truth
        self._prediction = prediction

    # Identity, as before this was a Pydantic model, so results stay hashable.
    __eq__ = object.__eq__
    __hash__ = object.__hash__

    def _require_comparison(self, name: str) -> None:
        if self._raw is None:
            raise AttributeError(
                f"{name} is not saved with a result, so one loaded from JSON does "
                "not have it. Use fields, failures or field_comparisons, or "
                "evaluate the pair again."
            )

    @property
    def raw(self) -> Dict[str, Any]:
        """The dict from ``compare_with(include_confusion_matrix=True)``."""
        self._require_comparison("raw")
        return self._raw

    @raw.setter
    def raw(self, value: Dict[str, Any]) -> None:
        self._raw = value

    @property
    def confusion_matrix(self) -> Dict[str, Any]:
        """``raw["confusion_matrix"]``. ``overall``, ``aggregate`` and ``fields`` hold
        the same numbers, typed."""
        self._require_comparison("confusion_matrix")
        return self._confusion_matrix

    @confusion_matrix.setter
    def confusion_matrix(self, value: Dict[str, Any]) -> None:
        self._confusion_matrix = value

    @property
    def failures(self) -> List[FieldComparison]:
        """The ``field_comparisons`` that did not match.

        Does not list predicted keys the model does not declare (``overall.fa``
        counts them), or a wrong value inside a nested object that still matched as
        a whole within a list item (``non_matches`` lists it).
        """
        return [row for row in self.field_comparisons if not row.match]

    if TYPE_CHECKING:

        def __getitem__(self, path: str) -> FieldResult: ...

    @property
    def non_matches(self) -> List[Dict[str, Any]]:
        """The per-field failure records, computed on first access.

        Not requested during ``evaluate()``. ``document_non_matches=True`` costs
        roughly 2x on a 40-item document, flat whether one field fails or all of
        them, and the callers who want these records are printing a report rather
        than scoring a corpus. Computed here instead, once, and cached.

        Returns an empty list when the pair cannot be recompared (an
        ``EvalResult`` built directly from a raw dict, as some tests do), falling
        back to whatever the raw dict already carries.
        """
        self._require_comparison("non_matches")
        if self._non_matches is not None:
            return self._non_matches

        carried = self.raw.get("non_matches")
        if carried is not None:
            self._non_matches = list(carried)
        elif self._ground_truth is None or self._prediction is None:
            self._non_matches = []
        else:
            detailed = self._ground_truth.compare_with(
                self._prediction,
                include_confusion_matrix=True,
                document_non_matches=True,
            )
            self._non_matches = _reportable(detailed.get("non_matches") or [])
        return self._non_matches

    def explain(self) -> Dict[str, Dict[str, Any]]:
        """Per-field config + provenance, joined with THIS pair's scores.

        Extends :meth:`EvalSpec.explain` with what actually happened for this
        comparison: ``score`` (post-threshold), ``raw_similarity`` (before
        clipping, when the engine reports it), and a human-readable
        ``verdict`` such as ``"raw 0.56 < threshold 0.85 -> clipped to 0.0"``
        so a 0.0 is distinguishable between a near-miss and a total mismatch.
        """
        self._require_comparison("explain()")
        out = self._spec.explain()
        cm_fields = (self.raw.get("confusion_matrix") or {}).get("fields", {}) or {}
        for name, entry in out.items():
            if "." in name:  # per-pair detail is top-level only
                continue
            if name in self.field_scores:
                entry["score"] = self.field_scores[name]
            detail = cm_fields.get(name)
            if isinstance(detail, dict) and "raw_similarity_score" in detail:
                raw_sim = detail["raw_similarity_score"]
                entry["raw_similarity"] = raw_sim
                score = entry.get("score")
                threshold = entry.get("threshold")
                if self._is_list_of_models(name):
                    if score == 0.0 and raw_sim:
                        cause = self._model_list_zero_cause(name, detail)
                        if cause:
                            entry["verdict"] = (
                                f"{cause} -> clipped to 0.0 (raw {raw_sim:.2f} "
                                "is their coverage-scaled mean, unclipped)"
                            )
                elif (
                    score == 0.0
                    and raw_sim
                    and threshold is not None
                    and ThresholdHelper.is_below_threshold(raw_sim, threshold)
                ):
                    if self._is_list_field(name):
                        entry["verdict"] = (
                            f"each paired element < threshold {threshold} -> "
                            f"clipped to 0.0 (raw {raw_sim:.2f} is their "
                            "coverage-scaled mean)"
                        )
                    else:
                        entry["verdict"] = (
                            f"raw {raw_sim:.2f} < threshold {threshold} -> clipped to 0.0"
                        )
        return out

    def _is_list_field(self, name: str) -> bool:
        # A list's raw is a coverage-scaled mean, not one comparator score, so
        # comparing it to the per-element threshold misreads it.
        info = self._spec.eval_model.model_fields.get(name)
        return info is not None and _annotation_is_list(info.annotation)

    def _is_list_of_models(self, name: str) -> bool:
        # This field's threshold clips nothing in a List[StructuredModel]; see
        # `_model_list_zero_cause` for what does.
        info = self._spec.eval_model.model_fields.get(name)
        return info is not None and bool(
            StructuredModel._is_list_of_structured_model_type(info.annotation)
        )

    def _model_list_zero_cause(
        self, name: str, detail: Dict[str, Any]
    ) -> Optional[str]:
        """Which thresholds made every pair of a list of models score 0.0.

        An item's fields are clipped at their own thresholds, then the list
        clips an item scoring below 0.01. With ``clip_under_threshold`` set on
        the list, it also clips an item below its class's ``match_threshold``.
        """
        if self._ground_truth is None:
            return None
        item = NullHelper.first_present(getattr(self._ground_truth, name))
        causes = []
        rejected = detail["overall"]["fd"]
        clips = StructuredListComparator(self._ground_truth)._list_clip(name)
        if clips and rejected:
            causes.append(f"< match_threshold {type(item).match_threshold}")
        if not clips or detail["overall"]["tp"]:
            causes.append("scored < 0.01 after its fields' own thresholds")
        return f"each paired item {' or '.join(causes)}"

    def __repr__(self) -> str:  # pragma: no cover - display only
        def format_score(score: Optional[float]) -> str:
            return f"{score:.3f}" if score is not None else "None"

        return (
            f"EvalResult(overall_score={format_score(self.overall_score)}, "
            f"precision={format_score(self.precision)}, "
            f"recall={format_score(self.recall)}, "
            f"f1={format_score(self.f1)}, matched={self.matched})"
        )

    def __str__(self) -> str:
        return render(self)


class EvalSpec:
    """A compiled, reusable evaluator for one pydantic class.

    Build once with :func:`eval_for`, then call :meth:`evaluate` per pair. The
    inferred shadow ``StructuredModel`` is cached, so this is the efficient path
    for evaluating a dataset.
    """

    def __init__(
        self,
        source_cls: Type[BaseModel],
        eval_model: Type,
        *,
        weight_hints: bool,
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    ):
        self.source_cls = source_cls
        self.eval_model = eval_model
        self._weight_hints = weight_hints
        self._match_threshold = match_threshold

    @cached_property
    def _schema_fields(self) -> Dict[str, Dict[str, Any]]:
        """The declared half of each ``FieldResult``, computed once per spec."""
        kinds = {"model": "object", "model_list": "list", "primitive_list": "list"}
        out: Dict[str, Dict[str, Any]] = {}
        classes: Dict[str, Any] = {"": self.source_cls}
        for path, entry in self.explain().items():
            parent, _, name = path.rpartition(".")
            annotation, _ = unwrap_optional(
                classes[parent].model_fields[name].annotation
            )
            kind = _field_kind(annotation)
            if kind == "model":
                classes[path] = annotation
            elif kind == "model_list":
                classes[path], _ = unwrap_optional(_list_element(annotation))
            out[path] = {
                "kind": kinds.get(kind, "value"),
                "comparator": entry["comparator"],
                "threshold": float(entry["threshold"]),
                "weight": float(entry["weight"]),
            }
        return out

    @cached_property
    def _decision_fields(self) -> FrozenSet[str]:
        from ..decisions.primitives import decision_paths

        return frozenset(p.replace("[]", "") for p in decision_paths(self.eval_model))

    def evaluate(
        self,
        ground_truth: Union[BaseModel, Dict[str, Any]],
        prediction: Union[BaseModel, Dict[str, Any]],
        *,
        doc_id: Optional[Union[str, int]] = None,
    ) -> EvalResult:
        """Score a single ground-truth / prediction pair.

        Accepts instances of the source class or plain dicts (e.g. rows loaded
        from a JSON dataset); dicts are validated into the source class first,
        so type coercion and error messages come from the user's own model.
        ``doc_id`` is kept on the result to identify it.
        """
        gt = self._to_eval_model(self._coerce(ground_truth))
        pred = self._to_eval_model(self._coerce(prediction))
        raw = gt.compare_with(
            pred,
            include_confusion_matrix=True,
            add_derived_metrics=True,
            document_field_comparisons=True,
        )
        # Typed on the result; `raw` keeps the keys it has always had.
        rows = _reportable(raw.pop("field_comparisons", []))
        if "prediction_raw" not in raw:  # a StructuredModel compared directly
            raw["prediction_raw"] = pred.model_dump(mode="json")
        # `gt`/`pred` are retained so `EvalResult.non_matches` can be computed on
        # demand. Passing `document_non_matches=True` here instead would put the
        # cost on every caller: measured on a 40-item document it is ~25ms ->
        # ~50ms, flat regardless of how many fields actually fail, and almost
        # nobody printing a report is in that hot path.
        return EvalResult(
            raw,
            self,
            ground_truth=gt,
            prediction=pred,
            doc_id=doc_id,
            field_comparisons=rows,
        )

    def _to_eval_model(self, instance: BaseModel) -> StructuredModel:
        """The instance to compare: a copy of a ``StructuredModel``, else its shadow."""
        cls = self.eval_model
        if type(instance) is cls:
            return _as_declared(instance, cls)
        dumped = _dump(instance)
        if isinstance(instance, cls):
            declared = _as_declared(instance, cls)
            # What only the subclass declares counts as an extra field.
            declared.__pydantic_extra__ = {
                name: v for name, v in dumped.items() if name not in cls.model_fields
            }
            return declared
        model = cls.from_json(
            _keep_structured_models(instance, dumped, self.source_cls)
        )
        # Reported as `prediction_raw`, which stays plain JSON.
        object.__setattr__(model, "__stickler_raw_json__", dumped)
        return model

    def _coerce(self, value: Union[BaseModel, Dict[str, Any]]) -> BaseModel:
        if isinstance(value, BaseModel):
            return value
        if isinstance(value, dict):
            return self.source_cls.model_validate(value)
        raise TypeError(
            f"expected a {self.source_cls.__name__} instance or a dict, "
            f"got {type(value).__name__}"
        )

    def explain(self) -> Dict[str, Dict[str, Any]]:
        """Return each field's configuration, keyed by its path.

        Each entry holds ``comparator``, ``threshold``, ``weight``,
        ``clip_under_threshold``, ``required_match``, ``source`` and ``why``.

        Makes every choice auditable. ``why`` is the ordered provenance trail;
        ``source`` is a coarse label (``type`` / ``name-token`` / ``degrade``,
        or ``explicit`` for a passthrough ``StructuredModel``).
        """
        out: Dict[str, Dict[str, Any]] = {}
        for name, spec in specs_for(
            self.source_cls,
            weight_hints=self._weight_hints,
            match_threshold=self._match_threshold,
            _check_buildable=False,
        ).items():
            out[name] = {
                "comparator": spec.comparator_name,
                "threshold": spec.threshold,
                "weight": spec.weight,
                "clip_under_threshold": spec.clip_under_threshold,
                "required_match": spec.required_match,
                "source": spec.source,
                "why": spec.provenance,
            }
        return out


def eval_for(
    cls: Type[BaseModel],
    *,
    weight_hints: bool = False,
    match_threshold: Optional[float] = None,
) -> EvalSpec:
    """Compile a reusable :class:`EvalSpec` for a pydantic class.

    Args:
        cls: The pydantic ``BaseModel`` subclass to evaluate instances of. A
            ``StructuredModel`` subclass is used AS CONFIGURED: its explicit
            comparators/thresholds are respected and nothing is inferred. A
            ``RootModel`` raises ``TypeError``, as this class, a field, or a
            list element: its value has no field name to score it under.
        weight_hints: Apply name-token weight heuristics (default off, so
            weights stay uniform and precision/recall are not skewed by guessed
            business-criticality). Ignored for ``StructuredModel`` classes.
        match_threshold: The similarity score at or above which an OBJECT
            counts as a match. It drives ``EvalResult.matched``. For a plain
            pydantic class it also decides TP vs FD for each ``List[Model]``
            and ``List[dict]`` element at every nesting level, and sets the
            field threshold of nested plain-model and ``dict`` fields; a
            primitive list keeps its inferred threshold.
            ``EvalSpec.explain()`` shows the resolved values. On a
            ``StructuredModel`` class this value drives only ``matched``:
            list pairing and field thresholds keep their class values. It
            does NOT change per-field similarity scores or ``overall_score``.

            Left unset, a ``StructuredModel`` subclass's own declared
            ``match_threshold`` wins, so the AS CONFIGURED promise above holds
            for this knob too; any other class gets
            ``DEFAULT_MATCH_THRESHOLD``. Passing a value overrides both for
            ``matched``.
    """
    if isinstance(cls, type) and issubclass(cls, StructuredModel):
        # Explicit configuration wins: never re-infer over a model the user
        # already tuned. weight_hints has nothing to apply to here.
        #
        # `match_threshold` is a ClassVar on StructuredModel defaulting to
        # DEFAULT_MATCH_THRESHOLD, so reading it needs no hasattr guard and an
        # undeclared subclass lands on the same default a plain BaseModel gets.
        resolved = cls.match_threshold if match_threshold is None else match_threshold
        return EvalSpec(cls, cls, weight_hints=False, match_threshold=resolved)
    resolved = DEFAULT_MATCH_THRESHOLD if match_threshold is None else match_threshold
    eval_model = structured_model_for(
        cls,
        weight_hints=weight_hints,
        match_threshold=resolved,
        leave_out_excluded=True,
    )
    # Checked by the builder above, so this only converts: `matched` and
    # `explain()` then read the float the model was built with, not the
    # `Decimal` or numpy number the caller passed.
    return EvalSpec(
        cls,
        eval_model,
        weight_hints=weight_hints,
        match_threshold=_runtime_match_threshold(resolved),
    )


def evaluate(
    ground_truth: BaseModel,
    prediction: BaseModel,
    *,
    weight_hints: bool = False,
    match_threshold: Optional[float] = None,
    doc_id: Optional[Union[str, int]] = None,
) -> EvalResult:
    """Evaluate a prediction against ground truth with zero configuration.

    ``ground_truth`` and ``prediction`` must be pydantic instances of the same
    class (or a compatible superset, so extra/missing fields are tolerated). The
    comparison config is inferred from their class. A plain model's
    ``Field(exclude=True)`` is left out of the evaluation; aliases have no effect.

    Args:
        ground_truth: The reference instance.
        prediction: The instance to score (e.g. a Strands ``response_model``).
        weight_hints: Enable name-token weight heuristics (default off).
        match_threshold: The similarity score at or above which an object
            counts as a match (drives ``EvalResult.matched`` and, for a plain
            pydantic class, ``List[Model]`` and ``List[dict]`` element TP/FD
            classification and the field threshold of nested plain-model and
            ``dict`` fields; on a
            ``StructuredModel`` class it drives only ``matched``; does not
            change similarity scores). Left unset, a ``StructuredModel``'s own
            declaration wins; see :func:`eval_for`.
        doc_id: Kept on the result to identify it.

    Returns:
        An :class:`EvalResult`. ``print()`` it for a report.
    """
    cls = _shared_class(ground_truth, prediction)
    spec = eval_for(
        cls,
        weight_hints=weight_hints,
        match_threshold=match_threshold,
    )
    return spec.evaluate(ground_truth, prediction, doc_id=doc_id)


def _dump(instance: BaseModel) -> Dict[str, Any]:
    """Normalize a pydantic instance to its JSON wire form.

    ``mode="json"`` is required: it turns ``date``/``datetime`` into ISO
    strings and enums into their values, matching the wire types the inferred
    comparators expect. The keys are field names, because a shadow declares no
    aliases.
    """
    return instance.model_dump(mode="json", by_alias=False)


def _keep_structured_models(value: Any, dumped: Any, cls: Type[BaseModel]) -> Any:
    """``dumped`` with each ``StructuredModel`` in ``value`` as a copy of it.

    A dump follows serialization settings, which are not part of how a
    ``StructuredModel`` is compared. ``cls`` is the class the enclosing field
    declares. Only the fields the shadow gives a ``StructuredModel`` type are
    followed.
    """
    if isinstance(value, list) and isinstance(dumped, list):
        if len(value) != len(dumped):  # a custom serializer
            return dumped
        return [_keep_structured_models(v, d, cls) for v, d in zip(value, dumped)]
    if not isinstance(value, BaseModel) or not isinstance(dumped, dict):
        return dumped
    if issubclass(cls, StructuredModel):
        return _as_declared(value, cls) if isinstance(value, cls) else dumped
    kept = dict(dumped)
    for name, field in cls.model_fields.items():
        child = mirrored_model(field.annotation)
        if child is not None and name in dumped:
            kept[name] = _keep_structured_models(
                getattr(value, name), dumped[name], child
            )
    return kept


def _as_declared(value: StructuredModel, cls: Type[StructuredModel]) -> StructuredModel:
    """A copy of ``value`` as an instance of ``cls``, the class it is compared as.

    A copy, because ``EvalResult.non_matches`` is computed when first read, and
    must not see what the caller did to ``value`` after ``evaluate()``. A field
    that only a subclass declares is dropped. Nothing is dumped and read back, so
    aliases cannot blank a value.
    """
    value = _copied(value, {})
    if type(value) is cls:
        return value
    declared = cls.model_construct(
        _fields_set=value.model_fields_set & cls.model_fields.keys()
    )
    for name in cls.model_fields:
        declared.__dict__[name] = getattr(value, name)
    declared.__pydantic_extra__ = dict(value.__pydantic_extra__ or {})
    return declared


def _copied(value: Any, seen: Dict[int, Any]) -> Any:
    """A copy of ``value`` that shares only what cannot be copied.

    ``model_copy(deep=True)`` raises on a model that holds a lock, a client or a
    generator, in a private attribute or in a field. Private attributes are not
    compared, so they are shared, and so is a field value ``deepcopy`` refuses.
    A reference back to a value that is still being copied, such as a line's link
    to its order, becomes ``None``: comparing a cycle would never end. ``seen``
    maps ``id()`` to the finished copy, or to ``None`` until it is finished.
    """
    if id(value) in seen:
        return seen[id(value)]
    if isinstance(value, BaseModel):
        seen[id(value)] = None
        copied = value.model_copy()
        for name, item in value.__dict__.items():
            copied.__dict__[name] = _copied(item, seen)
        if value.__pydantic_extra__:
            copied.__pydantic_extra__ = {
                name: _copied(item, seen)
                for name, item in value.__pydantic_extra__.items()
            }
        seen[id(value)] = copied
        return copied
    if type(value) is list:
        seen[id(value)] = None
        copied = seen[id(value)] = [_copied(item, seen) for item in value]
        return copied
    if type(value) is dict:
        seen[id(value)] = None
        copied = seen[id(value)] = {
            key: _copied(item, seen) for key, item in value.items()
        }
        return copied
    if type(value) is tuple:
        return tuple(_copied(item, seen) for item in value)
    try:
        return copy.deepcopy(value)
    except Exception:  # whatever the value's own copy hooks raise
        return value


def _reportable(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``records`` with excluded fields removed from the compared values."""
    return [
        {
            key: _hide_excluded(value) if key in _REPORTED_VALUES else value
            for key, value in record.items()
        }
        for record in records
    ]


def _hide_excluded(value: Any) -> Any:
    """``value`` with the excluded fields of its plain models removed.

    They are not scored, so a report does not show them. The caller's own
    instance is left as it is.
    """
    if isinstance(value, dict):
        return {key: _hide_excluded(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_hide_excluded(item) for item in value)
    if not isinstance(value, BaseModel):
        return value
    keeps_all = isinstance(value, StructuredModel)
    fields = type(value).model_fields
    shown = value.model_copy()
    for name, item in value.__dict__.items():
        if not keeps_all and name in fields and is_left_out(fields[name], item):
            del shown.__dict__[name]
        else:
            shown.__dict__[name] = _hide_excluded(item)
    return shown


def _shared_class(gt: BaseModel, pred: BaseModel) -> Type[BaseModel]:
    """Pick the class to infer from; require gt/pred to be related."""
    gt_cls, pred_cls = type(gt), type(pred)
    if gt_cls is pred_cls:
        return gt_cls
    if issubclass(pred_cls, gt_cls):
        return gt_cls
    if issubclass(gt_cls, pred_cls):
        return pred_cls
    raise TypeError(
        f"ground_truth ({gt_cls.__name__}) and prediction ({pred_cls.__name__}) "
        f"must be instances of the same (or a related) pydantic model."
    )
