#!/usr/bin/env python3

"""
Stateful Bulk Evaluator for StructuredModel objects.

This module provides a modern stateful bulk evaluator inspired by PyTorch Lightning's
stateful metrics and scikit-learn's incremental learning patterns. It supports
memory-efficient processing of large datasets through accumulation-based evaluation.
"""

import gc
import json
import logging
import math
import operator
import time
import weakref
from collections import Counter, defaultdict
from typing import (
    IO,
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    FrozenSet,
    List,
    Optional,
    Set,
    Tuple,
    Type,
    Union,
)

from pydantic import BaseModel

from stickler.results import (
    Counts,
    DocumentSummary,
    _rates_lines,
    build_field_metrics,
    counts_from_metrics,
    derived_metrics,
    merge_paths,
)
from stickler.structured_object_evaluator.models.confidence import (
    ConfidenceMetric,
)
from stickler.structured_object_evaluator.models.confidence.accumulator import (
    ConfidenceAccumulator,
)
from stickler.structured_object_evaluator.models.post_comparison_accumulator import (
    DocumentRejected,
    PostComparisonAccumulator,
)
from stickler.structured_object_evaluator.models.rich_value_helper import (
    RichValueHelper,
)
from stickler.structured_object_evaluator.models.structured_model import StructuredModel
from stickler.structured_object_evaluator.models.threshold_helper import ThresholdHelper
from stickler.utils.process_evaluation import ProcessEvaluation

if TYPE_CHECKING:
    from stickler.auto import EvalResult, EvalSpec

logger = logging.getLogger(__name__)

_CM_COUNT_KEYS = ("tp", "fp", "tn", "fn", "fd", "fa")

# Keys under which replacing a non-finite float with null would change replay
# semantics. Confidence strings still fail validation, and bbox strings still
# count as present but fail parsing, matching the direct update() path.
_STRINGIFIED_NON_FINITE_KEYS = frozenset(
    {
        RichValueHelper.CONFIDENCE_KEY,
        "prediction_confidences",
        "ground_truth_bboxes",
        "prediction_bboxes",
    }
)


def _replace_non_finite(value: Any) -> Any:
    """Copy ``value`` with every NaN or infinite float *value* replaced.

    A non-finite float becomes ``None``, except a value under a
    ``_STRINGIFIED_NON_FINITE_KEYS`` key, which becomes its string: ``"nan"``,
    ``"inf"`` or ``"-inf"``. For confidence and bbox maps, null would mean
    "absent" on replay while a string preserves the direct path's invalid-but-
    present value.

    Walks with an explicit stack, so depth is not limited by the recursion
    limit. Keys are left alone: ``json.dumps`` already writes a float key as a
    quoted string, so renaming keys could only merge them. A memo by ``id``
    copies a shared container once and keeps a cycle a cycle, so ``json.dumps``
    still reports it.
    """
    memo: Dict[int, Any] = {}
    pending: List[Tuple[Any, Any, bool]] = []

    def copy(item: Any, stringify_non_finite: bool) -> Any:
        if isinstance(item, float):
            if math.isfinite(item):
                return item
            return str(item) if stringify_non_finite else None
        if not isinstance(item, (dict, list, tuple)):
            return item
        if id(item) not in memo:
            memo[id(item)] = {} if isinstance(item, dict) else []
            pending.append((item, memo[id(item)], stringify_non_finite))
        return memo[id(item)]

    result = copy(value, False)
    while pending:
        source, target, stringify_non_finite = pending.pop()
        if isinstance(source, dict):
            for key, item in source.items():
                target[key] = copy(
                    item,
                    stringify_non_finite
                    or key in _STRINGIFIED_NON_FINITE_KEYS,
                )
        else:
            target.extend([copy(item, stringify_non_finite) for item in source])
    return result


def _jsonl_line(record: Dict[str, Any], default: Callable[[Any], Any] = str) -> str:
    """Serialize ``record`` as one strict-JSON line; see ``_replace_non_finite``.

    ``json.dumps`` writes NaN and infinities as bare ``NaN``/``Infinity``, which
    JS ``JSON.parse`` and other strict parsers reject (#450); a
    blank pandas cell is NaN. Finite records take the single dump.
    ``allow_nan=False`` raises ``ValueError`` only for a non-finite float or a
    cycle, and a cycle raises again from the second dump, so no message check
    is needed. ``default`` (``str`` unless the caller passes its own) keeps
    numpy scalars and similar values from crashing the writer, for parity with
    ``save_metrics()``.
    """
    try:
        return json.dumps(record, default=default, allow_nan=False)
    except ValueError:
        # After the copy, a non-finite float can only be a dict key, which
        # json.dumps writes as a quoted string, so the default allow_nan is
        # still strict JSON.
        return json.dumps(_replace_non_finite(record), default=default)


def _is_plain_model_class(cls: Any) -> bool:
    """Whether ``cls`` is a pydantic class that is not a StructuredModel."""
    return (
        isinstance(cls, type)
        and issubclass(cls, BaseModel)
        and not issubclass(cls, StructuredModel)
    )


def _join_path(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _running_version() -> str:
    # Imported here because `stickler` imports this module first.
    from stickler import __version__

    return __version__


def _plain_id(doc_id: Any) -> Union[str, int]:
    """``doc_id`` as a ``str`` or ``int``: a pandas id column holds numpy ints or NaN."""
    if isinstance(doc_id, str):
        return doc_id
    try:
        return operator.index(doc_id)
    except TypeError:
        return str(doc_id)


def _error_record(doc_id: str, exc: Exception, **extra: Any) -> Dict[str, Any]:
    return {
        "doc_id": doc_id,
        "error": str(exc),
        "error_type": type(exc).__name__,
        **extra,
    }


def _migrate_legacy_acc_states(state: Dict[str, Any]) -> Dict[str, Any]:
    """Lift pre-accumulator confidence keys into the new ``accumulators`` shape.

    Older states stored confidence pairs at the top level. New states nest
    them under ``state["accumulators"]["confidence_metrics"]``. Returns the
    new-shape acc_states dict — empty if neither form is present.

    Note: a state with a non-empty ``accumulators`` dict AND legacy
    top-level keys takes the new shape and silently drops the legacy
    keys. The supported save→load cycle never produces such mixed
    states; they only arise from manual editing.
    """
    acc_states = state.get("accumulators", {})
    if not acc_states and "keyed_confidence_pairs" in state:
        return {
            "confidence_metrics": {
                "keyed_confidence_pairs": state["keyed_confidence_pairs"],
                "confidence_fields_with": state.get("confidence_fields_with", 0),
                "confidence_fields_total": state.get("confidence_fields_total", 0),
            }
        }
    return acc_states


class _DocumentDelta:
    """What one document adds to the totals, built in full before any is added."""

    def __init__(self) -> None:
        self.overall: Dict[str, float] = defaultdict(int)
        # None when the document's comparison came without it.
        self.aggregate: Optional[Dict[str, float]] = None
        self.fields: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(int))
        self.score_sums: Dict[str, float] = defaultdict(float)
        self.score_counts: Dict[str, int] = defaultdict(int)


class BulkStructuredModelEvaluator:
    """
    Stateful bulk evaluator for StructuredModel objects.

    Inspired by PyTorch Lightning's stateful metrics and scikit-learn's incremental
    learning patterns. This evaluator accumulates evaluation state across multiple
    document processing calls, enabling memory-efficient evaluation of arbitrarily
    large datasets without loading everything into memory at once.

    Key Features:
    - Stateful accumulation (like PyTorch Lightning metrics)
    - Memory-efficient streaming processing (like scikit-learn partial_fit)
    - External control over data flow and error handling
    - Checkpointing and recovery capabilities
    - Distributed processing support via state merging
    - Uses StructuredModel.compare_with() method directly
    """

    def __init__(
        self,
        target_schema: Optional[Type[BaseModel]] = None,
        verbose: bool = False,
        document_non_matches: bool = True,
        elide_errors: bool = False,
        individual_results_jsonl: Optional[str] = None,
        confidence_metrics: Optional[List[ConfidenceMetric]] = None,
        accumulators: Optional[List[PostComparisonAccumulator]] = None,
        keep_documents: bool = False,
    ):
        """
        Initialize the stateful bulk evaluator.

        Args:
            target_schema: Optional StructuredModel class, or a plain pydantic class, whose
                comparators are then inferred as ``stickler.evaluate()`` infers them.
                Required for update() and evaluate_dataframe(). Not required when using
                update_from_comparison_result() with pre-computed results.
            verbose: Whether to print detailed progress information
            document_non_matches: Whether to document detailed non-match information
            elide_errors: If True, skip documents with errors; if False, accumulate error metrics
            individual_results_jsonl: Optional path to JSONL file for appending individual comparison results
            confidence_metrics: Optional list of ConfidenceMetric instances.
                Defaults to [AUROCMetric()]. Mutually exclusive with
                ``accumulators`` — pass metrics through ``ConfidenceAccumulator``
                instead, e.g. ``ConfidenceAccumulator(metrics=[AUROCMetric()])``.
            accumulators: Optional list of PostComparisonAccumulator instances.
                Defaults to [ConfidenceAccumulator()].
            keep_documents: Whether to keep one ``DocumentSummary`` per document on
                ``ProcessEvaluation.documents``. Off by default, because memory and
                ``get_state()`` then grow with the number of documents.

        Raises:
            ValueError: If both ``accumulators`` and ``confidence_metrics`` are set,
                or two accumulators share the same ``.name``.
        """
        if accumulators is not None and confidence_metrics is not None:
            raise ValueError(
                "Pass either `accumulators` or `confidence_metrics`, not both."
            )

        self._schema_name = target_schema.__name__ if target_schema else "unknown"
        # The class the caller's own objects belong to, when it is a plain one.
        self._source_class: Optional[Type[BaseModel]] = None
        if _is_plain_model_class(target_schema):
            self._source_class = target_schema
            # Imported here: stickler.auto imports this package.
            from stickler.auto import eval_for

            self._source_spec = eval_for(target_schema)
            target_schema = self._source_spec.eval_model
        self.target_schema = target_schema
        self.verbose = verbose
        self.document_non_matches = document_non_matches
        self.elide_errors = elide_errors
        self.individual_results_jsonl = individual_results_jsonl
        self.keep_documents = keep_documents

        # Lazy-initialized persistent JSONL handle so the per-doc write
        # path is one fwrite() rather than open()/write()/close() ×N.
        self._jsonl_handle: Optional[IO[str]] = None

        # Build accumulators list
        if accumulators is not None:
            self._accumulators = list(accumulators)
        else:
            self._accumulators = [ConfidenceAccumulator(metrics=confidence_metrics)]

        # A schema with Choice, Score or Noul fields gets the decision metrics
        # without being asked, unless the caller already supplied them.
        # Recognised by type, not name, so a user accumulator that happens to
        # be called "decision_metrics" is never read as these.
        from stickler.decisions.accumulator import DecisionAccumulator
        from stickler.decisions.primitives import has_decision_fields

        self._has_decisions = has_decision_fields(target_schema)
        if self._has_decisions and not any(
            isinstance(acc, DecisionAccumulator) for acc in self._accumulators
        ):
            self._accumulators.append(DecisionAccumulator(target_schema))
        self._decision_accumulator = next(
            (acc for acc in self._accumulators if isinstance(acc, DecisionAccumulator)),
            None,
        )

        # Names key accumulator_metrics; duplicates would silently overwrite.
        name_counts = Counter(acc.name for acc in self._accumulators)
        duplicates = sorted(name for name, count in name_counts.items() if count > 1)
        if duplicates:
            raise ValueError(f"duplicate accumulator names: {duplicates}")

        self._specs: "weakref.WeakKeyDictionary[type, Tuple[Dict[str, Dict[str, Any]], FrozenSet[str]]]" = (
            weakref.WeakKeyDictionary()
        )

        # Initialize state
        self.reset()

        if self.verbose:
            print(f"Initialized BulkStructuredModelEvaluator for {self._schema_name}")
            if self.individual_results_jsonl:
                print(
                    f"Individual results will be appended to: {self.individual_results_jsonl}"
                )

    def __getstate__(self) -> Dict[str, Any]:
        return {**self.__dict__, "_specs": None}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._specs = weakref.WeakKeyDictionary()

    def _jsonl_default(self, value: Any) -> Any:
        """Serialise non-JSON values in a JSONL record.

        ``str`` everywhere, for parity with ``save_metrics()``, except that a
        schema with decision fields writes model instances as dicts: the
        decision metrics read gold values out of whole-object rows when the
        JSONL is replayed through ``update_from_comparison_result()``.
        """
        if self._has_decisions:
            dump = getattr(value, "model_dump", None)
            if callable(dump):
                return dump()
        return str(value)

    def reset(self) -> None:
        """
        Clear all accumulated state and start fresh evaluation.

        This method resets all internal counters, metrics, and error tracking
        to initial state, enabling reuse of the same evaluator instance for
        multiple evaluation runs.
        """
        # Accumulated confusion matrix state using nested defaultdicts
        self._confusion_matrix = {
            "overall": defaultdict(int),
            "aggregate": defaultdict(int),
            "fields": defaultdict(lambda: defaultdict(int)),
        }

        self._overall_score_sum: float = 0.0
        self._overall_score_count: int = 0
        self._field_score_sums: Dict[str, float] = defaultdict(float)
        self._field_score_counts: Dict[str, int] = defaultdict(int)

        # State snapshots omit rows; loading documents makes the rows unavailable.
        self._non_matches: Optional[List[Dict[str, Any]]] = []
        # Set once a comparison result carries no `non_matches` key, so an empty
        # list no longer means that every field matched (#425)
        self._non_matches_uncollected = False

        # The release that scored each document so far: one item when they agree,
        # and None for a document whose release is unknown.
        self._scored_by: Set[Optional[str]] = set()

        # One compact row per document, built into DocumentSummary by compute():
        # the models would cost about 1.5 KB each over a run of any length.
        self._documents: List[Tuple[Any, ...]] = []

        # Error tracking
        self._errors = []

        # Per-accumulator failure counts surfaced on
        # ProcessEvaluation.accumulator_errors so silently-failing
        # accumulators show up in compute() output, not just _errors.
        self._accumulator_errors: Dict[str, int] = defaultdict(int)

        # Processing statistics
        self._specs.clear()
        self._processed_count = 0
        self._rejected_count = 0  # documents an accumulator rejected, counted nowhere
        self._start_time = time.time()

        # Reset all post-comparison accumulators
        for acc in self._accumulators:
            acc.reset()

        # Drop any open JSONL handle so a subsequent write reopens the
        # path (covers the "reset between independent runs" case).
        self.close()

        if self.verbose:
            print("Reset evaluator state")

    def _check_input(self, name: str, value: Any) -> None:
        """Raise for an input no document could be scored from.

        A caller's mistake, unlike a document that fails to compare, would
        otherwise be recorded for every document and read as a score of 0.0.
        ``None`` is a missing document, not a mistake.
        """
        if value is None or hasattr(value, "compare_with"):
            return
        if not isinstance(value, BaseModel):
            raise TypeError(
                f"{name} must be a pydantic model instance, got "
                f"{type(value).__name__}. Build one first, for example with "
                f"{self._schema_name if self.target_schema else 'YourModel'}"
                f".model_validate(data)."
            )
        if self.target_schema is None:
            raise TypeError(
                f"{name} is a plain pydantic {type(value).__name__}, which needs a "
                f"schema to be scored. Pass "
                f"BulkStructuredModelEvaluator(target_schema={type(value).__name__})."
            )

    def _check_related(self, gt_model: Any, pred_model: Any) -> None:
        """Raise unless plain inputs are of related classes, as evaluate() does.

        An unrelated class, such as a wrapper passed instead of its payload,
        would load into a schema of optional fields as a blank document. A
        ``from_pydantic()`` schema knows the class it mirrors. A hand-written one
        does not, so there a class is unrelated if it shares no field name.
        """
        inputs = [
            (name, type(value), value.model_extra or {})
            for name, value in (("gt_model", gt_model), ("pred_model", pred_model))
            if _is_plain_model_class(type(value))
        ]
        if not inputs:
            return
        source_ref = getattr(self.target_schema, "_source_ref", None)
        expected = self._source_class or (source_ref and source_ref())
        if expected is None:
            declared = self.target_schema.model_fields.keys() - {"extra_fields"}
            for name, cls, extra in inputs:
                if declared.isdisjoint([*cls.model_fields, *extra]):
                    raise TypeError(
                        f"{name} is a {cls.__name__}, which has no field in common "
                        f"with {self._schema_name}. Pass the object that holds the "
                        f"fields to compare."
                    )
            expected = inputs[0][1]
        for name, cls, _ in inputs:
            if not (issubclass(cls, expected) or issubclass(expected, cls)):
                raise TypeError(
                    f"{name} is a {cls.__name__}, which is not related to "
                    f"{expected.__name__}. Pass instances of the same (or a "
                    f"related) pydantic model."
                )

    def _to_structured(self, value: Any) -> Any:
        """Convert a plain pydantic instance to ``target_schema``.

        As ``evaluate()`` does, so the two score a document alike.
        """
        if value is None or hasattr(value, "compare_with"):
            return value
        if self._source_class is not None:
            return self._source_spec._to_eval_model(value)
        from stickler.auto.facade import _dump, _keep_structured_models

        # Written and read by field name: either class may declare aliases, and
        # a key read by the wrong one leaves its field blank.
        dumped = _dump(value)
        model = self.target_schema._from_rich_json(
            _keep_structured_models(value, dumped, type(value)),
            lambda data: self.target_schema.model_validate(
                data, by_alias=False, by_name=True
            ),
        )
        # Reported as `prediction_raw`, which stays plain JSON.
        object.__setattr__(model, "__stickler_raw_json__", dumped)
        return model

    def update(
        self,
        gt_model: BaseModel,
        pred_model: BaseModel,
        doc_id: Optional[Union[str, int]] = None,
    ) -> Optional["EvalResult"]:
        """
        Process a single document pair and accumulate the results in internal state.

        Runs compare_with() on the model pair, optionally writes the raw result
        to JSONL, then delegates accumulation to update_from_comparison_result().

        Args:
            gt_model: Ground truth instance, a StructuredModel or a plain pydantic model
            pred_model: Predicted instance, a StructuredModel or a plain pydantic model
            doc_id: Optional document identifier for error tracking

        Returns:
            The document's ``EvalResult``, as ``stickler.evaluate()`` returns it.
            ``None`` when the document raised or was rejected: see
            ``ProcessEvaluation.errors``.

        Raises:
            TypeError: If either input is not a pydantic model (or ``None``), is a
                plain one and the evaluator has no ``target_schema``, or is a plain
                one of a class unrelated to the schema or to the other input's.
        """
        self._check_input("gt_model", gt_model)
        self._check_input("pred_model", pred_model)
        self._check_related(gt_model, pred_model)
        given_doc_id = doc_id
        if doc_id is None:
            doc_id = f"doc_{self._processed_count}"
        self._scored_by.add(_running_version())

        try:
            gt_model = self._to_structured(gt_model)
            pred_model = self._to_structured(pred_model)
            comparison_result = gt_model.compare_with(
                pred_model,
                include_confusion_matrix=True,
                document_non_matches=self.document_non_matches,
                document_field_comparisons=True,
            )

            # Delegate to _accumulate_result, which handles both
            # confusion matrix accumulation and confidence extraction
            # (via prediction_raw in the comparison result).
            accepted = self._accumulate_result(comparison_result, given_doc_id)

        except Exception as e:
            self._record_document_failure(doc_id, e)
            return None

        if not accepted:
            return None
        if self.individual_results_jsonl:
            # Outside the `try` above: the document is counted by now, so a
            # failed write must not count it again (#507).
            try:
                self._write_individual_result(doc_id, comparison_result)
            except Exception as e:
                self._record_jsonl_failure(doc_id, e)
        # `raw` has the keys `evaluate()` gives it, plus the non-matches.
        raw = dict(comparison_result)
        from stickler.auto import EvalResult
        from stickler.auto.facade import _reportable

        # Without the excluded fields of a plain model, as in `evaluate()`.
        rows = _reportable(raw.pop("field_comparisons", []))
        if raw.get("non_matches"):
            raw["non_matches"] = _reportable(raw["non_matches"])

        return EvalResult(
            raw,
            self._spec_for(type(gt_model)),
            ground_truth=gt_model,
            prediction=pred_model,
            doc_id=_plain_id(doc_id),
            field_comparisons=rows,
        )

    def _write_individual_result(
        self, doc_id: Any, comparison_result: Dict[str, Any]
    ) -> None:
        """Append one counted document to the JSONL file."""
        if self._jsonl_handle is None:
            self._jsonl_handle = open(
                self.individual_results_jsonl, "a", encoding="utf-8"
            )
        # A missing value in a float id column is NaN. Written as null,
        # the report could not select it; as "nan" it matches the id
        # the report's tables show.
        jsonl_id = (
            str(doc_id)
            if isinstance(doc_id, float) and not math.isfinite(doc_id)
            else doc_id
        )
        record = {"doc_id": jsonl_id, "comparison_result": comparison_result}
        self._jsonl_handle.write(_jsonl_line(record, default=self._jsonl_default) + "\n")
        # Flush per line preserves crash-resilience: a process
        # killed mid-run still leaves a complete-line JSONL.
        self._jsonl_handle.flush()

    def _spec_for(self, cls: Type[StructuredModel]) -> "EvalSpec":
        """The compiled spec for a schema, which knows every path it declares."""
        from stickler.auto import eval_for

        spec = eval_for(cls)
        cached = self._specs.get(cls)
        if cached is None:
            self._specs[cls] = (spec._schema_fields, spec._decision_fields)
        else:
            spec.__dict__["_schema_fields"], spec.__dict__["_decision_fields"] = cached
        return spec

    def update_from_comparison_result(
        self,
        comparison_result: Dict[str, Any],
        doc_id: Optional[str] = None,
    ) -> None:
        """Accumulate a pre-computed compare_with() result into internal state.

        Accepts the dict output of ``compare_with(include_confusion_matrix=True)``
        and accumulates its confusion matrix. When ``prediction_raw`` and
        ``field_comparisons`` are present, confidence pairs are extracted too —
        producing identical confidence metrics to the ``update()`` path.

        Args:
            comparison_result: Dict from ``compare_with(include_confusion_matrix=True)``.
                Must contain ``confusion_matrix``; ``prediction_raw`` and
                ``field_comparisons`` are optional (used for confidence).
            doc_id: Optional document identifier for error tracking. An id
                given here is also the document's identity for accumulators
                that group by document; a generated one is not. A document an
                accumulator rejects in ``start_document`` (such as a repeated
                ``doc_id``) is recorded as that accumulator's error and counted
                nowhere else.
        """
        # A comparison may be saved by one release and added up by another.
        self._scored_by.add(None)
        self._accumulate_result(comparison_result, doc_id)

    def _accumulate_result(
        self, comparison_result: Dict[str, Any], doc_id: Optional[str]
    ) -> bool:
        """Accumulate one result; return False if it failed or was rejected."""
        given_doc_id = doc_id
        if doc_id is None:
            doc_id = f"doc_{self._processed_count}"

        # Re-raise (don't fold into the per-doc fail path) so a malformed
        # input surfaces directly instead of silently bumping fn.
        if "confusion_matrix" not in comparison_result:
            raise ValueError("comparison_result missing 'confusion_matrix' key")

        # Every accumulator starts the document before anything is counted, so
        # a document one of them rejects (a repeated doc_id) counts nowhere.
        # Any other hook failure skips only that accumulator.
        failed = set()
        for i, acc in enumerate(self._accumulators):
            # getattr: an accumulator written against the interface
            # without subclassing it may not define the hook.
            start = getattr(acc, "start_document", None)
            if start is None:
                continue
            try:
                start(given_doc_id)
            except DocumentRejected as rejected:
                self._record_accumulator_failure(doc_id, acc.name, rejected)
                self._rejected_count += 1
                return False
            except Exception as acc_err:
                self._record_accumulator_failure(doc_id, acc.name, acc_err)
                failed.add(i)

        # Everything that can fail runs before anything is counted, so a
        # malformed result counts only as an error (#507).
        try:
            non_matches: List[Dict[str, Any]] = []
            uncollected = False
            if self.document_non_matches:
                uncollected = "non_matches" not in comparison_result
                if not uncollected and self._non_matches is not None:
                    non_matches = [
                        {**non_match, "doc_id": doc_id}
                        for non_match in comparison_result["non_matches"]
                    ]
            delta = _DocumentDelta()
            self._accumulate_confusion_matrix(
                comparison_result["confusion_matrix"], delta
            )
            document = (
                self._summarize(comparison_result, doc_id)
                if self.keep_documents
                else None
            )
        except Exception as e:
            self._record_document_failure(doc_id, e)
            return False

        self._commit(delta)
        if non_matches:
            self._non_matches.extend(non_matches)
        self._non_matches_uncollected |= uncollected
        if "overall_score" in comparison_result and not comparison_result.get(
            "unscored"
        ):
            self._accumulate_overall_score(comparison_result["overall_score"])
        if document is not None:
            self._documents.append(document)
        self._processed_count += 1

        # Isolate per-accumulator failures so one bad accumulator can't tank the cm.
        prediction_raw = comparison_result.get("prediction_raw")
        for i, acc in enumerate(self._accumulators):
            if i in failed:
                continue
            try:
                acc.accumulate(comparison_result, prediction_raw)
            except Exception as acc_err:
                self._record_accumulator_failure(doc_id, acc.name, acc_err)

        if self.verbose and self._processed_count % 1000 == 0:
            elapsed = time.time() - self._start_time
            print(f"Processed {self._processed_count} documents ({elapsed:.2f}s)")
        return True

    def _commit(self, delta: _DocumentDelta) -> None:
        """Add one document's counts and scores to the totals."""
        for metric_name, value in delta.overall.items():
            self._confusion_matrix["overall"][metric_name] += value
        self._add_aggregate(delta.aggregate)
        for path, counts in delta.fields.items():
            totals = self._confusion_matrix["fields"][path]
            for metric_name, value in counts.items():
                totals[metric_name] += value
        for path, score in delta.score_sums.items():
            self._field_score_sums[path] += score
            self._field_score_counts[path] += delta.score_counts[path]

    def _add_aggregate(self, counts: Optional[Dict[str, float]]) -> None:
        """Add to ``aggregate``. One unknown part leaves the total unknown."""
        totals = self._confusion_matrix["aggregate"]
        if counts is None or totals is None:
            self._confusion_matrix["aggregate"] = None
            return
        for metric_name, value in counts.items():
            totals[metric_name] += value

    def _summarize(
        self, comparison_result: Dict[str, Any], doc_id: Any
    ) -> Tuple[Any, ...]:
        """``(doc_id, overall_score, matched, tp, fd, fa, fn, tn)``."""
        score = comparison_result.get("overall_score")
        score = (
            float(score)
            if not comparison_result.get("unscored") and self._is_valid_score(score)
            else None
        )
        matched = None
        if score is not None and self.target_schema is not None:
            matched = bool(
                ThresholdHelper.is_above_threshold(
                    score, self.target_schema.match_threshold
                )
            )
        c = counts_from_metrics(comparison_result["confusion_matrix"].get("overall"))
        return (_plain_id(doc_id), score, matched, c.tp, c.fd, c.fa, c.fn, c.tn)

    @property
    def _attempted_count(self) -> int:
        """Documents counted plus documents rejected: the base of the error rate."""
        return self._processed_count + self._rejected_count

    def _record_accumulator_failure(self, doc_id: str, name: str, exc: Exception) -> None:
        self._accumulator_errors[name] += 1
        if not self.elide_errors:
            self._errors.append(_error_record(doc_id, exc, accumulator=name))
        if self.verbose:
            print(f"Accumulator {name!r} failed on {doc_id}: {exc}")

    def _record_jsonl_failure(self, doc_id: Any, exc: Exception) -> None:
        """Record a counted document whose JSONL row was not written."""
        if not self.elide_errors:
            self._errors.append(
                _error_record(doc_id, exc, jsonl=str(self.individual_results_jsonl))
            )
        if self.verbose:
            print(f"Could not write the JSONL row for {doc_id}: {exc}")

    def _record_document_failure(self, doc_id: str, exc: Exception) -> None:
        error_record = _error_record(doc_id, exc)
        if not self.elide_errors:
            self._errors.append(error_record)
            self._confusion_matrix["overall"]["fn"] += 1
            self._add_aggregate({"fn": 1})

        if self.verbose:
            print(f"Error processing document {doc_id}: {str(exc)}")

    def update_batch(
        self, batch_data: List[Tuple[BaseModel, BaseModel, Optional[str]]]
    ) -> None:
        """
        Process multiple document pairs efficiently in a batch.

        This method provides efficient batch processing by calling update()
        multiple times with optional garbage collection for memory management.

        Args:
            batch_data: List of tuples containing (gt_model, pred_model, doc_id)

        Raises:
            TypeError: As :meth:`update` does, at the first pair it rejects. The
                pairs before it stay counted, and those after it are not scored.
        """
        batch_start = self._processed_count

        for gt_model, pred_model, doc_id in batch_data:
            self.update(gt_model, pred_model, doc_id)

        # Garbage collection for large batches
        if len(batch_data) >= 1000:
            gc.collect()

        if self.verbose:
            batch_size = self._processed_count - batch_start
            print(f"Processed batch of {batch_size} documents")

    def get_current_metrics(self) -> ProcessEvaluation:
        """
        Get current accumulated metrics without clearing state.

        This method allows monitoring evaluation progress by returning current
        metrics computed from accumulated state. Unlike compute(), this does
        not clear the internal state.

        Returns:
            ProcessEvaluation with current accumulated metrics
        """
        return self._build_process_evaluation()

    def compute(self) -> ProcessEvaluation:
        """
        Calculate final aggregated metrics from accumulated state.

        This method performs the final computation of all derived metrics from
        the accumulated confusion matrix state, similar to PyTorch Lightning's
        training_epoch_end pattern.

        Returns:
            ProcessEvaluation with final aggregated metrics
        """
        result = self._build_process_evaluation()

        # Flush and release the JSONL handle on the natural end-of-run
        # path so callers don't have to remember to close() explicitly.
        # Idempotent: safe to call again.
        self.close()

        if self.verbose:
            total_time = time.time() - self._start_time
            print(
                f"Final computation completed: {self._processed_count} documents in {total_time:.2f}s"
            )
            print(f"Overall accuracy: {result.metrics.get('cm_accuracy', 0.0):.3f}")

        return result

    def close(self) -> None:
        """Close the persistent JSONL handle if open. Idempotent."""
        handle = getattr(self, "_jsonl_handle", None)
        if handle is not None:
            self._jsonl_handle = None
            try:
                handle.close()
            except Exception as exc:
                # Closing should never crash the surrounding flow
                # (compute, reset, GC). Log and continue.
                logger.debug("Failed to close JSONL handle: %s", exc)

    def __del__(self) -> None:
        # GC fallback for the case where compute()/reset() were never
        # called before the evaluator went out of scope.
        try:
            self.close()
        except Exception as exc:
            logger.debug("close() raised during __del__: %s", exc)

    def _accumulate_confusion_matrix(
        self, cm_result: Dict[str, Any], delta: _DocumentDelta
    ) -> None:
        """
        Read one document's confusion matrix into ``delta``.

        This method handles the core accumulation logic, properly aggregating
        both overall metrics and field-level metrics while maintaining correct
        nested field paths.

        Args:
            cm_result: Confusion matrix result from compare_with method
            delta: What this document adds to the totals
        """
        # Accumulate overall metrics
        if "overall" in cm_result:
            for metric_name, value in cm_result["overall"].items():
                if isinstance(value, (int, float)) and metric_name in _CM_COUNT_KEYS:
                    delta.overall[metric_name] += value

        aggregate = cm_result.get("aggregate")
        if isinstance(aggregate, dict):
            delta.aggregate = {
                metric_name: value
                for metric_name, value in aggregate.items()
                if isinstance(value, (int, float)) and metric_name in _CM_COUNT_KEYS
            }

        # Accumulate field-level metrics with proper path handling
        if "fields" in cm_result:
            self._accumulate_field_metrics(cm_result["fields"], "", delta)

    def _accumulate_field_metrics(
        self, fields_dict: Dict[str, Any], path_prefix: str, delta: _DocumentDelta
    ) -> None:
        """Recursively accumulate field-level CM counts and threshold_applied_score.

        Walks ``fields``, which holds both object subtrees and the element
        fields of a list of StructuredModel, so CM counts are recorded at
        every node compare_with emits. Score sums (for ``mean_score``) are
        recorded only where a node carries a finite
        ``threshold_applied_score``. Inside a list element, only the
        element's own StructuredModel and list-of-StructuredModel fields
        (``items.addr``, ``items.parts``) carry one, the mean over the
        document's matched element pairs. Every other path inside an element (leaves,
        primitive lists, ``items.addr.geo``) carries CM counts only, so it
        gets no ``mean_score`` (see #249). An element pair below the match
        threshold emits no element fields, so every path inside an element
        counts matched pairs only.
        ``nested_fields`` is also walked, but compare_with no longer emits it.
        """
        for field_name, field_data in fields_dict.items():
            if not isinstance(field_data, dict):
                continue
            current_path = _join_path(path_prefix, field_name)

            self._accumulate_single_field_metrics(current_path, field_data, delta)

            if isinstance(field_data.get("overall"), dict):
                self._accumulate_single_field_metrics(
                    current_path, field_data["overall"], delta
                )

            if "threshold_applied_score" in field_data:
                score = field_data["threshold_applied_score"]
                if self._is_valid_score(score):
                    delta.score_sums[current_path] += float(score)
                    delta.score_counts[current_path] += 1
                else:
                    logger.debug(
                        "Skipping non-finite threshold_applied_score=%r at %s",
                        score,
                        current_path,
                    )

            if isinstance(field_data.get("fields"), dict):
                self._accumulate_field_metrics(field_data["fields"], current_path, delta)
            if isinstance(field_data.get("nested_fields"), dict):
                self._accumulate_field_metrics(
                    field_data["nested_fields"], current_path, delta
                )

    def _accumulate_single_field_metrics(
        self, field_path: str, metrics: Dict[str, Any], delta: _DocumentDelta
    ) -> None:
        """
        Accumulate the confusion counts in ``metrics``, ignoring its other keys.

        Args:
            field_path: Dotted path to the field (e.g., 'transactions.date')
            metrics: Node to read counts from; no entry is created if it has none
            delta: What this document adds to the totals
        """
        for metric_name, value in metrics.items():
            if metric_name in _CM_COUNT_KEYS and isinstance(value, (int, float)):
                delta.fields[field_path][metric_name] += value

    @staticmethod
    def _is_valid_score(value: Any) -> bool:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )

    def _accumulate_overall_score(self, overall_score: Any) -> None:
        if self._is_valid_score(overall_score):
            self._overall_score_sum += float(overall_score)
            self._overall_score_count += 1
        else:
            logger.debug(
                "Skipping non-finite overall_score=%r from weighted aggregate",
                overall_score,
            )

    def _calculate_derived_metrics(
        self, cm_dict: Dict[str, Union[int, float]]
    ) -> Dict[str, float]:
        """
        Calculate derived confusion matrix metrics (precision, recall, f1, accuracy).

        Args:
            cm_dict: Dictionary with basic confusion matrix counts

        Returns:
            Dictionary with derived metrics
        """
        return derived_metrics(
            tp=cm_dict.get("tp", 0),
            fp=cm_dict.get("fp", 0),
            fn=cm_dict.get("fn", 0),
            tn=cm_dict.get("tn", 0),
        )

    def _build_process_evaluation(self) -> ProcessEvaluation:
        """
        Build ProcessEvaluation from current accumulated state.

        Returns:
            ProcessEvaluation with computed metrics from accumulated state
        """
        # Calculate derived metrics for overall results
        overall_cm = dict(self._confusion_matrix["overall"])
        overall_derived = self._calculate_derived_metrics(overall_cm)
        overall_metrics = {**overall_cm, **overall_derived}

        overall_metrics["weighted_overall_score"] = (
            self._overall_score_sum / self._overall_score_count
            if self._overall_score_count > 0
            else 0.0
        )

        aggregate = self._confusion_matrix["aggregate"]

        field_metrics = {}
        field_paths = dict.fromkeys(
            (*self._confusion_matrix["fields"], *self._field_score_sums)
        )
        for field_path in field_paths:
            field_cm_dict = dict(self._confusion_matrix["fields"].get(field_path, {}))
            field_derived = self._calculate_derived_metrics(field_cm_dict)
            field_metrics[field_path] = {**field_cm_dict, **field_derived}

            # Omit mean_score (vs. 0.0) to preserve "no data" vs. "observed zero".
            count = self._field_score_counts.get(field_path, 0)
            if count > 0:
                field_metrics[field_path]["mean_score"] = (
                    self._field_score_sums.get(field_path, 0.0) / count
                )

        declared = (
            self._spec_for(self.target_schema)._schema_fields
            if self.target_schema is not None
            else ()
        )
        fields = build_field_metrics(
            merge_paths(
                declared, [*self._confusion_matrix["fields"], *self._field_score_sums]
            ),
            field_metrics,
        )

        total_time = time.time() - self._start_time

        # Compute metrics from all post-comparison accumulators
        accumulator_metrics: Dict[str, Any] = {}
        for acc in self._accumulators:
            computed = acc.compute()
            if computed is not None:
                accumulator_metrics[acc.name] = computed

        # Extract confidence_metrics for backward compatibility
        confidence_metrics = accumulator_metrics.get("confidence_metrics")

        # Surface per-accumulator failure counts only when at least one
        # accumulator actually raised. Empty dict → None preserves the
        # "additive optional field" contract used elsewhere on
        # ProcessEvaluation.
        accumulator_errors = (
            dict(self._accumulator_errors) if self._accumulator_errors else None
        )

        result = ProcessEvaluation(
            stickler_version=self._stickler_version(),
            document_count=self._processed_count,
            weighted_overall_score=overall_metrics["weighted_overall_score"],
            overall=counts_from_metrics(overall_metrics),
            aggregate=None if aggregate is None else counts_from_metrics(aggregate),
            fields=fields,
            documents=[
                DocumentSummary(
                    doc_id=doc_id,
                    overall_score=score,
                    matched=matched,
                    overall=Counts(tp=tp, fd=fd, fa=fa, fn=fn, tn=tn),
                )
                for doc_id, score, matched, tp, fd, fa, fn, tn in self._documents
            ]
            if self.keep_documents
            else None,
            metrics=overall_metrics,
            field_metrics=field_metrics,
            errors=list(self._errors),
            total_time=total_time,
            non_matches=(
                list(self._non_matches)
                if self.document_non_matches and self._non_matches is not None
                else None
            ),
            confidence_metrics=confidence_metrics,
            decision_metrics=(
                accumulator_metrics.get(self._decision_accumulator.name)
                if self._decision_accumulator is not None
                else None
            ),
            accumulator_metrics=accumulator_metrics or None,
            accumulator_errors=accumulator_errors,
        )
        result._non_matches_uncollected = self._non_matches_uncollected
        return result

    def save_metrics(self, filepath: str) -> None:
        """
        Save current accumulated metrics to a JSON file.

        Args:
            filepath: Path where metrics will be saved as JSON
        """
        process_eval = self._build_process_evaluation()
        aggregate = self._confusion_matrix["aggregate"]

        # Build comprehensive metrics dictionary
        metrics_data = {
            "overall_metrics": process_eval.metrics,
            "aggregate_metrics": (
                None
                if aggregate is None
                else {**aggregate, **self._calculate_derived_metrics(aggregate)}
            ),
            "field_metrics": process_eval.field_metrics,
            "documents": (
                [doc.model_dump() for doc in process_eval.documents]
                if process_eval.documents is not None
                else None
            ),
            # Surface accumulator outputs (confidence_metrics today, future
            # bbox mAP etc.) plus non-match details alongside the confusion
            # matrix so `save_metrics()` is a complete snapshot of what
            # `compute()` would return, not a confusion-matrix-only dump.
            "confidence_metrics": process_eval.confidence_metrics,
            "accumulator_metrics": process_eval.accumulator_metrics,
            "non_matches": process_eval.non_matches,
            "evaluation_summary": {
                "total_documents_processed": self._processed_count,
                "total_evaluation_time": process_eval.total_time,
                "documents_per_second": self._processed_count / process_eval.total_time
                if process_eval.total_time > 0
                else 0,
                "error_count": len(process_eval.errors),
                "error_rate": len(process_eval.errors) / self._attempted_count
                if self._attempted_count > 0
                else 0,
                "target_schema": self._schema_name,
            },
            "errors": process_eval.errors,
            "metadata": {
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                "stickler_version": process_eval.stickler_version,
                "evaluator_config": {
                    "verbose": self.verbose,
                    "document_non_matches": self.document_non_matches,
                    "elide_errors": self.elide_errors,
                    "individual_results_jsonl": self.individual_results_jsonl,
                    "keep_documents": self.keep_documents,
                },
            },
        }

        # Ensure directory exists
        import os

        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)

        # Write to file
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(metrics_data, f, indent=2, default=str)

        if self.verbose:
            print(f"Metrics saved to: {filepath}")

    def pretty_print_metrics(self) -> None:
        """
        Pretty print current accumulated metrics in a format similar to StructuredModel.

        Displays overall metrics, field-level metrics, and evaluation summary
        in a human-readable format.
        """
        process_eval = self._build_process_evaluation()

        # Header
        print("\n" + "=" * 80)
        print(f"BULK EVALUATION RESULTS - {self._schema_name}")
        print("=" * 80)

        # Overall metrics
        overall_metrics = process_eval.metrics
        print("\nOVERALL METRICS:")
        print("-" * 40)
        print(f"Documents Processed: {self._processed_count:,}")
        print(f"Evaluation Time: {process_eval.total_time:.2f}s")
        print(
            f"Processing Rate: {self._processed_count / process_eval.total_time:.1f} docs/sec"
            if process_eval.total_time > 0
            else "Processing Rate: N/A"
        )

        # Confusion matrix
        print("\nCONFUSION MATRIX:")
        print(f"  True Positives (TP):    {overall_metrics.get('tp', 0):,}")
        print(f"  False Positives (FP):   {overall_metrics.get('fp', 0):,}")
        print(f"  True Negatives (TN):    {overall_metrics.get('tn', 0):,}")
        print(f"  False Negatives (FN):   {overall_metrics.get('fn', 0):,}")
        print(f"  False Discovery (FD):   {overall_metrics.get('fd', 0):,}")
        print(f"  False Alarm (FA):   {overall_metrics.get('fa', 0):,}")

        # Derived metrics
        print("\nDERIVED METRICS:")
        print(f"  Precision:     {overall_metrics.get('cm_precision', 0.0):.4f}")
        print(f"  Recall:        {overall_metrics.get('cm_recall', 0.0):.4f}")
        print(f"  F1 Score:      {overall_metrics.get('cm_f1', 0.0):.4f}")
        print(f"  Accuracy:      {overall_metrics.get('cm_accuracy', 0.0):.4f}")
        print(
            f"  Weighted Overall Score: "
            f"{overall_metrics.get('weighted_overall_score', 0.0):.4f}"
        )
        for every_value in _rates_lines(process_eval)[1:]:
            print(every_value)

        # Field-level metrics
        if process_eval.field_metrics:
            print("\nFIELD-LEVEL METRICS:")
            print("-" * 40)

            # Sort fields by F1 score descending for better readability
            sorted_fields = sorted(
                process_eval.field_metrics.items(),
                key=lambda x: x[1].get("cm_f1", 0.0),
                reverse=True,
            )

            for field_path, field_metrics in sorted_fields:
                tp = field_metrics.get("tp", 0)
                fp = field_metrics.get("fp", 0)
                fn = field_metrics.get("fn", 0)
                precision = field_metrics.get("cm_precision", 0.0)
                recall = field_metrics.get("cm_recall", 0.0)
                f1 = field_metrics.get("cm_f1", 0.0)
                mean_score = field_metrics.get("mean_score")
                mean_cell = f"{mean_score:.3f}" if mean_score is not None else "  n/a"

                # Only show fields with some activity
                if tp + fp + fn > 0:
                    display_path = (
                        field_path if len(field_path) <= 30 else field_path[:27] + "..."
                    )
                    print(
                        f"  {display_path:30} Mean: {mean_cell} | P: {precision:.3f} | R: {recall:.3f} | F1: {f1:.3f} | TP: {tp:,} | FP: {fp:,} | FN: {fn:,}"
                    )

        # Error summary
        if process_eval.errors:
            print("\nERROR SUMMARY:")
            print("-" * 40)
            print(f"Total Errors: {len(process_eval.errors):,}")
            print(
                f"Error Rate: {len(process_eval.errors) / self._attempted_count * 100:.2f}%"
                if self._attempted_count > 0
                else "Error Rate: N/A"
            )

            # Group errors by type
            error_types = {}
            for error in process_eval.errors:
                error_type = error.get("error_type", "Unknown")
                error_types[error_type] = error_types.get(error_type, 0) + 1

            if error_types:
                print("Error Types:")
                for error_type, count in sorted(
                    error_types.items(), key=lambda x: x[1], reverse=True
                ):
                    print(f"  {error_type}: {count:,}")

        # Per-accumulator failure visibility — surfaced separately so a
        # silently-failing accumulator (whose errors don't affect the
        # confusion matrix) still shows up clearly.
        if process_eval.accumulator_errors:
            print("\nACCUMULATOR ERRORS:")
            print("-" * 40)
            for acc_name, count in sorted(
                process_eval.accumulator_errors.items(),
                key=lambda x: x[1],
                reverse=True,
            ):
                print(f"  {acc_name}: {count:,}")

        # Configuration info
        print("\nCONFIGURATION:")
        print("-" * 40)
        print(f"Target Schema: {self._schema_name}")
        print(f"Document Non-matches: {'Yes' if self.document_non_matches else 'No'}")
        print(f"Elide Errors: {'Yes' if self.elide_errors else 'No'}")
        if self.individual_results_jsonl:
            print(f"Individual Results JSONL: {self.individual_results_jsonl}")

        print("=" * 80)

    def get_state(self) -> Dict[str, Any]:
        """
        Get serializable state for checkpointing and recovery.

        Returns a dictionary containing all internal state that can be serialized
        and later restored using load_state(). This enables checkpointing for
        long-running evaluation jobs.

        Non-match rows are not included, so they cannot grow the state: after
        load_state() or merge_state() brings in any documents,
        ``ProcessEvaluation.non_matches`` is ``None``.

        Returns:
            Dictionary containing serializable evaluator state
        """
        aggregate = self._confusion_matrix["aggregate"]
        return {
            "confusion_matrix": {
                "overall": dict(self._confusion_matrix["overall"]),
                "aggregate": None if aggregate is None else dict(aggregate),
                "fields": {
                    path: dict(metrics)
                    for path, metrics in self._confusion_matrix["fields"].items()
                },
            },
            "errors": list(self._errors),
            "stickler_version": self._stickler_version(),
            "processed_count": self._processed_count,
            "rejected_count": self._rejected_count,
            "start_time": self._start_time,
            "accumulator_errors": dict(self._accumulator_errors),
            # Post-comparison accumulator states
            "accumulators": {
                acc.name: acc.get_state() for acc in self._accumulators
            },
            "overall_score_sum": self._overall_score_sum,
            "overall_score_count": self._overall_score_count,
            "field_score_sums": dict(self._field_score_sums),
            "field_score_counts": dict(self._field_score_counts),
            "documents": (
                [list(row) for row in self._documents] if self.keep_documents else None
            ),
            # Configuration
            "target_schema": self._schema_name,
            "elide_errors": self.elide_errors,
        }

    def _stickler_version(self) -> Optional[str]:
        """The release that scored every document, or None if not known or not one."""
        if not self._scored_by:
            return _running_version()
        return next(iter(self._scored_by)) if len(self._scored_by) == 1 else None

    @staticmethod
    def _brings_documents(state: Dict[str, Any]) -> bool:
        # In a state saved by 1.1.0 or earlier, a document that raised can still
        # have added non-match rows. With elide_errors=True it leaves no trace
        # here, so its rows are not covered.
        return bool(state["processed_count"] or state["errors"])

    def _documents_from(self, state: Dict[str, Any]) -> List[Tuple[Any, ...]]:
        if not self.keep_documents:
            return []
        rows = state.get("documents")
        if rows is None and state["processed_count"]:
            raise ValueError(
                "This evaluator has keep_documents=True, but the state came from one "
                "without it, so its documents are missing. Use the same setting on both."
            )
        if rows is None:
            return []
        if not isinstance(rows, (list, tuple)):
            raise ValueError(
                "state['documents'] must be a list of 8-item document rows."
            )
        parsed: List[Tuple[Any, ...]] = []
        for idx, row in enumerate(rows):
            if not isinstance(row, (list, tuple)) or len(row) != 8:
                got = len(row) if isinstance(row, (list, tuple)) else type(row).__name__
                raise ValueError(
                    f"Malformed documents row at index {idx}: expected 8 fields, got {got}."
                )
            doc_id, score, matched, tp, fd, fa, fn, tn = row
            if not isinstance(doc_id, (str, int)) or isinstance(doc_id, bool):
                raise ValueError(
                    f"Malformed documents row at index {idx}: doc_id must be str or int."
                )
            if score is not None and (
                not isinstance(score, (int, float))
                or isinstance(score, bool)
                or not math.isfinite(score)
            ):
                raise ValueError(
                    f"Malformed documents row at index {idx}: overall_score must be a finite number or None."
                )
            if matched is not None and not isinstance(matched, bool):
                raise ValueError(
                    f"Malformed documents row at index {idx}: matched must be bool or None."
                )
            for name, count in (
                ("tp", tp),
                ("fd", fd),
                ("fa", fa),
                ("fn", fn),
                ("tn", tn),
            ):
                if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                    raise ValueError(
                        f"Malformed documents row at index {idx}: {name} must be a non-negative int."
                    )
            parsed.append(
                (
                    doc_id,
                    float(score) if score is not None else None,
                    matched,
                    tp,
                    fd,
                    fa,
                    fn,
                    tn,
                )
            )
        return parsed

    def load_state(self, state: Dict[str, Any]) -> None:
        """
        Restore evaluator state from serialized data.

        This method restores the internal state from data previously saved
        with get_state(), enabling recovery from checkpoints.

        Args:
            state: State dictionary from get_state()
        """
        # Validate state compatibility
        if state.get("target_schema") != self._schema_name:
            raise ValueError(
                f"State schema {state.get('target_schema')} doesn't match evaluator schema {self._schema_name}"
            )

        documents = self._documents_from(state)

        # Restore confusion matrix state
        cm_state = state["confusion_matrix"]
        self._confusion_matrix = {
            "overall": defaultdict(int, cm_state["overall"]),
            "aggregate": defaultdict(int),
            "fields": defaultdict(lambda: defaultdict(int)),
        }
        if self._brings_documents(state):
            # .get(): a state saved without it has an unknown one.
            self._add_aggregate(cm_state.get("aggregate"))

        for field_path, field_metrics in cm_state["fields"].items():
            self._confusion_matrix["fields"][field_path] = defaultdict(
                int, field_metrics
            )

        # Restore other state
        self._errors = list(state["errors"])
        self._processed_count = state["processed_count"]
        self._rejected_count = int(state.get("rejected_count", 0))
        self._start_time = state["start_time"]
        # .get() keeps older state dicts (no key) loadable.
        self._accumulator_errors = defaultdict(
            int, state.get("accumulator_errors", {})
        )

        acc_states = _migrate_legacy_acc_states(state)
        for acc in self._accumulators:
            if acc.name in acc_states:
                acc.load_state(acc_states[acc.name])

        # .get() keeps older state dicts (no score keys) loadable.
        self._overall_score_sum = float(state.get("overall_score_sum", 0.0))
        self._overall_score_count = int(state.get("overall_score_count", 0))
        self._field_score_sums = defaultdict(float, state.get("field_score_sums", {}))
        self._field_score_counts = defaultdict(int, state.get("field_score_counts", {}))
        self._documents = documents
        self._non_matches = None if self._brings_documents(state) else []
        # .get(): a state saved without a release has an unknown one.
        self._scored_by = (
            {state.get("stickler_version")} if self._brings_documents(state) else set()
        )

        if self.verbose:
            print(f"Loaded state: {self._processed_count} documents processed")

    def merge_state(self, other_state: Dict[str, Any]) -> None:
        """
        Merge results from another evaluator instance.

        This method enables distributed processing by merging confusion matrix
        counts from multiple evaluator instances that processed different
        portions of a dataset.

        Args:
            other_state: State dictionary from another evaluator instance
        """
        # Validate compatibility
        if other_state.get("target_schema") != self._schema_name:
            raise ValueError(
                f"Cannot merge incompatible schemas: {other_state.get('target_schema')} vs {self._schema_name}"
            )

        documents = self._documents_from(other_state)

        # Merge overall metrics
        other_cm = other_state["confusion_matrix"]
        for metric, value in other_cm["overall"].items():
            self._confusion_matrix["overall"][metric] += value
        if self._brings_documents(other_state):
            self._add_aggregate(other_cm.get("aggregate"))

        # Merge field-level metrics
        for field_path, field_metrics in other_cm["fields"].items():
            for metric, value in field_metrics.items():
                self._confusion_matrix["fields"][field_path][metric] += value

        # Merge errors and counts
        self._errors.extend(other_state["errors"])
        self._processed_count += other_state["processed_count"]
        self._rejected_count += int(other_state.get("rejected_count", 0))
        for name, count in other_state.get("accumulator_errors", {}).items():
            self._accumulator_errors[name] += int(count)

        acc_states = _migrate_legacy_acc_states(other_state)
        for acc in self._accumulators:
            if acc.name in acc_states:
                acc.merge_state(acc_states[acc.name])

        # .get() keeps older peer states (no score keys) mergeable.
        self._overall_score_sum += float(other_state.get("overall_score_sum", 0.0))
        self._overall_score_count += int(other_state.get("overall_score_count", 0))
        for path, s in other_state.get("field_score_sums", {}).items():
            self._field_score_sums[path] += float(s)
        for path, c in other_state.get("field_score_counts", {}).items():
            self._field_score_counts[path] += int(c)
        self._documents += documents
        if self._brings_documents(other_state):
            self._non_matches = None
            self._scored_by.add(other_state.get("stickler_version"))

        if self.verbose:
            print(
                f"Merged state: now {self._processed_count} total documents processed"
            )

    # Legacy compatibility methods

    def evaluate_dataframe(self, df) -> ProcessEvaluation:
        """
        Legacy compatibility method for DataFrame-based evaluation.

        This method provides backward compatibility with the original DataFrame-based
        API while leveraging the new stateful processing internally.

        Args:
            df: DataFrame with columns for ground truth and predictions

        Returns:
            ProcessEvaluation with aggregated results
        """
        # Reset state for clean evaluation
        self.reset()

        # Process each row
        for idx, row in df.iterrows():
            doc_id = row.get("doc_id", f"row_{idx}")

            try:
                # Parse JSON data
                gt_data = json.loads(row["expected"])
                pred_data = json.loads(row["predicted"])

                # Create StructuredModel instances
                # The caller's class, whose aliases and validators the rows follow.
                row_class = self._source_class or self.target_schema
                gt_model = row_class(**gt_data)
                pred_model = row_class(**pred_data)

                # Process using stateful update
                self.update(gt_model, pred_model, doc_id)

            except Exception as e:
                self._record_document_failure(doc_id, e)
                continue

        return self.compute()


def aggregate_from_comparisons(
    comparison_results: List[Dict[str, Any]],
) -> ProcessEvaluation:
    """
    Aggregate a list of pre-computed compare_with() results into field-level metrics.

    This is a convenience function for aggregating stored comparison results
    without needing the original StructuredModel instances. It accepts the raw
    dictionary outputs of StructuredModel.compare_with(include_confusion_matrix=True).

    When comparison results include "prediction_raw" and "field_comparisons",
    confidence metrics are also aggregated automatically.

    Args:
        comparison_results: List of dictionaries, each returned by
            StructuredModel.compare_with(include_confusion_matrix=True).

    Returns:
        ProcessEvaluation with aggregated metrics including overall and
        per-field precision, recall, F1, accuracy, and confidence metrics
        (when prediction_raw is present in the comparison results).
    """
    evaluator = BulkStructuredModelEvaluator()
    for result in comparison_results:
        evaluator.update_from_comparison_result(result)
    return evaluator.compute()
