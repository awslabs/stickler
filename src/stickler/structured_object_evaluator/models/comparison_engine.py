"""Comparison engine for orchestrating StructuredModel comparisons.

This module provides the ComparisonEngine class that orchestrates the overall
comparison process for StructuredModel instances, coordinating between the
dispatcher, collectors, and calculators.
"""

from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Union

from pydantic import BaseModel

from stickler.structured_object_evaluator.models.bbox import MAPCalculator
from stickler.utils.deprecation import warn_once

from .aggregate_metrics_calculator import AggregateMetricsCalculator
from .derived_metrics_calculator import DerivedMetricsCalculator
from .reporting_context import ReportingContext
from .score_change_notice import ScoreChange

if TYPE_CHECKING:
    from .confidence import ConfidenceMetric
    from .structured_model import StructuredModel

#: Frames between ``warnings.warn`` and the user's ``compare_with`` call.
#: Counted outward from ``warnings.warn``: ComparisonEngine.compare_with (1),
#: StructuredModel.compare_with (2), caller (3).
_COMPARE_WITH_WARN_STACKLEVEL = 3

#: Frames between ``warnings.warn`` and the user's ``compare_with`` call, for
#: ``warn_once``. Counted outward from ``warnings.warn``: warn_once (1),
#: ComparisonEngine.compare_with (2), StructuredModel.compare_with (3),
#: caller (4).
_COMPARE_WITH_WARN_ONCE_STACKLEVEL = 4

_ACTIVE_LIST_MATCHES: ContextVar[
    Optional[Dict[tuple[int, int], tuple[list, list, list[tuple[Any, Any]]]]]
] = ContextVar("stickler_active_list_matches", default=None)


def _record_active_list_matches(
    gt_list: list, pred_list: list, matched_items: list[tuple[Any, Any]]
) -> None:
    """Record accepted list pairings for the active comparison traversal."""
    active_matches = _ACTIVE_LIST_MATCHES.get()
    if active_matches is not None:
        active_matches[(id(gt_list), id(pred_list))] = (
            gt_list,
            pred_list,
            matched_items,
        )


class ComparisonEngine:
    """Orchestrates the comparison process for StructuredModel instances.

    This class is the main orchestrator for comparing two StructuredModel instances.
    It coordinates between:
    - ComparisonDispatcher: Routes field comparisons to appropriate handlers
    - NonMatchCollector: Collects and documents non-matching fields

    The engine implements a single-traversal optimization where all comparison
    data (scores, metrics, non-matches) is collected in one pass through the
    model structure.

    Attributes:
        model: The ground truth StructuredModel instance used for comparison
        dispatcher: ComparisonDispatcher for routing field comparisons
        non_match_collector: NonMatchCollector for documenting non-matches
        field_comparison_collector: FieldComparisonCollector for documenting every
            field-level comparison
    """

    def __init__(self, model: "StructuredModel"):
        """Initialize engine with the ground truth model.

        Args:
            model: The ground truth StructuredModel instance
        """
        self.model = model

        # Initialize components lazily to avoid circular imports
        self._dispatcher = None
        self._non_match_collector = None
        self._field_comparison_collector = None

        # Whether the 1.3.0 rule for absent fields would move this object's
        # compare_with() score, and its compare() score. See score_change_notice.
        self.score_moves = False
        self.raw_moves = False

    @property
    def dispatcher(self):
        """Lazy initialization of ComparisonDispatcher."""
        if self._dispatcher is None:
            from .comparison_dispatcher import ComparisonDispatcher

            self._dispatcher = ComparisonDispatcher(self.model)
        return self._dispatcher

    @property
    def non_match_collector(self):
        """Lazy initialization of NonMatchCollector."""
        if self._non_match_collector is None:
            from .non_match_collector import NonMatchCollector

            self._non_match_collector = NonMatchCollector(self.model)
        return self._non_match_collector

    @property
    def field_comparison_collector(self):
        """Lazy initialization of FieldComparisonCollector."""
        if self._field_comparison_collector is None:
            from .field_comparison_collector import FieldComparisonCollector

            self._field_comparison_collector = FieldComparisonCollector(self.model)
        return self._field_comparison_collector

    def compare_recursive(
        self,
        other: "StructuredModel",
        *,
        _report_context: Optional[ReportingContext] = None,
        _nested_scores: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """The core recursive comparison function.

        This method performs a single-traversal comparison of two StructuredModel
        instances, collecting both confusion matrix metrics and similarity scores
        in one pass through the model structure.

        The comparison process:
        1. Iterates through all fields in the ground truth model
        2. Dispatches each field comparison to the appropriate handler
        3. Aggregates metrics and scores from field comparisons
        4. Handles hallucinated fields (extra fields) as False Alarms
        5. Calculates overall similarity score and match status

        Args:
            other: Another instance of the same model to compare with
            _nested_scores: Filled with the ``compare_with()`` score of each
                nested-model field, for ``compare_structured_field`` to reuse.

        Returns:
            Dictionary with hierarchical comparison results:
            {
                "overall": {
                    "tp": int,
                    "fa": int,
                    "fd": int,
                    "fp": int,
                    "tn": int,
                    "fn": int,
                    "similarity_score": float,
                },
                "fields": {
                    "field_name": {
                        "overall": {...},
                        "fields": {...},  # For nested structures
                        "raw_similarity_score": float,
                        "similarity_score": float,
                        "threshold_applied_score": float,
                        "weight": float
                    }
                },
                "non_matches": []  # Populated by collectors if requested
            }

        Example:
            >>> engine = ComparisonEngine(gt_model)
            >>> result = engine.compare_recursive(pred_model)
            >>> print(result["overall"]["similarity_score"])
        """
        from .structured_model import StructuredModel

        if isinstance(other, BaseModel) and not isinstance(other, StructuredModel):
            raise TypeError(
                f"{type(self.model).__name__}.compare_with() needs another "
                f"StructuredModel, got a plain pydantic {type(other).__name__}"
            )
        if _ACTIVE_LIST_MATCHES.get() is not None:
            return self._compare_recursive(
                other, _report_context=_report_context, _nested_scores=_nested_scores
            )
        token = _ACTIVE_LIST_MATCHES.set({})
        try:
            return self._compare_recursive(
                other, _report_context=_report_context, _nested_scores=_nested_scores
            )
        finally:
            _ACTIVE_LIST_MATCHES.reset(token)

    def _compare_recursive(
        self,
        other: "StructuredModel",
        *,
        _report_context: Optional[ReportingContext] = None,
        _nested_scores: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Execute single-traversal recursive comparison with active list matches scoped."""
        result = {
            "overall": {
                "tp": 0,
                "fa": 0,
                "fd": 0,
                "fp": 0,
                "tn": 0,
                "fn": 0,
                "similarity_score": 0.0,
            },
            "fields": {},
            "non_matches": [],
        }

        # A fresh dispatcher owns this operation's side context. Reusing the
        # engine cannot retain pairings from a prior call or a failed traversal.
        if _report_context is None:
            dispatcher = self.dispatcher
        else:
            from .comparison_dispatcher import ComparisonDispatcher

            dispatcher = ComparisonDispatcher(self.model, _report_context)

        # Score percolation variables
        total_score = 0.0
        total_weight = 0.0
        scored_fields = 0
        unasked_fields = 0
        change = ScoreChange()

        for field_name in self.model.__class__.model_fields:
            if field_name == "extra_fields":
                continue

            gt_val = getattr(self.model, field_name)
            pred_val = getattr(other, field_name, None)

            # Enhanced dispatch returns both metrics AND scores
            field_result = dispatcher.dispatch_field_comparison(
                field_name, gt_val, pred_val
            )

            # A decision question with no gold answer was not asked for this
            # document: it adds no counts and carries no weight.
            if gt_val is None and self._is_decision_field(field_name):
                unasked_fields += 1
                for counts in (
                    field_result,
                    field_result.get("overall"),
                    field_result.get("aggregate"),
                ):
                    if isinstance(counts, dict):
                        for metric in ("tp", "fa", "fd", "fp", "tn", "fn"):
                            if metric in counts:
                                counts[metric] = 0
                field_result.pop("unopened", None)
                result["fields"][field_name] = field_result
                continue

            result["fields"][field_name] = field_result

            # Simple aggregation to overall metrics
            self._aggregate_to_overall(field_result, result["overall"])

            # Score percolation - aggregate only evaluable scores upward
            if (
                "similarity_score" in field_result
                and "weight" in field_result
                and field_result.get("threshold_applied_score") is not None
            ):
                scored_fields += 1
                weight = field_result["weight"]
                threshold_applied_score = field_result["threshold_applied_score"]
                total_score += threshold_applied_score * weight
                total_weight += weight
                change.add(field_result, threshold_applied_score, weight)

        if _nested_scores is not None:
            _nested_scores.update(dispatcher.field_comparator.nested_scores)
        self._note_score_change(change, dispatcher, result["fields"])

        # Handle hallucinated fields (extra fields) as False Alarms
        extra_fields_fa = self._count_extra_fields_as_false_alarms(other)
        result["overall"]["fa"] += extra_fields_fa
        result["overall"]["fp"] += extra_fields_fa

        if total_weight > 0:
            result["overall"]["similarity_score"] = total_score / total_weight
        elif (
            unasked_fields
            or any(
                field_result.get("similarity_score") is None
                for field_result in result["fields"].values()
                if isinstance(field_result, dict)
            )
        ) and not scored_fields:
            result["overall"]["similarity_score"] = None
        elif not scored_fields and not result["fields"]:
            # No fields at all (e.g. a nested model whose fields were all excluded):
            # nothing disagreed, as compare() also says.
            result["overall"]["similarity_score"] = 1.0

        return result

    def _note_score_change(
        self, change: ScoreChange, dispatcher: Any, fields: Dict[str, Any]
    ) -> None:
        """Set ``score_moves`` and ``raw_moves`` from the finished traversal."""
        moving_fields, raw_moving_fields = dispatcher.moving_fields()
        self.raw_moves = any(fields[name]["weight"] > 0 for name in raw_moving_fields)
        self.score_moves = change.moves() or any(
            fields[name]["weight"] > 0 and fields[name]["threshold_applied_score"] > 0
            for name in moving_fields
        )

    def compare_with(
        self,
        other: "StructuredModel",
        include_confusion_matrix: bool = False,
        document_non_matches: bool = False,
        evaluator_format: bool = False,
        recall_with_fd: bool = False,
        add_derived_metrics: bool = True,
        document_field_comparisons: bool = False,
        add_confidence_metrics: bool = False,
        confidence_metrics: Optional[List["ConfidenceMetric"]] = None,
        add_bbox_metrics: bool = False,
        bbox_iou_thresholds: Optional[Union[float, Iterable[float]]] = None,
        _report_context: Optional[ReportingContext] = None,
    ) -> Dict[str, Any]:
        """Compare with another instance using single traversal.

        This is the main public API for comparing two StructuredModel instances.
        It uses the single-traversal optimization to collect all comparison data
        in one pass, then optionally adds confusion matrix metrics and non-match
        documentation based on the provided flags.

        The comparison process:
        1. Calls compare_recursive to get base comparison results
        2. Extracts field scores and overall metrics
        3. Optionally adds confusion matrix with aggregate and derived metrics
        4. Optionally adds non-match documentation
        5. Optionally add details on each primitive field comparison
        6. Optionally formats results for evaluator

        Args:
            other: Another instance of the same model to compare with
            include_confusion_matrix: Whether to include confusion matrix
                calculations. `overall` classifies this node's direct children,
                which at the root are its own fields, so read a list field's own
                `overall` for a count of items;
                `aggregate` counts every value once. The values of a LIST ITEM
                that is missing, extra or below the element class's
                `match_threshold` all count as wrong, without comparing its
                fields. A single nested `StructuredModel` field is not gated:
                its fields are always compared. See
                https://awslabs.github.io/stickler/Guides/Evaluation/understanding-results/#overall-vs-aggregate
            document_non_matches: Whether to document non-matches for analysis
            evaluator_format: Whether to format results for the evaluator. The
                result is rebuilt from a fixed key set (``overall``, ``fields``,
                ``confusion_matrix`` and, only with
                ``document_non_matches=True``, ``non_matches``), so every other
                key listed under Returns is absent, even when its flag is set.
            recall_with_fd: If True, include FD in recall denominator (TP/(TP+FN+FD))
                            If False, use traditional recall (TP/(TP+FN))
            add_derived_metrics: Whether to add derived metrics to confusion matrix
            document_field_comparisons: Whether to document all matches and non matches made in the comparison
            add_confidence_metrics: Whether to add confidence calibration metrics.
                Emits a UserWarning recommending BulkStructuredModelEvaluator for
                statistically meaningful results.
            confidence_metrics: Optional list of ConfidenceMetric instances to compute.
                Defaults to [AUROCMetric()] if not provided. Only used when
                add_confidence_metrics=True.
            add_bbox_metrics: Whether to add bounding-box mAP metrics (single-doc
                sanity check). Emits a UserWarning recommending
                BulkStructuredModelEvaluator with BBoxMAPAccumulator for
                statistically meaningful results.
            bbox_iou_thresholds: A single IoU threshold or an iterable of them
                for mAP. Defaults to the COCO range (0.50, 0.55, ..., 0.95).
                Only used when add_bbox_metrics=True.

        Returns:
            Dictionary with comparison results (with ``evaluator_format=True``
            only the keys named under that parameter are returned):
            {
                "field_scores": {"field_name": float, ...},
                "overall_score": float,
                "unscored": True,  # Only when no field was scored; overall_score is then 1.0
                "confusion_matrix": {...},  # If include_confusion_matrix=True
                "non_matches": [...],  # If document_non_matches=True
                "field_comparisons": [...],  # If document_field_comparisons=True,
                                             # add_confidence_metrics=True or add_bbox_metrics=True
                "confidence_metrics": {...},  # If add_confidence_metrics=True
                "auroc_confidence_metric": float,  # Deprecated, with confidence_metrics
                "bbox_metrics": {...},  # If add_bbox_metrics=True
                "prediction_raw": {...},  # If other was built by from_json with
                                          # process_rich_values on (the default)
                "prediction_confidences": {...},  # Only when other has any, keyed by field path
                "ground_truth_bboxes": {...},  # Only when this model has any, keyed by field path
                "prediction_bboxes": {...}  # Only when other has any, keyed by field path
            }

        Example:
            >>> engine = ComparisonEngine(gt_model)
            >>> result = engine.compare_with(
            ...     pred_model,
            ...     include_confusion_matrix=True,
            ...     document_non_matches=True
            ... )
            >>> print(result["overall_score"])
            >>> print(result["confusion_matrix"]["overall"]["tp"])
        """
        # SINGLE TRAVERSAL: Get everything in one pass
        report_context = _report_context
        if report_context is None and (
            document_non_matches
            or document_field_comparisons
            or add_confidence_metrics
            or add_bbox_metrics
        ):
            report_context = ReportingContext()
        recursive_result = self.compare_recursive(other, _report_context=report_context)

        # Extract scoring information from recursive result
        field_scores = {}
        for field_name, field_result in recursive_result["fields"].items():
            # An unasked decision field (gold None) has no score to report.
            if getattr(
                self.model, field_name, None
            ) is None and self._is_decision_field(field_name):
                continue
            if isinstance(field_result, dict):
                if (
                    "threshold_applied_score" in field_result
                    and field_result["threshold_applied_score"] is None
                ):
                    continue
                # Use threshold_applied_score when available, which respects clip_under_threshold setting
                if "threshold_applied_score" in field_result:
                    field_scores[field_name] = field_result["threshold_applied_score"]
                # Fallback to raw_similarity_score if threshold_applied_score not available
                elif "raw_similarity_score" in field_result:
                    field_scores[field_name] = field_result["raw_similarity_score"]

        # Extract overall metrics
        overall_result = recursive_result["overall"]
        overall_score = overall_result.get("similarity_score", 0.0)
        is_unscored = overall_score is None
        if is_unscored:
            # Keep the public 1.x score at 1.0 for backwards compatibility
            # (e.g. Strands Evals) while marking the document unscored so bulk
            # evaluation excludes it from weighted_overall_score (#706).
            overall_score = 1.0
        self.unclipped_score = self._unclipped_score(recursive_result)

        # Build basic result structure
        result = {
            "field_scores": field_scores,
            "overall_score": overall_score,
        }
        if is_unscored:
            result["unscored"] = True

        # Add optional features using already-computed recursive result
        if include_confusion_matrix:
            confusion_matrix = AggregateMetricsCalculator().calculate_aggregate_metrics(
                recursive_result
            )
            if add_derived_metrics:
                derived_calculator = DerivedMetricsCalculator()
                confusion_matrix = derived_calculator.add_derived_metrics_to_result(
                    confusion_matrix, recall_with_fd
                )

            result["confusion_matrix"] = confusion_matrix

        # Add optional non-match documentation
        if document_non_matches:
            # Use NonMatchCollector for enhanced object-level non-matches
            non_matches = self.non_match_collector.collect_enhanced_non_matches(
                recursive_result, other, report_context
            )
            result["non_matches"] = non_matches

        # Add optional field comparison documentation
        if document_field_comparisons:
            # Use FieldComparisonCollector for comprehensive field-level comparisons
            field_comparisons = self._collect_field_comparisons(
                recursive_result, other, report_context
            )
            result["field_comparisons"] = field_comparisons

        # If add_confidence_metrics is requested, add confidence metrics.
        # Warn that single-doc confidence is a sanity check; bulk evaluation is
        # the recommended path for statistically meaningful results.
        if add_confidence_metrics:
            import warnings as _warnings

            from .confidence import ConfidenceCalculator

            # add_confidence_metrics implies field_comparisons: compute it here if the
            # caller didn't already request it via document_field_comparisons. The
            # lower-level ConfidenceCalculator still raises ValueError on its own if
            # field_comparisons is missing; that guard is deliberate, not duplicated here.
            if "field_comparisons" not in result:
                field_comparisons = self._collect_field_comparisons(
                    recursive_result, other, report_context
                )
                result["field_comparisons"] = field_comparisons

            _warnings.warn(
                "Single-document confidence metrics are a quick sanity check. "
                "For statistically meaningful results (especially non-AUROC metrics "
                "like Brier Score and ECE), use BulkStructuredModelEvaluator with "
                "confidence_metrics=[...]. Per-document metrics with few fields are "
                "noisy and may return None (single-class) frequently.",
                UserWarning,
                stacklevel=_COMPARE_WITH_WARN_STACKLEVEL,
            )
            calculator = ConfidenceCalculator(metrics=confidence_metrics)
            extraction = calculator.extract(result, other)
            result["confidence_metrics"] = calculator.compute_metrics(
                extraction.keyed_pairs,
                fields_with_confidence=extraction.fields_with_confidence,
                fields_total=extraction.fields_total,
            )
            # Deprecation shim: populate the pre-rename
            # `auroc_confidence_metric` key from the new structured result so
            # callers doing `result["auroc_confidence_metric"]` keep working
            # for one release. The legacy key carried a single AUROC float
            # (or 0.5 sentinel). Accessing it via a proxy that emits the
            # warning on read would be nicer, but we want the key to survive
            # JSON serialization, so we populate the value eagerly and warn
            # on the wrapping compare_with call.
            overall = result["confidence_metrics"].get("overall") or {}
            auroc_entry = overall.get("auroc") or {}
            legacy_auroc = auroc_entry.get("value")
            if legacy_auroc is None:
                legacy_auroc = 0.5
            result["auroc_confidence_metric"] = legacy_auroc
            warn_once(
                "auroc_confidence_metric_result_key",
                "",
                "The 'auroc_confidence_metric' result key is deprecated; "
                "use "
                "result['confidence_metrics']['overall']['auroc']['value'] "
                "instead. The legacy key will be removed in a future release.",
                stacklevel=_COMPARE_WITH_WARN_ONCE_STACKLEVEL,
            )

        # If add_bbox_metrics is requested, add bounding-box mAP metrics.
        # Single-document mAP is a sanity check; bulk evaluation via
        # BBoxMAPAccumulator is the recommended path for meaningful results.
        if add_bbox_metrics:
            import warnings as _warnings

            # Auto-enable field_comparisons (mirrors add_confidence_metrics).
            if "field_comparisons" not in result:
                field_comparisons = self._collect_field_comparisons(
                    recursive_result, other, report_context
                )
                result["field_comparisons"] = field_comparisons

            _warnings.warn(
                "Single-document mAP metrics are a quick sanity check. For "
                "statistically meaningful results, use "
                "BulkStructuredModelEvaluator with "
                "accumulators=[BBoxMAPAccumulator(...)].",
                UserWarning,
                stacklevel=_COMPARE_WITH_WARN_STACKLEVEL,
            )
            if evaluator_format:
                _warnings.warn(
                    "add_bbox_metrics has no effect with evaluator_format=True: "
                    "the evaluator format rebuilds the result from a fixed key "
                    "set and drops 'bbox_metrics'.",
                    UserWarning,
                    stacklevel=_COMPARE_WITH_WARN_STACKLEVEL,
                )
            calculator = (
                MAPCalculator(iou_thresholds=bbox_iou_thresholds)
                if bbox_iou_thresholds is not None
                else MAPCalculator()
            )
            # An empty field_comparisons list (e.g. a model whose only list
            # field is empty on both sides) yields a coverage-only result
            # instead of raising.
            if result.get("field_comparisons"):
                extraction = calculator.extract(result, self.model, other)
                keyed_pairs = extraction.keyed_pairs
                fields_with_bbox = extraction.fields_with_bbox
                fields_total = extraction.fields_total
            else:
                keyed_pairs = {}
                fields_with_bbox = 0
                fields_total = 0
            result["bbox_metrics"] = calculator.compute_metrics(
                keyed_pairs,
                fields_with_bbox=fields_with_bbox,
                fields_total=fields_total,
            )

        # Include raw prediction JSON for round-tripping through JSONL.
        # This enables update_from_comparison_result() to reconstruct
        # confidence pairs (and future bbox/MAP data) without needing
        # the original model instance.
        if hasattr(other, "__stickler_raw_json__"):
            result["prediction_raw"] = other.__stickler_raw_json__

        # Pre-extract confidences so the bulk path doesn't re-walk
        # prediction_raw via RichValueHelper.process_rich_values().
        if hasattr(other, "get_all_confidences"):
            confidences = other.get_all_confidences()
            if confidences:
                result["prediction_confidences"] = confidences

        # Pre-extract bounding boxes for the mAP accumulator. Unlike
        # confidence, mAP needs both sides: ground-truth boxes live on
        # self.model and can't be recovered from prediction_raw, so stash
        # both maps keyed by field path (mirrors prediction_confidences).
        # Done on every call (not gated on add_bbox_metrics) so the bulk
        # accumulator path, which never sets that flag, finds the data in the
        # result/JSONL. Gated on a non-empty map, so non-bbox models see no new
        # keys; bbox-carrying models accept a small JSONL size cost.
        if hasattr(self.model, "get_all_extras"):
            gt_bboxes = MAPCalculator.bboxes_from_extras(self.model.get_all_extras())
            if gt_bboxes:
                result["ground_truth_bboxes"] = gt_bboxes
        if hasattr(other, "get_all_extras"):
            pred_bboxes = MAPCalculator.bboxes_from_extras(other.get_all_extras())
            if pred_bboxes:
                result["prediction_bboxes"] = pred_bboxes

        if _report_context is not None:
            # An accepted structured-list pair needs this traversal for its
            # parent's reports. It never becomes part of the returned result.
            _report_context.recursive_result = recursive_result
            _report_context.field_scores = field_scores

        # If evaluator_format is requested, transform the result
        if evaluator_format:
            return self.model._format_for_evaluator(
                result, other, recall_with_fd, recursive_result
            )

        return result

    def _unclipped_score(self, recursive_result: Dict[str, Any]) -> float:
        """``overall_score`` with no field clipped.

        The same weighted mean, over each field's ``raw_similarity_score``. Not
        :meth:`StructuredModel.compare`, which leaves out a field absent on both
        sides and so can fall below ``overall_score``.
        """
        total_score = total_weight = 0.0
        for field_name, field_result in recursive_result["fields"].items():
            if getattr(self.model, field_name) is None and self._is_decision_field(
                field_name
            ):
                continue
            if (
                "similarity_score" in field_result
                and "weight" in field_result
                and field_result.get("raw_similarity_score") is not None
            ):
                weight = field_result["weight"]
                total_score += field_result["raw_similarity_score"] * weight
                total_weight += weight
        if total_weight > 0:
            return total_score / total_weight
        return recursive_result["overall"]["similarity_score"]

    def _aggregate_to_overall(self, field_result: dict, overall: dict) -> None:
        """Simple aggregation to overall metrics.

        Args:
            field_result: Result from a field comparison
            overall: Overall metrics dictionary to update
        """
        for metric in ["tp", "fa", "fd", "fp", "tn", "fn"]:
            if isinstance(field_result, dict):
                if metric in field_result:
                    overall[metric] += field_result[metric]
                elif "overall" in field_result and metric in field_result["overall"]:
                    overall[metric] += field_result["overall"][metric]

    def _collect_field_comparisons(self, recursive_result, other, report_context):
        """field_comparisons rows, without rows for unasked decision questions.

        A decision field whose gold is None was not asked, so it has no
        comparison to report, and the confidence metrics must not pair it.
        """
        rows = self.field_comparison_collector.collect_field_comparisons(
            recursive_result, other, report_context
        )
        from stickler.decisions.primitives import decision_paths, has_decision_fields

        if not has_decision_fields(self.model.__class__):
            return rows
        import re

        paths = decision_paths(self.model.__class__)
        return [
            row
            for row in rows
            if not (
                isinstance(row, dict)
                and row.get("expected_value") is None
                and re.sub(
                    r"\[\d+\]",
                    "[]",
                    str(row.get("expected_key") or row.get("actual_key") or ""),
                )
                in paths
            )
        ]

    def _is_decision_field(self, field_name: str) -> bool:
        """Whether a field is a Choice, Score or Noul decision field."""
        info = self.model.__class__.model_fields.get(field_name)
        extra = getattr(info, "json_schema_extra", None)
        return getattr(extra, "_decision_spec", None) is not None

    def _count_extra_fields_as_false_alarms(self, other: "StructuredModel") -> int:
        """Count hallucinated fields (extra fields) in the prediction as False Alarms.

        Args:
            other: The predicted StructuredModel instance to check for extra fields

        Returns:
            Number of hallucinated fields that should count as False Alarms
        """
        fa_count = 0

        # Check if the other model has extra fields (hallucinated content)
        if hasattr(other, "__pydantic_extra__"):
            # Count each extra field as one False Alarm
            fa_count += len(other.__pydantic_extra__)

        # Also recursively check nested StructuredModel objects for extra fields
        from .comparison_helper import is_model_list_pair
        from .structured_model import StructuredModel

        active_matches = _ACTIVE_LIST_MATCHES.get()
        for field_name in self.model.__class__.model_fields:
            if field_name == "extra_fields":
                continue

            gt_val = getattr(self.model, field_name, None)
            pred_val = getattr(other, field_name, None)

            # Check nested StructuredModel objects
            if isinstance(gt_val, StructuredModel) and isinstance(
                pred_val, StructuredModel
            ):
                # Create engine for nested model and count its extra fields
                nested_engine = ComparisonEngine(gt_val)
                fa_count += nested_engine._count_extra_fields_as_false_alarms(pred_val)

            # Check lists of StructuredModel objects
            elif (
                isinstance(gt_val, list)
                and isinstance(pred_val, list)
                and gt_val
                and pred_val
            ):
                # Pairs are recorded only for a list compared as models.
                if is_model_list_pair(gt_val, pred_val):
                    entry = (
                        active_matches.get((id(gt_val), id(pred_val)))
                        if active_matches is not None
                        else None
                    )
                    if entry is not None:
                        matched_items = entry[2]
                        # Count extra fields on matched pairs only
                        for gt_item, pred_item in matched_items:
                            if isinstance(gt_item, StructuredModel) and isinstance(
                                pred_item, StructuredModel
                            ):
                                nested_engine = ComparisonEngine(gt_item)
                                fa_count += nested_engine._count_extra_fields_as_false_alarms(
                                    pred_item
                                )

        return fa_count
