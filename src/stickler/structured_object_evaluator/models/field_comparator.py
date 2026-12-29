"""Field comparator for StructuredModel comparisons.

This module provides the FieldComparator class that handles comparison of
primitive and structured fields during structured object comparison.
"""

from typing import TYPE_CHECKING, Any, Dict, List, Optional

from .reporting_context import ReportingContext
from .threshold_helper import ThresholdHelper

if TYPE_CHECKING:
    from stickler.comparators.base import BaseComparator

    from .structured_model import StructuredModel


def _classify(raw: float, threshold: float, clip: bool) -> tuple[Dict[str, int], float]:
    """Classify a compared field and apply its score-clipping policy."""
    if ThresholdHelper.is_above_threshold(raw, threshold):
        return {"tp": 1, "fa": 0, "fd": 0, "fp": 0, "tn": 0, "fn": 0}, raw
    return (
        {"tp": 0, "fa": 0, "fd": 1, "fp": 1, "tn": 0, "fn": 0},
        0.0 if clip else raw,
    )


class FieldComparator:
    """Compares primitive and structured fields.
    
    This class is responsible for comparing individual fields between
    StructuredModel instances. It handles:
    - Primitive field comparison (strings, integers, floats)
    - Nested StructuredModel field comparison
    - Threshold-based binary classification
    - Score calculation and metrics generation
    """

    def __init__(
        self, model: "StructuredModel", report_context: Optional[ReportingContext] = None
    ):
        """Initialize comparator with the ground truth model.
        
        Args:
            model: The ground truth StructuredModel instance
        """
        self.model = model
        self.report_context = report_context
        # Field name -> the nested model's own compare_with() score. Kept here
        # rather than in the field result, which is returned to callers.
        self.nested_scores: Dict[str, float] = {}
        # See ComparisonDispatcher.moving_fields.
        self.moving_fields: List[str] = []
        self.raw_moving_fields: List[str] = []

    def compare_primitive_with_scores(
        self, 
        gt_val: Any, 
        pred_val: Any, 
        field_name: str,
        comparator: Optional["BaseComparator"] = None,
    ) -> Dict[str, Any]:
        """Compare primitive fields and return metrics + scores.
        
        This method compares primitive values (strings, integers, floats) using
        the configured comparator for the field. It applies threshold-based
        binary classification and returns both raw and threshold-applied scores.
        
        Args:
            gt_val: Ground truth value (primitive type)
            pred_val: Predicted value (primitive type)
            field_name: Name of the field being compared
            comparator: Scores this pair in place of the configured one, when
                the dispatcher's pair rule picked another (#391)
            
        Returns:
            Dictionary with structure:
            {
                "overall": {
                    "tp": int, "fa": int, "fd": int, 
                    "fp": int, "tn": int, "fn": int
                },
                "raw_similarity_score": float,
                "similarity_score": float,
                "threshold_applied_score": float,
                "weight": float
            }
        """
        info = self.model.__class__._get_comparison_info(field_name)
        raw_similarity = (comparator or info.comparator).compare(gt_val, pred_val)
        weight = info.weight
        threshold = info.threshold

        metrics, threshold_applied_score = _classify(
            raw_similarity, threshold, info.clip_under_threshold
        )

        # UNIFIED STRUCTURE: Always use 'overall' for metrics
        # 'fields' key omitted for primitive leaf nodes (semantic meaning: not a parent container)
        return {
            "overall": metrics,
            "raw_similarity_score": raw_similarity,
            "similarity_score": raw_similarity,
            "threshold_applied_score": threshold_applied_score,
            "weight": weight,
        }

    def compare_structured_field(
        self,
        gt_val: "StructuredModel",
        pred_val: "StructuredModel",
        field_name: str,
        threshold: float
    ) -> Dict[str, Any]:
        """Compare nested StructuredModel fields.
        
        This method compares nested StructuredModel instances, applying
        object-level threshold-based classification while preserving nested
        field details for debugging purposes.
        
        Args:
            gt_val: Ground truth StructuredModel instance
            pred_val: Predicted StructuredModel instance
            field_name: Name of the field being compared
            threshold: Matching threshold for object-level classification
            
        Returns:
            Dictionary with structure:
            {
                "overall": {
                    "tp": int, "fa": int, "fd": int, 
                    "fp": int, "tn": int, "fn": int,
                    "similarity_score": float,
                },
                "fields": dict,  # Nested field comparison details
                "raw_similarity_score": float,
                "similarity_score": float,
                "threshold_applied_score": float,
                "weight": float,
                "non_matches": list
            }
        """
        # Get field configuration
        info = self.model._get_comparison_info(field_name)
        weight = info.weight
        
        from .comparison_engine import ComparisonEngine
        from .structured_model import StructuredModel

        # Nested field details are reported but not rolled up: the object is
        # classified on its own similarity below.
        model_cls = type(gt_val)
        grandchild_scores: Dict[str, float] = {}
        if model_cls.compare_recursive is StructuredModel.compare_recursive:
            child_context = None
            if self.report_context is not None:
                child_context = ReportingContext()
                self.report_context.children[field_name] = child_context
            nested_engine = ComparisonEngine(gt_val)
            nested_result = nested_engine.compare_recursive(
                pred_val,
                _report_context=child_context,
                _nested_scores=grandchild_scores,
            )
            if model_cls.compare_with is StructuredModel.compare_with:
                self.nested_scores[field_name] = nested_result["overall"][
                    "similarity_score"
                ]
                if nested_engine.score_moves:
                    self.raw_moving_fields.append(field_name)
            # The nested model's own score here is its compare() score.
            if nested_engine.raw_moves:
                self.moving_fields.append(field_name)
        else:
            # Existing overrides need not accept internal metadata options.
            nested_result = gt_val.compare_recursive(pred_val)

        # compare() scores a nested model with its compare_with() score, which
        # the traversal above has already computed. Comparing it again at every
        # level made the work grow exponentially with depth (#392). An override
        # may score differently, so it is always called.
        if (
            model_cls.compare is StructuredModel.compare
            and model_cls.compare_field_raw is StructuredModel.compare_field_raw
        ):
            raw_score = gt_val._compare_with_nested_scores(pred_val, grandchild_scores)
        else:
            raw_score = gt_val.compare(pred_val)

        object_metrics, threshold_applied_score = _classify(
            raw_score, threshold, info.clip_under_threshold
        )

        nested_details = nested_result["fields"]

        # If the nested model had no scorable fields (e.g. only unasked
        # decisions), propagate None so the parent excludes it from
        # field_scores and overall_score (#706).
        nested_similarity = (nested_result.get("overall") or {}).get("similarity_score")
        if nested_similarity is None:
            return {
                "overall": {
                    **object_metrics,
                    "similarity_score": None,
                },
                "fields": nested_details,
                "raw_similarity_score": None,
                "similarity_score": None,
                "threshold_applied_score": None,
                "weight": weight,
                "non_matches": [],
            }

        # Return structure with object-level metrics and nested field details kept separate
        return {
            "overall": {
                **object_metrics,
                "similarity_score": raw_score,
            },
            "fields": nested_details,  # Nested details available for debugging
            "raw_similarity_score": raw_score,
            "similarity_score": raw_score,
            "threshold_applied_score": threshold_applied_score,
            "weight": weight,
            "non_matches": [],  # Add empty non_matches for consistency
        }
