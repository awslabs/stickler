"""Field comparison helper for StructuredModel comparisons."""

from typing import Any, Dict, List, Optional

from .comparison_helper_base import ComparisonHelperBase
from .null_helper import NullHelper
from .reporting_context import ReportingContext
from .threshold_helper import ThresholdHelper


def _missing_side_reason(gt_val: Any, pred_val: Any) -> Optional[str]:
    """Reason text when exactly one side is missing, otherwise None.

    ``""``, ``{}`` and a float NaN count as missing, as they do in scoring; the
    displayed values are not changed.
    """
    gt_missing = NullHelper.is_effectively_null_for_primitives(gt_val)
    pred_missing = NullHelper.is_effectively_null_for_primitives(pred_val)
    if pred_missing and not gt_missing:
        return "false negative (unmatched ground truth)"
    if gt_missing and not pred_missing:
        return "false alarm (unmatched prediction)"
    return None


class FieldComparisonHelper(ComparisonHelperBase):
    """Helper class for collecting and formatting field comparisons in StructuredModel comparisons."""

    def create_field_comparison_entry(
        self,
        expected_key: str,
        expected_value: Any,
        actual_key: str,
        actual_value: Any,
        match: bool,
        score: float,
        weighted_score: float,
        reason: str,
    ) -> Dict[str, Any]:
        """Create a field comparison entry for detailed analysis.

        Args:
            expected_key: Ground truth field key/path
            expected_value: Ground truth field value
            actual_key: Predicted field key/path (can be None for FN)
            actual_value: Predicted field value (can be None for FN)
            match: Whether this comparison is considered a match
            score: Raw similarity score
            weighted_score: Score multiplied by field weight
            reason: Descriptive reason for the match/no-match result

        Returns:
            Dictionary with field comparison information
        """
        # Handle StructuredModel serialization
        expected_value = self.serialize_object(expected_value)
        actual_value = self.serialize_object(actual_value)

        entry = {
            "expected_key": expected_key,
            "expected_value": expected_value,
            "actual_key": actual_key,
            "actual_value": actual_value,
            "match": match,
            "score": score,
            "weighted_score": weighted_score,
            "reason": reason,
        }

        return entry

    def _extract_entries_from_objects(
        self, 
        field_name: str, 
        gt_object: Any, 
        pred_object: Any, 
        gt_index: Optional[int],
        pred_index: Optional[int],
        is_match: bool,
        similarity_score: float,
        reason: str,
        pair_result: Optional[ReportingContext] = None,
    ) -> List[Dict[str, Any]]:
        """Extract field-level comparisons from structured model objects.
        
        Args:
            field_name: Name of the parent list field
            gt_object: Ground truth structured model
            pred_object: Prediction structured model  
            gt_index: Index in the GT list (None for FA cases)
            pred_index: Index in the pred list (None for FN cases)
            is_match: Whether the overall objects match
            similarity_score: Overall similarity score
            reason: Overall comparison reason
            
        Returns:
            List of field-level comparison entries
        """
        from .structured_model import StructuredModel
        
        # Only threshold-passing structured pairs represent the same object and
        # may expose leaf comparisons.
        if (
            is_match
            and isinstance(gt_object, StructuredModel)
            and isinstance(pred_object, StructuredModel)
        ):
            expected_prefix = (
                f"{field_name}[{gt_index}]"
                if gt_index is not None
                else f"{field_name}[]"
            )
            actual_prefix = (
                f"{field_name}[{pred_index}]" if pred_index is not None else None
            )

            # Reuse the child traversal already computed during list scoring,
            # delegating to FieldComparisonCollector so raw scores and nested
            # lists/objects expand the same way as at top level (#418).
            if pair_result is not None:
                context = pair_result
            elif type(gt_object).compare_with is StructuredModel.compare_with:
                from .comparison_engine import ComparisonEngine

                context = ReportingContext()
                ComparisonEngine(gt_object).compare_with(
                    pred_object, _report_context=context
                )
            else:
                # Preserve custom compare_with overrides, which may not expose
                # an internal traversal for report reuse.
                comparison_result = gt_object.compare_with(
                    pred_object,
                    document_non_matches=False,
                    include_confusion_matrix=False,
                )
                field_scores = comparison_result.get("field_scores", {})
                field_comparisons = []

                for nested_field_name, field_score in field_scores.items():
                    gt_nested_val = getattr(gt_object, nested_field_name, None)
                    pred_nested_val = getattr(pred_object, nested_field_name, None)

                    info = gt_object._get_comparison_info(nested_field_name)
                    field_is_match = ThresholdHelper.is_above_threshold(
                        field_score, info.threshold
                    )
                    field_reason = self.generate_comparison_reason(
                        field_is_match, field_score, info.threshold
                    )

                    # Keep scoring's decision on a missing value when formatting child fields.
                    missing_reason = _missing_side_reason(gt_nested_val, pred_nested_val)
                    if missing_reason is not None:
                        field_reason = missing_reason
                        field_is_match = False
                        field_score = 0.0

                    field_comparisons.append(
                        self.create_field_comparison_entry(
                            expected_key=f"{expected_prefix}.{nested_field_name}",
                            expected_value=gt_nested_val,
                            actual_key=(
                                f"{actual_prefix}.{nested_field_name}"
                                if actual_prefix is not None
                                else None
                            ),
                            actual_value=pred_nested_val,
                            match=field_is_match,
                            score=field_score,
                            weighted_score=field_score * info.weight,
                            reason=field_reason,
                        )
                    )

                return field_comparisons

            from .field_comparison_collector import FieldComparisonCollector

            nested_comparisons = FieldComparisonCollector(
                gt_object
            ).collect_field_comparisons(
                context.recursive_result, pred_object, context
            )
            return [
                self.create_field_comparison_entry(
                    expected_key=f"{expected_prefix}.{nested_comp['expected_key']}",
                    expected_value=nested_comp["expected_value"],
                    actual_key=(
                        f"{actual_prefix}.{nested_comp['actual_key']}"
                        if actual_prefix is not None
                        and nested_comp.get("actual_key") is not None
                        else None
                    ),
                    actual_value=nested_comp["actual_value"],
                    match=nested_comp["match"],
                    score=nested_comp["score"],
                    weighted_score=nested_comp["weighted_score"],
                    reason=nested_comp["reason"],
                )
                for nested_comp in nested_comparisons
            ]
        
        else:
            # Primitive items and threshold-rejected or unmatched structured
            # objects remain atomic.
            expected_key = f"{field_name}[{gt_index}]" if gt_index is not None else f"{field_name}[]"
            actual_key = f"{field_name}[{pred_index}]" if pred_index is not None else None
            
            
            return [self.create_field_comparison_entry(
                expected_key=expected_key,
                expected_value=gt_object,
                actual_key=actual_key,
                actual_value=pred_object,
                match=is_match,
                score=similarity_score,
                weighted_score=similarity_score, # No weight score for primitive lists
                reason=reason
            )]
