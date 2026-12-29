"""Field comparison collector for StructuredModel comparisons.

This module provides the FieldComparisonCollector class that handles the collection
and documentation of ALL field comparisons (both matches and non-matches) during 
structured object comparison.
"""
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from .comparison_helper import list_pair_is_one_value
from .field_comparison_helper import FieldComparisonHelper, _missing_side_reason
from .null_helper import NullHelper
from .reporting_context import ReportingContext
from .threshold_helper import ThresholdHelper

if TYPE_CHECKING:
    from .structured_model import StructuredModel


class FieldComparisonCollector:
    """Collects all field-level comparison data for detailed analysis.
    
    This class is responsible for collecting and documenting ALL field comparisons
    between compared StructuredModel instances, including both matches and non-matches.
    It provides comprehensive field-level granularity for analysis purposes.
    """

    def __init__(self, model: "StructuredModel"):
        """Initialize collector with the ground truth model.
        
        Args:
            model: The ground truth StructuredModel instance
        """
        self.model = model
        self.helper = FieldComparisonHelper()

    def collect_field_comparisons(
        self, 
        recursive_result: dict, 
        other: "StructuredModel",
        report_context: Optional[ReportingContext] = None,
    ) -> List[Dict[str, Any]]:
        """Collect all field comparisons with detailed metadata.
        
        This method walks through the recursive comparison result and collects
        ALL field comparisons (matches and non-matches) at the field level,
        providing detailed information about each comparison.
        
        Args:
            recursive_result: Result from compare_recursive containing field comparison details
            other: The predicted StructuredModel instance
            
        Returns:
            List of field comparison dictionaries with detailed information:
            [
                {
                    'expected_key': 'Agency',
                    'expected_value': 'BUYING TIME, LLC',
                    'actual_key': 'Agency',
                    'actual_value': 'BUYING TIME, LLC',
                    'match': True,
                    'score': 1.0,
                    'weighted_score': 2.0,
                    'reason': 'exact match'
                },
                {
                    'expected_key': 'LineItems[0].StartDate',
                    'expected_value': '10/22',
                    'actual_key': 'LineItems[2].StartDate',
                    'actual_value': '10/22/2016',
                    'match': False,
                    'score': 0.5,
                    'weighted_score': 0.5,
                    'reason': 'below threshold (0.5 < 1.0)'
                }
            ]
        """
        all_field_comparisons = []

        # Walk through the recursive result and collect all field comparisons
        for field_name, field_result in recursive_result.get("fields", {}).items():
            gt_val = getattr(self.model, field_name)
            pred_val = getattr(other, field_name, None)

            # A list of only None elements is empty (#386).
            gt_is_empty = isinstance(
                gt_val, list
            ) and NullHelper.is_effectively_null_for_lists(gt_val)
            pred_is_empty = isinstance(
                pred_val, list
            ) and NullHelper.is_effectively_null_for_lists(pred_val)
            both_list_or_none = all(
                v is None or isinstance(v, list) for v in (gt_val, pred_val)
            )
            at_least_one_list = isinstance(gt_val, list) or isinstance(pred_val, list)

            # A list read as one value, such as a box, is one row from the
            # value branch below, also against an absent side (#635).
            scored_as_one_value = list_pair_is_one_value(
                self.model.__class__,
                field_name,
                self.model._get_comparison_info(field_name).comparator,
                gt_val,
                pred_val,
            )
            # Handle null list cases (None vs populated list matches [] vs populated list).
            # An empty list against a value that is not a list is one pair, as scoring
            # counted it, and has no items to list.
            if (
                not scored_as_one_value
                and both_list_or_none
                and at_least_one_list
                and (gt_val is None or gt_is_empty or pred_val is None or pred_is_empty)
                and not field_result.get("not_comparable")
            ):
                # GT empty/None, pred has items → use helper for FA entries (and vice versa)
                null_comparisons = self.helper.process_null_cases(
                    field_name, gt_val, pred_val
                )
                all_field_comparisons.extend(null_comparisons)

            elif (
                not scored_as_one_value
                and isinstance(gt_val, list)
                and isinstance(pred_val, list)
            ):
                # Use FieldComparisonHelper for primitive list collection
                matching_kwargs = self.helper.resolve_list_matching(
                    self.model, field_name, gt_val,
                    report_context.lists.get(field_name) if report_context else None,
                )
                list_comparisons = self.helper.collect_list_entries(
                    field_name, gt_val, pred_val, **self.helper._supported_options(
                        self.helper.collect_list_entries, **matching_kwargs,
                    )
                )
                all_field_comparisons.extend(list_comparisons)

            else:
                from .structured_model import StructuredModel
                # Handle nested StructuredModel objects for detailed field comparison collection
                if (
                    isinstance(gt_val, StructuredModel)
                    and isinstance(pred_val, StructuredModel)
                    and "fields" in field_result
                    and not field_result.get("not_comparable")
                ):
                    # Recursively collect field comparisons from nested objects
                    nested_collector = FieldComparisonCollector(gt_val)
                    nested_comparisons = nested_collector.collect_field_comparisons(
                        field_result, pred_val,
                        report_context.children.get(field_name) if report_context else None,
                    )
                    # Prefix nested field paths with the parent field name
                    for nested_comp in nested_comparisons:
                        nested_comp["expected_key"] = (
                            f"{field_name}.{nested_comp['expected_key']}"
                        )
                        if nested_comp["actual_key"] is not None:
                            nested_comp["actual_key"] = (
                                f"{field_name}.{nested_comp['actual_key']}"
                            )
                        all_field_comparisons.append(nested_comp)

                # Create field-level comparison entries for primitive fields
                else:
                    # Extract comparison details from field_result
                    raw_score = field_result.get("raw_similarity_score", 0.0)
                    threshold_score = field_result.get("threshold_applied_score", raw_score)
                    weight = field_result.get("weight", 1.0)
                    weighted_score = threshold_score * weight

                    # Determine if this is a match based on threshold. A pair the
                    # dispatcher could not compare is already judged: one FD at
                    # 0.0. Reading that 0.0 as a score would call it a match at a
                    # threshold of 0.0, where the confusion matrix says FD (#509).
                    info = self.model._get_comparison_info(field_name)
                    if field_result.get("not_comparable"):
                        is_match = False
                        reason = "not comparable"
                    else:
                        is_match = bool(
                            ThresholdHelper.is_above_threshold(raw_score, info.threshold)
                        )

                        reason = ThresholdHelper.match_reason(
                            is_match, raw_score, info.threshold
                        )
                    
                    # Use scoring's float-NaN-as-missing rule without changing the displayed values.
                    missing_reason = _missing_side_reason(gt_val, pred_val)
                    if scored_as_one_value:
                        # A list with no present element (`[]`, `[None]`) is a
                        # missing box, as `None` is, which is what scoring
                        # counted (#386).
                        missing_reason = _missing_side_reason(
                            None if gt_is_empty else gt_val,
                            None if pred_is_empty else pred_val,
                        )
                    if missing_reason is not None:
                        reason = missing_reason
                        is_match = False
                        raw_score = 0.0
                        weighted_score = 0.0

                    entry = {
                        "expected_key": field_name,
                        "expected_value": gt_val,
                        "actual_key": field_name,
                        "actual_value": pred_val,
                        "match": is_match,
                        "score": raw_score,
                        "weighted_score": weighted_score,
                        "reason": reason
                    }
                    all_field_comparisons.append(entry)

        return all_field_comparisons
