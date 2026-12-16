"""Non-match collector for StructuredModel comparisons.

This module provides the NonMatchCollector class that handles the collection
and documentation of non-matching fields during structured object comparison.
"""

from typing import TYPE_CHECKING, Any, Dict, List, Optional

from .comparison_helper import list_pair_is_one_value
from .non_match_field import NonMatchType
from .non_matches_helper import NonMatchesHelper
from .reporting_context import ReportingContext
from .threshold_helper import ThresholdHelper

if TYPE_CHECKING:
    from .structured_model import StructuredModel


class NonMatchCollector:
    """Collects non-matching fields during comparison for detailed analysis.
    
    This class is responsible for collecting and documenting fields that don't
    match between compared StructuredModel instances. It provides two collection
    methods:
    - collect_enhanced_non_matches: Object-level granularity for list fields
    - collect_non_matches: Field-level granularity (legacy format)
    """

    def __init__(self, model: "StructuredModel"):
        """Initialize collector with the ground truth model.
        
        Args:
            model: The ground truth StructuredModel instance
        """
        self.model = model
        self.helper = NonMatchesHelper()

    def collect_enhanced_non_matches(
        self, 
        recursive_result: dict, 
        other: "StructuredModel",
        report_context: Optional[ReportingContext] = None,
    ) -> List[Dict[str, Any]]:
        """Collect enhanced non-matches with object-level granularity.
        
        This method walks through the recursive comparison result and collects
        non-matches at the object level for list fields, providing more detailed
        information about which specific objects in lists don't match.
        
        Args:
            recursive_result: Result from compare_recursive containing field comparison details
            other: The predicted StructuredModel instance
            
        Returns:
            List of non-match dictionaries with enhanced object-level information
        """
        all_non_matches = []

        # Walk through the recursive result and collect non-matches
        for field_name, field_result in recursive_result.get("fields", {}).items():
            gt_val = getattr(self.model, field_name)
            pred_val = getattr(other, field_name, None)
            
            # Import here to avoid circular dependency
            from .structured_model import StructuredModel
            # A list read as one value, such as a box, is one row from the
            # value branch below, also against an absent side (#635).
            scored_as_one_value = list_pair_is_one_value(
                self.model.__class__,
                field_name,
                self.model._get_comparison_info(field_name).comparator,
                gt_val,
                pred_val,
            )
            # Handle null list cases
            if (
                not scored_as_one_value
                and (gt_val is None or (isinstance(gt_val, list) and len(gt_val) == 0))
                and isinstance(pred_val, list)
                and len(pred_val) > 0
            ):
                # GT empty, pred has items → use helper for FA entries
                null_non_matches = self.helper.process_null_cases(
                    field_name, gt_val, pred_val
                )
                all_non_matches.extend(null_non_matches)

            elif (
                not scored_as_one_value
                and isinstance(gt_val, list)
                and len(gt_val) > 0
                and (
                    pred_val is None
                    or (isinstance(pred_val, list) and len(pred_val) == 0)
                )
            ):
                # GT has items, pred empty → use helper for FN entries
                null_non_matches = self.helper.process_null_cases(
                    field_name, gt_val, pred_val
                )
                all_non_matches.extend(null_non_matches)

            elif (
                not scored_as_one_value
                and isinstance(gt_val, list)
                and isinstance(pred_val, list)
            ):
                matching_kwargs = self.helper.resolve_list_matching(
                    self.model, field_name, gt_val,
                    report_context.lists.get(field_name) if report_context else None,
                )
                object_non_matches = self.helper.collect_list_non_matches(
                    field_name, gt_val, pred_val, **self.helper._supported_options(
                        self.helper.collect_list_non_matches, **matching_kwargs,
                    )
                )
                all_non_matches.extend(object_non_matches)

            else:
                # Use existing field-level logic for non-list fields
                # Extract metrics from field result to determine non-match type
                if isinstance(field_result, dict) and "overall" in field_result:
                    metrics = field_result["overall"]
                elif isinstance(field_result, dict):
                    metrics = field_result
                else:
                    continue  # Skip if we can't extract metrics

                # Handle nested StructuredModel objects for detailed non-match collection
                if (
                    isinstance(gt_val, StructuredModel)
                    and isinstance(pred_val, StructuredModel)
                    and "fields" in field_result
                ):
                    # Recursively collect non-matches from nested objects
                    nested_collector = NonMatchCollector(gt_val)
                    nested_non_matches = nested_collector.collect_enhanced_non_matches(
                        field_result, pred_val,
                        report_context.children.get(field_name) if report_context else None,
                    )
                    # Prefix nested field paths with the parent field name
                    for nested_nm in nested_non_matches:
                        nested_nm["field_path"] = (
                            f"{field_name}.{nested_nm['field_path']}"
                        )
                        all_non_matches.append(nested_nm)

                # Create field-level non-match entries based on metrics (legacy format for backward compatibility)
                elif metrics.get("fa", 0) > 0:  # False Alarm
                    entry = {
                        "field_path": field_name,
                        "non_match_type": NonMatchType.FALSE_ALARM,  # Use enum value
                        "ground_truth_value": gt_val,
                        "prediction_value": pred_val,
                        "details": {"reason": "unmatched prediction"},
                    }
                    all_non_matches.append(entry)
                elif metrics.get("fn", 0) > 0:  # False Negative
                    entry = {
                        "field_path": field_name,
                        "non_match_type": NonMatchType.FALSE_NEGATIVE,  # Use enum value
                        "ground_truth_value": gt_val,
                        "prediction_value": pred_val,
                        "details": {"reason": "unmatched ground truth"},
                    }
                    all_non_matches.append(entry)
                elif metrics.get("fd", 0) > 0:  # False Discovery
                    similarity = field_result.get("raw_similarity_score")
                    entry = {
                        "field_path": field_name,
                        "non_match_type": NonMatchType.FALSE_DISCOVERY,  # Use enum value
                        "ground_truth_value": gt_val,
                        "prediction_value": pred_val,
                        "similarity_score": similarity,
                        "details": {"reason": "below threshold"},
                    }
                    if field_result.get("not_comparable", False):
                        entry["details"]["reason"] = "not comparable"
                    elif similarity is not None:
                        info = self.model._get_comparison_info(field_name)
                        entry["details"]["reason"] = ThresholdHelper.match_reason(
                            False, similarity, info.threshold
                        )
                    all_non_matches.append(entry)

        return all_non_matches
