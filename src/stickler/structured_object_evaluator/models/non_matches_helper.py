"""Non-matches helper for StructuredModel comparisons."""

from typing import Any, Dict, List, Optional

from stickler.comparators.base import BaseComparator

from .comparison_helper_base import ComparisonHelperBase
from .non_match_field import NonMatchType
from .reporting_context import ReportingContext


class NonMatchesHelper(ComparisonHelperBase):
    """Helper class for collecting and formatting non-matches in StructuredModel comparisons."""

    def create_entry(
        self,
        field_name: str,
        gt_object: Any,
        pred_object: Any,
        non_match_type: str,
        object_index: int = None,
        similarity_score: float = None,
        match_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Create a non-match entry for detailed analysis.

        Args:
            field_name: Name of the field
            gt_object: Ground truth object (can be None for FA)
            pred_object: Prediction object (can be None for FN)
            non_match_type: Type of non-match ("FD", "FN", "FA")
            object_index: Optional index of the object in the list for indexed field paths
            similarity_score: Similarity score for FD entries
            match_threshold: Threshold used to explain an FD when supplied

        Returns:
            Dictionary with non-match information
        """
        return self.create_non_match_entry(
            field_name, gt_object, pred_object, non_match_type, object_index,
            similarity_score, **self._supported_options(
                self.create_non_match_entry, match_threshold=match_threshold,
            ),
        )

    def create_non_match_entry(
        self,
        field_name: str,
        gt_object: Any,
        pred_object: Any,
        non_match_type: str,
        object_index: int = None,
        similarity_score: float = None,
        match_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Create a non-match entry for detailed analysis.

        Args:
            field_name: Name of the field
            gt_object: Ground truth object (can be None for FA)
            pred_object: Prediction object (can be None for FN)
            non_match_type: Type of non-match ("FD", "FN", "FA")
            object_index: Optional index of the object in the list for indexed field paths
            similarity_score: Similarity score for FD entries
            match_threshold: Threshold used to explain an FD when supplied

        Returns:
            Dictionary with non-match information
        """
        reason = None
        if non_match_type == "FD" and similarity_score is not None:
            threshold = (
                match_threshold if match_threshold is not None
                else self.get_match_threshold([gt_object] if gt_object else [pred_object])
            )
            reason = self.generate_comparison_reason(False, similarity_score, threshold)
        return self._create_non_match_entry(
            field_name, gt_object, pred_object, non_match_type, object_index,
            similarity_score, reason,
        )

    def _create_non_match_entry(
        self, field_name, gt_object, pred_object, non_match_type,
        object_index=None, similarity_score=None, reason=None,
        required_match_failed=None,
    ):
        """Format an entry using an already-classified reason, without a threshold."""
        # Generate indexed field path if object_index provided
        indexed_field_path = (
            f"{field_name}[{object_index}]" if object_index is not None else field_name
        )

        # Map short codes to actual NonMatchType enum values
        type_mapping = {
            "FD": NonMatchType.FALSE_DISCOVERY,
            "FN": NonMatchType.FALSE_NEGATIVE,
            "FA": NonMatchType.FALSE_ALARM,
        }

        entry = {
            "field_path": indexed_field_path,
            "non_match_type": type_mapping.get(non_match_type, non_match_type),
            "ground_truth_value": self.serialize_object(gt_object),
            "prediction_value": self.serialize_object(pred_object),
        }

        # Add descriptive reason based on non-match type
        if non_match_type == "FD":
            # False Discovery: matched but below threshold
            if similarity_score is not None:
                entry["reason"] = reason or "below threshold"
                entry["similarity"] = similarity_score
                entry["similarity_score"] = similarity_score
            else:
                entry["reason"] = "below threshold"
        elif non_match_type == "FN":
            # False Negative: unmatched ground truth
            entry["reason"] = "unmatched ground truth"
            if required_match_failed:
                failed = list(required_match_failed)
                entry["required_match_failed"] = failed
                entry["reason"] = (
                    f"{entry['reason']} (required_match failed: {', '.join(failed)})"
                )
        elif non_match_type == "FA":
            # False Alarm: unmatched prediction
            entry["reason"] = "unmatched prediction"
            if required_match_failed:
                failed = list(required_match_failed)
                entry["required_match_failed"] = failed
                entry["reason"] = (
                    f"{entry['reason']} (required_match failed: {', '.join(failed)})"
                )
        else:
            entry["reason"] = "unknown non-match type"

        return entry

    def collect_list_non_matches(
        self, field_name: str, gt_list: List[Any], pred_list: List[Any],
        comparator: Optional[BaseComparator] = None,
        match_threshold: Optional[float] = None,
        matching: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Collect individual object-level non-matches from a list field.

        Args:
            field_name: Name of the list field
            gt_list: Ground truth list
            pred_list: Prediction list
            comparator: Field comparator for non-structured list elements.
            match_threshold: Field threshold for non-structured list elements.

        Returns:
            List of non-match dictionaries with individual object information
        """
        # Use base class method but filter for non-matches only
        all_entries = self.collect_list_entries(
            field_name, gt_list, pred_list, **self._supported_options(
                self.collect_list_entries, comparator=comparator,
                match_threshold=match_threshold, matching=matching,
            )
        )
        
        # Filter for non-matches only (entries where match is False or non_match_type exists)
        non_matches = []
        for entry in all_entries:
            # Check if this is a non-match entry
            if "non_match_type" in entry or (entry.get("match") is False):
                non_matches.append(entry)
                
        return non_matches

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
        required_match_failed: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Extract non-match entries from structured model objects.
        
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
            List of non-match entries
        """
        from .structured_model import StructuredModel

        if is_match:
            if isinstance(gt_object, StructuredModel) and isinstance(
                pred_object, StructuredModel
            ):
                return self._extract_field_level_non_matches(
                    field_name, gt_object, pred_object, gt_index,
                    **self._supported_options(
                        self._extract_field_level_non_matches, pair_result=pair_result,
                    ),
                )
            return []

        # Determine non-match type based on available objects
        if gt_object is None:
            non_match_type = "FA"
            object_index = pred_index
        elif pred_object is None:
            non_match_type = "FN"
            object_index = gt_index
        else:
            # Both objects exist but similarity is below threshold
            non_match_type = "FD"
            object_index = gt_index

        # Preserve custom public formatters; the built-in formatter alone can
        # consume the scorer's reason without reclassifying the pair.
        if (
            getattr(self.create_non_match_entry, "__func__", None)
            is not NonMatchesHelper.create_non_match_entry
        ):
            return [self.create_non_match_entry(
                field_name, gt_object, pred_object, non_match_type,
                object_index, similarity_score,
            )]
        entry = self._create_non_match_entry(
            field_name,
            gt_object,
            pred_object,
            non_match_type,
            object_index,
            similarity_score,
            reason=reason if non_match_type == "FD" else None,
            required_match_failed=(
                required_match_failed if non_match_type in ("FN", "FA") else None
            ),
        )
        return [entry]
    
    def _extract_field_level_non_matches(
        self, 
        field_name: str, 
        gt_object: Any, 
        pred_object: Any, 
        object_index: int,
        pair_result: Optional[ReportingContext] = None,
    ) -> List[Dict[str, Any]]:
        """Extract field-level non-matches from a threshold-passing object pair.
        
        Args:
            field_name: Name of the parent list field
            gt_object: Ground truth structured model
            pred_object: Prediction structured model  
            object_index: Index in the list
            
        Returns:
            List of field-level non-match entries
        """
        if pair_result is None:
            comparison_result = gt_object.compare_with(
                pred_object,
                document_non_matches=True,
                include_confusion_matrix=False,
            )
            nested_non_matches = comparison_result.get("non_matches", [])
        else:
            from .non_match_collector import NonMatchCollector

            nested_non_matches = NonMatchCollector(
                gt_object
            ).collect_enhanced_non_matches(
                pair_result.recursive_result, pred_object, pair_result
            )

        field_non_matches = []

        for non_match in nested_non_matches:
            indexed_field_path = (
                f"{field_name}[{object_index}].{non_match['field_path']}"
            )

            field_entry = {
                "field_path": indexed_field_path,
                "non_match_type": non_match["non_match_type"],
                "ground_truth_value": non_match["ground_truth_value"],
                "prediction_value": non_match["prediction_value"],
                "reason": non_match.get("reason", "field mismatch"),
            }

            if "similarity_score" in non_match:
                field_entry["similarity_score"] = non_match["similarity_score"]
            if "required_match_failed" in non_match:
                field_entry["required_match_failed"] = non_match[
                    "required_match_failed"
                ]

            field_non_matches.append(field_entry)

        return field_non_matches
