"""Base class for comparison helpers in StructuredModel comparisons."""

import inspect
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from stickler.comparators.base import BaseComparator

from .comparison_helper import ComparisonHelper, _match_non_structured_lists
from .hungarian_helper import (
    DEFAULT_MATCH_THRESHOLD,
    HungarianHelper,
    is_refused_pair,
    mixes_model_kinds,
)
from .null_helper import NullHelper
from .reporting_context import ReportingContext
from .threshold_helper import ThresholdHelper


class ComparisonHelperBase(ABC):
    """Base class for collecting and formatting comparison data in StructuredModel comparisons."""

    def __init__(self):
        self.hungarian_helper = HungarianHelper()

    @staticmethod
    def _supported_options(method, **options):
        """Pass new options only to hooks that explicitly declare them.

        A **kwargs wrapper may forward to an old-signature implementation.
        Preserve that call contract rather than treating the wrapper as opt-in.
        """
        parameters = inspect.signature(method).parameters
        return {
            name: value
            for name, value in options.items()
            if name in parameters
            and parameters[name].kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        }

    def get_match_threshold(self, obj_list: List[Any]) -> float:
        """Get the match threshold from the model class or return default.
        
        Args:
            obj_list: List of objects to extract threshold from
            
        Returns:
            Match threshold value
        """
        # The element class, read past any leading None (#322).
        element = NullHelper.first_present(obj_list)
        if element is not None and hasattr(element.__class__, "match_threshold"):
            return element.__class__.match_threshold
        return DEFAULT_MATCH_THRESHOLD

    def get_optimal_assignments(
        self, gt_list: List[Any], pred_list: List[Any],
        comparator: Optional[BaseComparator] = None,
        match_threshold: Optional[float] = None,
    ) -> tuple:
        """Get optimal assignments and matched pairs with scores.
        
        Args:
            gt_list: Ground truth list
            pred_list: Prediction list
            comparator: Field comparator for non-structured list elements.
            match_threshold: Field threshold, used to break assignment ties.
            
        Returns:
            Tuple of (assignments, matched_pairs_with_scores)
        """
        assignments = []
        matched_pairs_with_scores = []
        
        if gt_list and pred_list:
            if comparator is None:
                hungarian_info = self.hungarian_helper.get_complete_matching_info(
                    gt_list, pred_list
                )
                matched_pairs_with_scores = hungarian_info["matched_pairs"]
            else:
                # Direct helper calls use the scoring matcher.
                matched_pairs_with_scores = _match_non_structured_lists(
                    gt_list, pred_list, comparator, threshold=match_threshold
                )
            assignments = [(i, j) for i, j, _ in matched_pairs_with_scores]
            
        return assignments, matched_pairs_with_scores

    def generate_comparison_reason(self, is_match: bool, score: float, threshold: float) -> str:
        """Generate a descriptive reason for a comparison result.
        
        Args:
            is_match: Whether this is considered a match
            score: Similarity score
            threshold: Match threshold
            
        Returns:
            Descriptive reason string
        """
        return ThresholdHelper.match_reason(is_match, score, threshold)

    def serialize_object(self, obj: Any) -> Any:
        """Serialize an object, handling StructuredModel serialization.
        
        Args:
            obj: Object to serialize
            
        Returns:
            Serialized object
        """
        if obj and hasattr(obj, "model_dump"):
            return obj.model_dump()
        return obj

    def process_matched_pairs(
        self, 
        field_name: str, 
        gt_list: List[Any], 
        pred_list: List[Any],
        matched_pairs_with_scores: List[tuple],
        match_threshold: float,
        verdicts: Optional[List[bool]] = None,
        pair_results: Optional[Dict[tuple, ReportingContext]] = None,
        pair_thresholds: Optional[List[Optional[float]]] = None,
    ) -> List[Dict[str, Any]]:
        """Process matched pairs and create entries.
        
        Args:
            field_name: Name of the list field
            gt_list: Ground truth list
            pred_list: Prediction list
            matched_pairs_with_scores: List of (gt_idx, pred_idx, score) tuples
            match_threshold: Threshold for determining matches
            verdicts: Optional decisions from scoring, including its tolerance
            pair_results: Optional already-scored child results for structured lists
            pair_thresholds: Optional threshold of each pair, in place of
                ``match_threshold``. None marks a pair that was refused rather
                than compared.
            
        Returns:
            List of entries for matched pairs
        """
        entries = []
        
        for pair_index, (gt_idx, pred_idx, similarity_score) in enumerate(
            matched_pairs_with_scores
        ):
            if gt_idx < len(gt_list) and pred_idx < len(pred_list):
                gt_item = gt_list[gt_idx]
                pred_item = pred_list[pred_idx]
                
                threshold = (
                    match_threshold
                    if pair_thresholds is None
                    else pair_thresholds[pair_index]
                )
                if threshold is None:
                    is_match, reason = False, "not comparable"
                else:
                    # Determine if this is a match
                    is_match = (
                        bool(verdicts[pair_index])
                        if verdicts is not None
                        else bool(
                            ThresholdHelper.is_above_threshold(
                                similarity_score, threshold
                            )
                        )
                    )

                    # Create reason
                    reason = self.generate_comparison_reason(
                        is_match, similarity_score, threshold
                    )
                
                # Extract entries from structured model objects
                pair_result = (
                    pair_results.get((gt_idx, pred_idx)) if pair_results else None
                )
                # Helpers implementing the pre-cache abstract signature remain
                # valid extensions; only opt-in implementations receive context.
                pair_kwargs = self._supported_options(
                    self._extract_entries_from_objects, pair_result=pair_result,
                ) if pair_result is not None else {}
                extracted_entries = self._extract_entries_from_objects(
                    field_name,
                    gt_item,
                    pred_item,
                    gt_idx,
                    pred_idx,
                    is_match,
                    similarity_score,
                    reason,
                    **pair_kwargs,
                )
                entries.extend(extracted_entries)
                
        return entries

    @staticmethod
    def _required_match_failed_fields(
        idx: int,
        opposite_items: List[Any],
        vetoed_pairs: Dict[tuple, str],
        *,
        item_is_gt: bool,
    ) -> List[str]:
        """First failing ``required_match`` field per candidate, only if every present candidate was vetoed."""
        present_opp = NullHelper.present_indices(opposite_items)
        if not present_opp or not vetoed_pairs:
            return []
        failed: List[str] = []
        for opp_idx in present_opp:
            pair = (idx, opp_idx) if item_is_gt else (opp_idx, idx)
            field_name = vetoed_pairs.get(pair)
            if field_name is None:
                return []
            if field_name not in failed:
                failed.append(field_name)
        return failed

    def _unmatched_entries(
        self,
        field_name: str,
        items: List[Any],
        side: str,
        matched: set,
        opposite_items: Optional[List[Any]] = None,
        vetoed_pairs: Optional[Dict[tuple, str]] = None,
    ) -> List[Dict[str, Any]]:
        """Entries for the items of one side that no assignment matched.

        Args:
            field_name: Name of the list field
            items: The ground truth list (side "gt") or prediction list (side "pred")
            side: "gt" for False Negatives, "pred" for False Alarms
            matched: Indices of ``items`` that an assignment already used
            opposite_items: Optional candidates from the other side
            vetoed_pairs: Map of ``(gt_idx, pred_idx) -> field_name`` recorded by
                the matcher when ``required_match`` vetoed a pair

        Returns:
            List of entries, one set per present, unmatched item
        """
        is_gt = side == "gt"
        reason = (
            "false negative (unmatched ground truth)"
            if is_gt
            else "false alarm (unmatched prediction)"
        )
        tracks_required = "required_match_failed" in self._supported_options(
            self._extract_entries_from_objects, required_match_failed=[]
        )
        entries = []
        for idx, item in enumerate(items):
            # A None element is absent, so it is never an FN or FA (#386).
            if idx in matched or NullHelper.is_absent_element(item):
                continue
            extra_kwargs: Dict[str, Any] = {}
            if tracks_required and opposite_items and vetoed_pairs:
                failed = self._required_match_failed_fields(
                    idx, opposite_items, vetoed_pairs, item_is_gt=is_gt
                )
                if failed:
                    extra_kwargs["required_match_failed"] = failed
            entries.extend(
                self._extract_entries_from_objects(
                    field_name=field_name,
                    gt_object=item if is_gt else None,
                    pred_object=None if is_gt else item,
                    gt_index=idx if is_gt else None,
                    pred_index=None if is_gt else idx,
                    is_match=False,
                    similarity_score=0.0,
                    reason=reason,
                    **extra_kwargs,
                )
            )
        return entries

    def process_unmatched_gt_items(
        self,
        field_name: str,
        gt_list: List[Any],
        assignments: List[tuple],
        pred_list: Optional[List[Any]] = None,
        vetoed_pairs: Optional[Dict[tuple, str]] = None,
    ) -> List[Dict[str, Any]]:
        """Process unmatched ground truth items (False Negatives).

        Args:
            field_name: Name of the list field
            gt_list: Ground truth list
            assignments: List of (gt_idx, pred_idx) assignment pairs
            pred_list: Optional prediction list for ``required_match`` failure names
            vetoed_pairs: Optional veto map from the matcher

        Returns:
            List of entries for unmatched GT items
        """
        matched_gt_indices = set(idx for idx, _ in assignments)
        return self._unmatched_entries(
            field_name,
            gt_list,
            "gt",
            matched_gt_indices,
            opposite_items=pred_list,
            vetoed_pairs=vetoed_pairs,
        )

    def process_unmatched_pred_items(
        self,
        field_name: str,
        pred_list: List[Any],
        assignments: List[tuple],
        gt_list: Optional[List[Any]] = None,
        vetoed_pairs: Optional[Dict[tuple, str]] = None,
    ) -> List[Dict[str, Any]]:
        """Process unmatched prediction items (False Alarms).

        Args:
            field_name: Name of the list field
            pred_list: Prediction list
            assignments: List of (gt_idx, pred_idx) assignment pairs
            gt_list: Optional ground truth list for ``required_match`` failure names
            vetoed_pairs: Optional veto map from the matcher

        Returns:
            List of entries for unmatched prediction items
        """
        matched_pred_indices = set(idx for _, idx in assignments)
        return self._unmatched_entries(
            field_name,
            pred_list,
            "pred",
            matched_pred_indices,
            opposite_items=gt_list,
            vetoed_pairs=vetoed_pairs,
        )

    def process_null_cases(
        self, 
        field_name: str, 
        gt_list: List[Any], 
        pred_list: List[Any]
    ) -> List[Dict[str, Any]]:
        """Process null cases (empty lists).
        
        Args:
            field_name: Name of the field
            gt_list: Ground truth list (may be empty/None)
            pred_list: Prediction list (may be empty/None)
            
        Returns:
            List of entries for null cases
        """
        # A list of only None elements is empty (#386). Enumerating the
        # original lists keeps each present element's original index.
        gt_present = NullHelper.present(gt_list)
        pred_present = NullHelper.present(pred_list)

        # The null case is the unmatched case with no assignments.
        if not gt_present and pred_present:
            # GT is empty: every present prediction item is a False Alarm.
            return self._unmatched_entries(field_name, pred_list, "pred", set())
        if gt_present and not pred_present:
            # Prediction is empty: every present GT item is a False Negative.
            return self._unmatched_entries(field_name, gt_list, "gt", set())
        return []

    @abstractmethod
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
        """Extract entries from structured model objects. Must be implemented by subclasses.
        
        Args:
            field_name: Name of the parent list field
            gt_object: Ground truth structured model
            pred_object: Prediction structured model  
            gt_index: Index in the GT list (None for FA cases)
            pred_index: Index in the pred list (None for FN cases)
            is_match: Whether the overall objects match
            similarity_score: Overall similarity score
            reason: Overall comparison reason
            pair_result: Optional accepted child traversal from scoring
            
        Returns:
            List of entries specific to the helper type
        """
        pass

    @staticmethod
    def resolve_list_matching(model, field_name, gt_list, matching=None):
        """Resolve one fallback contract for both collectors.

        Match the dispatcher's structured-list branch. Other lists use the
        owning field's comparator and threshold, including its class gate.
        """
        from .structured_model import StructuredModel

        if matching is not None:
            return {"matching": matching}
        if isinstance(NullHelper.first_present(gt_list), StructuredModel):
            return {}
        info = model._get_comparison_info(field_name)
        return {"comparator": info.comparator, "match_threshold": info.threshold}

    def collect_list_entries(
        self, field_name: str, gt_list: List[Any], pred_list: List[Any],
        comparator: Optional[BaseComparator] = None,
        match_threshold: Optional[float] = None,
        matching: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Collect entries from a list field using the template method pattern.

        Args:
            field_name: Name of the list field
            gt_list: Ground truth list
            pred_list: Prediction list
            comparator: Field comparator for non-structured list elements.
            match_threshold: Field threshold for non-structured list elements.
            matching: Pairings and decisions already produced by scoring. When
                supplied, its list assignments and verdicts are reused.

        Returns:
            List of entries with individual information
        """
        entries = []

        if not NullHelper.present(gt_list) and not NullHelper.present(pred_list):
            return entries

        from .structured_model import StructuredModel

        vetoed_pairs: Dict[tuple, str] = {}
        if matching is not None:
            matched_pairs_with_scores = matching["pairs"]
            assignments = [(i, j) for i, j, _ in matched_pairs_with_scores]
            match_threshold = matching["threshold"]
            verdicts = matching["verdicts"]
            pair_thresholds = matching.get("pair_thresholds")
            vetoed_pairs = matching.get("vetoed_pairs") or {}
        else:
            # Direct helper callers still compute their own assignments.
            if isinstance(NullHelper.first_present(gt_list), StructuredModel):
                if comparator is not None or match_threshold is not None:
                    raise ValueError(
                        "A StructuredModel list uses its element-model matcher and "
                        "threshold; field comparator/threshold overrides are not supported"
                    )
                match_threshold = None
            # Resolve the fallback before matching. A direct collector that
            # passes only a comparator otherwise hands the matcher None, so a
            # tie is still broken by position and the pairs are classified
            # against the default afterwards.
            if match_threshold is None:
                match_threshold = self.get_match_threshold(
                    NullHelper.present(gt_list) or NullHelper.present(pred_list)
                )
            if (
                comparator is None
                and gt_list
                and pred_list
                and getattr(self.get_optimal_assignments, "__func__", None)
                is ComparisonHelperBase.get_optimal_assignments
            ):
                hungarian_info = self.hungarian_helper.get_complete_matching_info(
                    gt_list, pred_list
                )
                matched_pairs_with_scores = hungarian_info["matched_pairs"]
                assignments = [(i, j) for i, j, _ in matched_pairs_with_scores]
                vetoed_pairs = hungarian_info.get("vetoed_pairs") or {}
            else:
                assignments, matched_pairs_with_scores = self.get_optimal_assignments(
                    gt_list, pred_list, **self._supported_options(
                        self.get_optimal_assignments, comparator=comparator,
                        match_threshold=match_threshold,
                    )
                )
            verdicts = None
            pair_thresholds = None
            if comparator is None:
                mixed = mixes_model_kinds(gt_list, pred_list)
                pair_thresholds = [
                    None
                    if is_refused_pair(gt_list[i], pred_list[j], mixed=mixed)
                    else getattr(type(gt_list[i]), "match_threshold", match_threshold)
                    for i, j in assignments
                ]
            else:
                # A direct collector or legacy override has no side context.
                # Reuse the primitive scorer's classification (and tolerance).
                decisions = {}
                ComparisonHelper.unordered_list_metrics(
                    matched_pairs_with_scores, gt_list, pred_list,
                    match_threshold, matching_sink=decisions,
                )
                verdicts = decisions["verdicts"]

        entries.extend(self.process_matched_pairs(
            field_name, gt_list, pred_list, matched_pairs_with_scores,
            match_threshold, **self._supported_options(
                self.process_matched_pairs, verdicts=verdicts,
                pair_thresholds=pair_thresholds,
                pair_results=(
                    matching.get("pair_results") if matching is not None else None
                ),
            ),
        ))

        # Process unmatched ground truth items (FN)
        entries.extend(
            self.process_unmatched_gt_items(
                field_name,
                gt_list,
                assignments,
                **self._supported_options(
                    self.process_unmatched_gt_items,
                    pred_list=pred_list,
                    vetoed_pairs=vetoed_pairs,
                ),
            )
        )

        # Process unmatched prediction items (FA)
        entries.extend(
            self.process_unmatched_pred_items(
                field_name,
                pred_list,
                assignments,
                **self._supported_options(
                    self.process_unmatched_pred_items,
                    gt_list=gt_list,
                    vetoed_pairs=vetoed_pairs,
                ),
            )
        )

        return entries
