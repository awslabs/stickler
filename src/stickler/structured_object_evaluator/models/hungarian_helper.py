"""Hungarian matching helper for StructuredModel comparisons."""

from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel

from stickler.algorithms.assignment import solve_assignment
from stickler.algorithms.hungarian import HungarianMatcher
from stickler.comparators.base import BaseComparator
from stickler.comparators.structured import StructuredModelComparator

from .null_helper import NullHelper

DEFAULT_MATCH_THRESHOLD = 0.7


def _fails_required_match(gt_item: Any, pred_item: Any) -> bool:
    """Whether a required field vetoes this pair; False for a non-model item."""
    fails = getattr(gt_item, "_fails_required_match", None)
    return fails is not None and fails(pred_item)


def is_plain_model(value: Any) -> bool:
    """Whether a value is a pydantic model that is NOT a ``StructuredModel``.

    A ``StructuredModel`` also passes ``isinstance(v, BaseModel)``, and it is
    scored by recursion rather than by the field's comparator.
    """
    from .structured_model import StructuredModel

    return isinstance(value, BaseModel) and not isinstance(value, StructuredModel)


def mixes_model_kinds(gt_list: List[Any], pred_list: List[Any]) -> bool:
    """Whether two lists hold a ``StructuredModel`` beside anything else.

    Anything else is a plain model or a value that is not a model at all, such
    as a string or another scalar (#685). Read over every element of both, so
    neither the order of the elements nor the side they are on decides how the
    lists are compared. A ``None`` element is absent, not a scalar.
    """
    from .structured_model import StructuredModel

    # By type: a long list holds few, and an isinstance test on a pydantic class
    # is slow enough to show in a cost matrix.
    types = {*map(type, gt_list), *map(type, pred_list)} - {type(None)}
    models = [t for t in types if issubclass(t, BaseModel)]
    structured = sum(issubclass(t, StructuredModel) for t in models)
    if not structured:
        return False
    return structured < len(models) or len(types) > len(models)


def is_refused_pair(gt_item: Any, pred_item: Any, *, mixed: bool) -> bool:
    """Whether two list elements can never match, whatever they hold.

    Two models of different classes never do. In a list that
    :func:`mixes_model_kinds`, neither does a model and a value that is not one,
    such as a scalar beside a ``StructuredModel`` (#685).
    """
    if type(gt_item) is type(pred_item):
        return False
    gt_is_model = isinstance(gt_item, BaseModel)
    pred_is_model = isinstance(pred_item, BaseModel)
    if gt_is_model and pred_is_model:
        return True
    return mixed and gt_is_model != pred_is_model


class _ModelPairComparator(StructuredModelComparator):
    """Pairing similarity of two elements of a list of models.

    Two ``StructuredModel`` of one class score by ``compare()``, and a refused
    pair 0.0. ``elements`` is the comparator for a pair with no
    ``StructuredModel`` (a plain model or a scalar), given only for a list that
    :func:`mixes_model_kinds`.
    """

    def __init__(
        self,
        model_cls: Any = None,
        field_name: str = "",
        elements: Optional[BaseComparator] = None,
    ):
        super().__init__()
        self._owner = model_cls
        self._field = field_name
        self._elements = elements

    def _compare(self, model1: Any, model2: Any) -> float:
        mixed = self._elements is not None
        if is_refused_pair(model1, model2, mixed=mixed):
            if self._field:
                from .configuration_helper import ConfigurationHelper

                # Asked only for its warning, which names the field.
                ConfigurationHelper.values_are_same_model_class(
                    self._owner, self._field, model1, model2
                )
            return 0.0
        # By `compare_with`, so a plain model that scores itself still does.
        if mixed and not hasattr(model1, "compare_with"):
            return self._elements.compare(model1, model2)
        return super()._compare(model1, model2)


def is_unscored_gt_item(item: Any) -> bool:
    """Return True when a GT StructuredModel has no scorable fields."""
    from stickler.decisions.primitives import has_decision_fields

    if not has_decision_fields(type(item)):
        return False
    result = item.compare_with(item)
    return bool(result.get("unscored") or result["overall_score"] is None)


def partition_scored_pairs(
    threshold_corrected_pairs: List[Any],
    gt_list: List[Any],
    pred_list: List[Any],
    unscored_flags: List[bool],
) -> tuple:
    """Separate scorable pairs from unscored matched/unasked-GT items."""
    unscored_gt_indices = set()
    unscored_pred_indices = set()
    scoring_pairs = []

    for gt_idx, pred_idx, score in threshold_corrected_pairs:
        if score is None:
            unscored_gt_indices.add(gt_idx)
            unscored_pred_indices.add(pred_idx)
        else:
            scoring_pairs.append((gt_idx, pred_idx, score))

    matched_gt_indices = {gt_idx for gt_idx, _, _ in threshold_corrected_pairs}
    for idx, is_unscored in enumerate(unscored_flags):
        if idx not in matched_gt_indices and is_unscored:
            unscored_gt_indices.add(idx)

    scoring_gt_list = [
        item for idx, item in enumerate(gt_list) if idx not in unscored_gt_indices
    ]
    scoring_pred_list = [
        item for idx, item in enumerate(pred_list) if idx not in unscored_pred_indices
    ]
    return scoring_pairs, scoring_gt_list, scoring_pred_list, unscored_gt_indices


class HungarianHelper:
    """Helper class for Hungarian matching operations with StructuredModel objects."""

    def __init__(
        self,
        model_cls: Any = None,
        field_name: str = "",
        elements: Optional[BaseComparator] = None,
        threshold: float = DEFAULT_MATCH_THRESHOLD,
    ):
        """Set how the pairs of one list field are scored.

        Args:
            model_cls: The model that owns the field, named in a warning.
            field_name: The field. Without it, a pair of different classes
                still scores 0.0 but does not warn.
            elements: Scores a pair with no ``StructuredModel`` (a plain model
                or a scalar), for a list that :func:`mixes_model_kinds`.
            threshold: The bar for a ground truth whose class sets no
                ``match_threshold``. It only breaks ties between pairings.
        """
        self._threshold = threshold
        self._pairs = _ModelPairComparator(model_cls, field_name, elements)
        # Normalizing would hand a plain model to its comparator as text.
        self._normalize = elements is None

    def _matcher(self, gt_items: List[Any]) -> HungarianMatcher:
        """The matcher for ``gt_items``, one row each, with ties broken."""
        matcher = HungarianMatcher(
            self._pairs,
            normalize_values=self._normalize,
            is_pair_excluded=_fails_required_match,
        )
        # The bar that classifies a pair also breaks a tie between pairings.
        # Classes may set different bars, so each row has its own ground
        # truth's. One bar for the whole list would leave a tie between
        # elements with another bar to their order.
        matcher._tie_break_threshold = np.array(
            [
                [getattr(type(item), "match_threshold", self._threshold)]
                for item in gt_items
            ]
        )
        return matcher

    def get_complete_matching_info(
        self, gt_list: List[Any], pred_list: List[Any]
    ) -> Dict[str, Any]:
        """Get all Hungarian matching information in one call to eliminate redundant calculations.

        This method performs Hungarian matching once and returns all derived information,
        eliminating the need for multiple calls that recalculate the same matching.

        Args:
            gt_list: Ground truth list
            pred_list: Prediction list

        Returns:
            Dictionary containing:
            - matched_pairs: List of tuples (gt_idx, pred_idx, similarity_score)
            - assignments: List of tuples (gt_idx, pred_idx) without scores
            - unmatched_gt_indices: List of unmatched ground truth indices
            - unmatched_pred_indices: List of unmatched prediction indices
            - matched_gt_indices: Set of matched ground truth indices
            - matched_pred_indices: Set of matched prediction indices
        """
        # A None element is absent (#386): only present elements are matched,
        # and indices are mapped back to the caller's lists so reports keep
        # each element's original position. An absent element is neither
        # matched nor unmatched.
        gt_present = NullHelper.present_indices(gt_list)
        pred_present = NullHelper.present_indices(pred_list)

        if not gt_present or not pred_present:
            return {
                "matched_pairs": [],
                "assignments": [],
                "unmatched_gt_indices": gt_present,
                "unmatched_pred_indices": pred_present,
                "matched_gt_indices": set(),
                "matched_pred_indices": set(),
                "vetoed_pairs": {},
            }

        gt_items = [gt_list[i] for i in gt_present]
        # Record the first failing required_match field during exclusion so
        # non-match reporting never re-runs comparators skipped by the veto.
        vetoed_by_obj: Dict[tuple, str] = {}

        def _is_pair_excluded(gt_item: Any, pred_item: Any) -> bool:
            first_failure = getattr(gt_item, "_first_failed_required_match", None)
            if first_failure is not None:
                field_name = first_failure(pred_item)
                if field_name is not None:
                    vetoed_by_obj[(id(gt_item), id(pred_item))] = field_name
                    return True
                return False
            return _fails_required_match(gt_item, pred_item)

        matcher = self._matcher(gt_items)
        matcher.is_pair_excluded = _is_pair_excluded

        # Single Hungarian algorithm call - this is the only expensive operation.
        metrics = matcher.calculate_metrics(
            gt_items, [pred_list[j] for j in pred_present]
        )
        matched_pairs = [
            (gt_present[i], pred_present[j], score)
            for i, j, score in metrics["matched_pairs"]
        ]
        vetoed_pairs = {
            (i, j): vetoed_by_obj[(id(gt_list[i]), id(pred_list[j]))]
            for i in gt_present
            for j in pred_present
            if (id(gt_list[i]), id(pred_list[j])) in vetoed_by_obj
        }

        # Derive all other information from this single result
        assignments = [(i, j) for i, j, _ in matched_pairs]
        matched_gt_indices = {i for i, _, _ in matched_pairs}
        matched_pred_indices = {j for _, j, _ in matched_pairs}

        unmatched_gt_indices = [i for i in gt_present if i not in matched_gt_indices]
        unmatched_pred_indices = [
            j for j in pred_present if j not in matched_pred_indices
        ]

        return {
            "matched_pairs": matched_pairs,
            "assignments": assignments,
            "unmatched_gt_indices": unmatched_gt_indices,
            "unmatched_pred_indices": unmatched_pred_indices,
            "matched_gt_indices": matched_gt_indices,
            "matched_pred_indices": matched_pred_indices,
            "vetoed_pairs": vetoed_pairs,
        }

    def get_scorable_first_matching_info(
        self, gt_list: List[Any], pred_list: List[Any]
    ) -> tuple[List[Any], List[bool]]:
        """Match scorable GT items before unasked-only GT items (#706).

        Uses a single Hungarian solve where scorable GT rows strictly dominate
        unasked-only GT rows (even at 0.0 similarity), while unasked-only GT
        rows still break ties among predictions that scorable rows are
        indifferent between. Returns ``(matched_pairs, unscored_flags)`` with
        original unscaled similarity scores.
        """
        unscored_flags = [is_unscored_gt_item(item) for item in gt_list]
        if not gt_list or not pred_list:
            return [], unscored_flags

        scorable_gt_indices = [
            idx for idx, is_unscored in enumerate(unscored_flags) if not is_unscored
        ]
        unscored_gt_indices = [
            idx for idx, is_unscored in enumerate(unscored_flags) if is_unscored
        ]

        if not unscored_gt_indices or not scorable_gt_indices:
            info = self.get_complete_matching_info(gt_list, pred_list)
            self._vetoed_pairs = info["vetoed_pairs"]
            return info["matched_pairs"], unscored_flags

        n_gt = len(gt_list)
        n_pred = len(pred_list)
        scores = self._matcher(gt_list).match(gt_list, pred_list)[1]
        sim_matrix = scores.tolist()
        # Asked rows are ranked as they would be without the unasked ones, so
        # adding an unasked item cannot change how a tie between them breaks.
        ranking = self._matcher([gt_list[i] for i in scorable_gt_indices])
        ranked = dict(
            zip(
                scorable_gt_indices,
                ranking._ranking_matrix(scores[scorable_gt_indices]).tolist(),
            )
        )

        asked_vals = [
            sim_matrix[i][j] for i in scorable_gt_indices for j in range(n_pred)
        ]
        unasked_vals = [
            sim_matrix[i][j] for i in unscored_gt_indices for j in range(n_pred)
        ]

        # Round asked values so floating-point noise (e.g. 1e-16) does not
        # collapse `scale` below float precision in `cost_matrix`.
        distinct_asked = sorted({round(v, 9) for v in asked_vals})
        min_pos_diff = (
            min(b - a for a, b in zip(distinct_asked, distinct_asked[1:]))
            if len(distinct_asked) >= 2
            else 1.0
        )

        asked_min = min(asked_vals)
        unasked_min = min(unasked_vals)
        unasked_max = max(unasked_vals)
        unasked_span = max(1.0, unasked_max - unasked_min)

        # Scale unasked rows so their combined spread is at most half of
        # the smallest positive asked difference, and shift asked rows so
        # even the lowest asked score beats all unasked rows combined.
        scale = min(
            1e-12,  # below the tie-break added to the asked rows
            min_pos_diff / (2.0 * len(unscored_gt_indices) * unasked_span),
        )
        max_unasked_contrib = len(unscored_gt_indices) * unasked_span * scale
        asked_bonus = max_unasked_contrib - asked_min + 1.0

        adj_matrix = []
        for i in range(n_gt):
            if unscored_flags[i]:
                row = [
                    (sim_matrix[i][j] - unasked_min) * scale for j in range(n_pred)
                ]
            else:
                row = [ranked[i][j] + asked_bonus for j in range(n_pred)]
            adj_matrix.append(row)

        max_adj = max(val for row in adj_matrix for val in row)
        cost_matrix = [[max_adj - val for val in row] for row in adj_matrix]

        vetoed_pairs: Dict[tuple, str] = {}
        excluded_pairs = set()
        for i, gt_item in enumerate(gt_list):
            for j, pred_item in enumerate(pred_list):
                first_failure = getattr(gt_item, "_first_failed_required_match", None)
                if first_failure is not None:
                    field_name = first_failure(pred_item)
                    if field_name is not None:
                        vetoed_pairs[(i, j)] = field_name
                        excluded_pairs.add((i, j))
                elif _fails_required_match(gt_item, pred_item):
                    excluded_pairs.add((i, j))
        self._vetoed_pairs = vetoed_pairs
        if excluded_pairs:
            allowed = [
                cost_matrix[i][j]
                for i in range(n_gt)
                for j in range(n_pred)
                if (i, j) not in excluded_pairs
            ]
            highest = max(allowed, default=0.0)
            spread = highest - min(allowed, default=0.0)
            excluded_cost = highest + min(n_gt, n_pred) * spread + 1.0
            for i, j in excluded_pairs:
                cost_matrix[i][j] = excluded_cost

        matched_indices = [
            pair
            for pair in solve_assignment(cost_matrix)
            if tuple(pair) not in excluded_pairs
        ]

        matched_pairs = [(i, j, sim_matrix[i][j]) for i, j in matched_indices]
        matched_pairs.sort(key=lambda pair: (pair[0], pair[1]))
        return matched_pairs, unscored_flags
