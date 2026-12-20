"""Hungarian matching helper for StructuredModel comparisons."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, List

from stickler.algorithms.hungarian import HungarianMatcher
from stickler.comparators.structured import StructuredModelComparator

from .null_helper import NullHelper

_DEFER_PAIR_WARNINGS: ContextVar[bool] = ContextVar(
    "stickler_defer_pair_warnings", default=False
)


def deferring_pair_warnings() -> bool:
    """Whether warnings about a scored pair wait for the caller's re-score.

    True while ``HungarianHelper.get_complete_matching_info`` scores and solves
    the cost matrix for a list of ``StructuredModel`` rows. The matcher scores
    every pair and keeps one per row, so a warning emitted then may describe a
    discarded pair and spend ``warn_once`` before the real one arrives (#336).
    The helper's caller scores the kept pairs again, so code that warns about a
    scored pair checks this and leaves the warning to that re-score. A bare
    ``HungarianMatcher`` does not set it, because nothing re-scores its pairs.

    A ``ContextVar`` does not carry into a worker thread unless the work is run
    in a ``contextvars.copy_context()``.
    """
    return _DEFER_PAIR_WARNINGS.get()


@contextmanager
def defer_pair_warnings() -> Iterator[None]:
    """Make :func:`deferring_pair_warnings` true for the body; see there.

    The previous value is restored on exit, including when the body raises or
    an interrupt arrives as the set returns.
    """
    previous = _DEFER_PAIR_WARNINGS.get()
    try:
        _DEFER_PAIR_WARNINGS.set(True)
        yield
    finally:
        _DEFER_PAIR_WARNINGS.set(previous)


def _fails_required_match(gt_item: Any, pred_item: Any) -> bool:
    """Whether a required field vetoes this pair; False for a non-model item."""
    fails = getattr(gt_item, "_fails_required_match", None)
    return fails is not None and fails(pred_item)


def is_unscored_gt_item(item: Any) -> bool:
    """Return True when a GT StructuredModel has no scorable fields."""
    from stickler.decisions.primitives import has_decision_fields

    if not has_decision_fields(type(item)):
        return False
    return item.compare_with(item)["overall_score"] is None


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

    def __init__(self):
        self.hungarian = HungarianMatcher(
            StructuredModelComparator(), is_pair_excluded=_fails_required_match
        )

    def get_complete_matching_info(
        self, gt_list: List[Any], pred_list: List[Any]
    ) -> Dict[str, Any]:
        """Get all Hungarian matching information in one call to eliminate redundant calculations.

        This method performs Hungarian matching once and returns all derived information,
        eliminating the need for multiple calls that recalculate the same matching.

        Warnings about scored pairs are deferred while the matrix is scored; see
        :func:`deferring_pair_warnings`. A caller that needs them must score the
        kept pairs again outside this call.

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
            }

        # Single Hungarian algorithm call - this is the only expensive operation.
        with defer_pair_warnings():
            metrics = self.hungarian.calculate_metrics(
                [gt_list[i] for i in gt_present], [pred_list[j] for j in pred_present]
            )
        matched_pairs = [
            (gt_present[i], pred_present[j], score)
            for i, j, score in metrics["matched_pairs"]
        ]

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
        from stickler.algorithms.hungarian import _MUNKRES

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
            matched_pairs = self.get_complete_matching_info(gt_list, pred_list)[
                "matched_pairs"
            ]
            return matched_pairs, unscored_flags

        with defer_pair_warnings():
            n_gt = len(gt_list)
            n_pred = len(pred_list)
            sim_matrix = [
                [self.hungarian._score(gt_list[i], pred_list[j]) for j in range(n_pred)]
                for i in range(n_gt)
            ]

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
                1e-6,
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
                    row = [sim_matrix[i][j] + asked_bonus for j in range(n_pred)]
                adj_matrix.append(row)

            max_adj = max(val for row in adj_matrix for val in row)
            cost_matrix = [[max_adj - val for val in row] for row in adj_matrix]

            excluded_pairs = set()
            if self.hungarian.is_pair_excluded is not None:
                for i, gt_item in enumerate(gt_list):
                    for j, pred_item in enumerate(pred_list):
                        if self.hungarian.is_pair_excluded(gt_item, pred_item):
                            excluded_pairs.add((i, j))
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
                for pair in _MUNKRES.compute(cost_matrix)
                if tuple(pair) not in excluded_pairs
            ]

        matched_pairs = [(i, j, sim_matrix[i][j]) for i, j in matched_indices]
        matched_pairs.sort(key=lambda pair: (pair[0], pair[1]))
        return matched_pairs, unscored_flags
