"""Hungarian matching helper for StructuredModel comparisons."""

from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel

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
    """Whether two lists hold both a plain model and a ``StructuredModel``.

    Read over every element of both, so neither the order of the elements nor
    the side they are on decides how the lists are compared.
    """
    from .structured_model import StructuredModel

    # By type: a long list holds few, and an isinstance test on a pydantic class
    # is slow enough to show in a cost matrix.
    models = [t for t in {*map(type, gt_list), *map(type, pred_list)} if issubclass(t, BaseModel)]
    structured = sum(issubclass(t, StructuredModel) for t in models)
    return 0 < structured < len(models)


def is_refused_pair(gt_item: Any, pred_item: Any, *, mixed: bool) -> bool:
    """Whether two list elements can never match, whatever they hold.

    Two models of different classes never do. In a list that
    :func:`mixes_model_kinds`, neither does a model and a value that is not one.
    A list of ``StructuredModel`` and scalars does not settle that pair yet.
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
    ``StructuredModel``, given only for a list that :func:`mixes_model_kinds`.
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
            elements: Scores a pair with no ``StructuredModel``, for a list that
                :func:`mixes_model_kinds`.
            threshold: The bar for a ground truth whose class sets no
                ``match_threshold``. It only breaks ties between pairings.
        """
        self._threshold = threshold
        self._pairs = _ModelPairComparator(model_cls, field_name, elements)
        # Normalizing would hand a plain model to its comparator as text.
        self._normalize = elements is None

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

        matcher = HungarianMatcher(
            self._pairs,
            normalize_values=self._normalize,
            is_pair_excluded=_is_pair_excluded,
        )
        # The bar that classifies a pair also breaks a tie between pairings.
        # Classes may set different bars, so each row has its own ground
        # truth's. One bar for the whole list would leave a tie between
        # elements with another bar to their order.
        matcher._tie_break_threshold = np.array(
            [
                [getattr(type(gt_list[i]), "match_threshold", self._threshold)]
                for i in gt_present
            ]
        )

        # Single Hungarian algorithm call - this is the only expensive operation.
        metrics = matcher.calculate_metrics(
            [gt_list[i] for i in gt_present], [pred_list[j] for j in pred_present]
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
