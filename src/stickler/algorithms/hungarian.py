"""Hungarian algorithm implementation for optimal assignment problems.

This module provides a Hungarian algorithm implementation for matching elements
between two lists, which is commonly used for evaluating list-type fields in
key information extraction tasks.
"""

import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from munkres import Munkres, make_cost_matrix

from stickler.comparators.base import BaseComparator
from stickler.comparators.structured import StructuredModelComparator
from stickler.utils.canonical import canonicalize_json
from stickler.utils.pair_warnings import Emit, hold_pair_warnings, warn_if_kept

# Memory threshold for warning in MB
HUNGARIAN_SIZE_WARNING_THRESHOLD = 10000  # Matrix size (product of dimensions)

# Total weight of the tie-break, small enough not to outrank a real difference
# between two assignments' similarity totals.
_TIE_BREAK_WEIGHT = 1e-9

# Global Munkres instance for optimization
_MUNKRES = Munkres()


class ScoreOutOfRangeError(ValueError):
    """A comparator returned a score outside 0.0 to 1.0 (#684)."""


class HungarianMatcher:
    """Hungarian algorithm matcher for optimal assignment problems.

    This class implements the Hungarian algorithm for finding the optimal assignment
    between two lists of elements, using a specified comparator to determine similarity
    between pairs of elements.
    """

    def __init__(
        self,
        comparator: Optional[Union[BaseComparator, Callable]] = None,
        size_threshold: int = HUNGARIAN_SIZE_WARNING_THRESHOLD,
        normalize_values: bool = True,
        match_threshold: float = 0.7,
        is_pair_excluded: Optional[Callable[[Any, Any], bool]] = None,
    ):
        """Initialize the Hungarian matcher.

        Args:
            comparator: Function or BaseComparator instance to determine similarity
                        between elements. If None, exact matching is used.
            size_threshold: Maximum allowable matrix size (rows*cols) before warning
            normalize_values: Whether to normalize string values before comparison
                             (convert strings to lowercase, strip whitespace, etc.)

                             Legacy, and deliberately declined on the
                             list-of-values path.
                             This predates comparators owning their own
                             normalization; since 0.7.0 they do
                             (``ExactComparator.case_sensitive``,
                             ``LevenshteinComparator._normalize``,
                             ``FuzzyComparator._normalize``), so normalizing
                             here silently overrides the comparator a field
                             declared. ``ComparisonHelper.compare_unordered_lists``
                             therefore passes ``False``. The default stays
                             ``True`` for direct callers who relied on it; do
                             not "fix" that call site back.

                             ``HungarianHelper``, which matches
                             ``List[StructuredModel]`` via
                             ``StructuredModelComparator``, still takes the
                             default: it matches whole objects rather than
                             values, so a field's declared comparator is not
                             what gets overridden. It leaves ``None`` elements
                             out before matching (#386), so the comparator
                             never sees ``""`` standing in for a missing
                             element.
            match_threshold: Minimum similarity score to consider a match as TP
            is_pair_excluded: Tells whether a pair must never be assigned, as
                          whatever its score. The pair is left unmatched, so it
                          is neither a TP nor an FD. None excludes nothing.
        """
        self.comparator = comparator or (lambda x, y: float(x == y))
        self.size_threshold = size_threshold
        self.normalize_values = normalize_values
        self.match_threshold = match_threshold
        self._tie_break_threshold: Optional[float] = None
        self.is_pair_excluded = is_pair_excluded

    def _normalize_value(self, value: Any) -> Any:
        """Normalize a value to improve string matching.

        Only reached when ``normalize_values`` is true. Note what it does
        beyond case folding: it ``str()``-coerces every primitive and maps
        ``None`` to ``""``. Both are lossy for a comparator that inspects the
        value -- ``BBoxIoUComparator`` cannot parse ``"[0, 0, 10, 10]"``, and
        the ``""`` substitution bypasses ``BaseComparator``'s ``None`` policy.
        See the ``normalize_values`` note in :meth:`__init__` for why the
        evaluator path opts out.

        Args:
            value: Value to normalize

        Returns:
            Normalized value (string for primitives, unchanged for StructuredModels)
        """
        if value is None:
            return ""

        # Don't normalize StructuredModel objects - keep them as-is
        if hasattr(value, "compare") and callable(getattr(value, "compare")):
            return value

        # Convert to string for primitive types
        value_str = str(value)

        # Strip punctuation and extra spaces if required
        if self.normalize_values:
            # Simple normalization: lowercase, strip, collapse spaces
            value_str = " ".join(value_str.lower().strip().split())
            # Remove punctuation if needed
            # This could be enhanced based on specific requirements

        return value_str

    def _prepare_lists(self, list1: Any, list2: Any) -> Tuple[List[Any], List[Any]]:
        """Prepare input values for matching.

        Handles conversion of various input types to lists and normalizes values
        if needed.

        Args:
            list1: First list or value
            list2: Second list or value

        Returns:
            Tuple of (normalized list1, normalized list2)
        """
        # Convert string representation of lists if needed
        try:
            if isinstance(list1, str) and list1.startswith("[") and list1.endswith("]"):
                import ast

                list1 = ast.literal_eval(list1)
            if isinstance(list2, str) and list2.startswith("[") and list2.endswith("]"):
                import ast

                list2 = ast.literal_eval(list2)
        except (ValueError, SyntaxError):
            # Keep original values if parsing fails
            pass

        # Ensure inputs are lists
        if not isinstance(list1, list):
            list1 = [list1]
        if not isinstance(list2, list):
            list2 = [list2]

        # Normalize values if needed
        if self.normalize_values:
            list1 = [self._normalize_value(x) for x in list1]
            list2 = [self._normalize_value(x) for x in list2]

        return list1, list2

    @staticmethod
    def _comparable_form(item: Any) -> Any:
        """Canonical form for an item no comparator can handle.

        Only reached from :meth:`_score` after a comparator raised
        ``TypeError``. A ``dict`` has no comparator: ``LevenshteinComparator``
        raises for one, and ``str(dict)`` makes key order significant. Sorted-key
        JSON removes both problems and matches what ``stickler.auto`` already
        chooses for a dict field, so the explicit and zero-config paths agree.

        Everything else passes through untouched, so :meth:`_score` re-raises
        rather than scoring: a bounding box IS a list, and a comparator that
        raises on anything but a dict has a bug worth surfacing.
        """
        if isinstance(item, dict):
            return canonicalize_json(item)
        return item

    def _score(self, item1: Any, item2: Any) -> float:
        """Score one pair, canonicalizing dicts only if the comparator refuses.

        The comparator sees the raw item first, so a dict-aware comparator keeps
        working (#277). Canonicalization is the fallback, not a pre-filter. A
        ``TypeError`` from anything but a dict pair propagates: it means a
        comparator bug, not an uncomparable value.
        """
        compare = (
            self.comparator.compare
            if hasattr(self.comparator, "compare")
            else self.comparator
        )
        try:
            return compare(item1, item2)
        except TypeError:
            if not (isinstance(item1, dict) or isinstance(item2, dict)):
                raise
            return compare(self._comparable_form(item1), self._comparable_form(item2))

    def _score_out_of_range_message(self, value: float, i: int, j: int) -> str:
        """Name the comparator that returned ``value`` for items ``i`` and ``j``.

        A ``List[Any]`` of models holds a private gate around the user's
        comparator, so the message names the inner one and says which model and
        field it sits on. The index is into the list after ``None`` items are
        dropped, which both callers do before matching, so it is said.
        """
        comparator = self.comparator
        where = ""
        inner = getattr(comparator, "_inner", None)
        if inner is not None:
            model = getattr(comparator, "_model_cls", None)
            field = getattr(comparator, "_field_name", "")
            comparator = inner
            if model is not None:
                where = (
                    f" on {model.__name__}.{field}"
                    if field
                    else f" on {model.__name__}"
                )
        name = getattr(comparator, "__name__", None) or type(comparator).__name__
        return (
            f"{name}{where} returned {value} for ground truth item {i} and "
            f"prediction item {j} (counting non-null items). A comparator's score "
            "must be a finite number between 0.0 and 1.0."
            + (
                " The score comes from a field comparator on the model, not from "
                "StructuredModelComparator itself."
                if isinstance(self.comparator, StructuredModelComparator)
                else ""
            )
        )

    def _ranking_matrix(self, similarity_matrix: np.ndarray) -> np.ndarray:
        """Similarities as the solver should rank them, ties broken."""
        if self._tie_break_threshold is None:
            return similarity_matrix

        # Imported here for the same reason as in calculate_metrics.
        from stickler.structured_object_evaluator.models.threshold_helper import (
            ThresholdHelper,
        )

        pairs = min(similarity_matrix.shape)
        above = np.vectorize(ThresholdHelper.is_above_threshold)(
            similarity_matrix, self._tie_break_threshold
        )
        # One more pair above the threshold outweighs any sum of similarities,
        # which the division by ``pairs + 1`` keeps below one.
        bonus = above * (1 + similarity_matrix / (pairs + 1))
        return similarity_matrix + bonus * (_TIE_BREAK_WEIGHT / pairs)

    def match(self, list1: Any, list2: Any) -> Tuple[List[Tuple[int, int]], np.ndarray]:
        """Find optimal assignments between two lists.

        Performs Hungarian matching to find optimal assignment between elements
        in list1 and list2, using the provided comparator to determine similarity.
        A warning about a pair is emitted only if the pair is matched.

        Args:
            list1: First list
            list2: Second list

        Returns:
            Tuple of (matched_indices, similarity_matrix) where:
                - matched_indices is list of (i, j) pairs for matches
                - similarity_matrix is the calculated similarity matrix

            An empty input on either side gives an empty list and an empty
            array. :meth:`calculate_metrics` counts on that, so it is part of
            the contract rather than an error.

        Raises:
            Exception: For other errors during matching
        """
        # Handle case of empty lists
        if not list1 or not list2:
            return [], np.array([])

        # Proceed with Hungarian matching
        try:
            # Create similarity matrix
            similarity_matrix = np.zeros((len(list1), len(list2)))

            # Fill the matrix with similarity scores, setting aside what each
            # pair warns about until it is known which pairs are kept.
            pair_warnings: Dict[Tuple[int, int], List[Emit]] = {}
            with hold_pair_warnings() as held:
                for i, item1 in enumerate(list1):
                    for j, item2 in enumerate(list2):
                        similarity_matrix[i, j] = self._score(item1, item2)
                        if held:
                            pair_warnings[i, j] = held[:]
                            held.clear()

            # Munkres does not terminate on an inf or nan cost, and a large finite
            # one hangs it too: its search for the smallest cost starts at
            # sys.maxsize, so a cost past that shrinks by at most sys.maxsize per
            # pass. Reject anything outside 0.0..1.0 before the solve, with a
            # little slack for float rounding.
            in_range = (similarity_matrix >= -1e-6) & (similarity_matrix <= 1.0 + 1e-6)
            if not in_range.all():
                i, j = np.argwhere(~in_range)[0]
                raise ScoreOutOfRangeError(
                    self._score_out_of_range_message(similarity_matrix[i, j], i, j)
                )

            # Check matrix size
            matrix_size = len(list1) * len(list2)
            if matrix_size > self.size_threshold:
                print(
                    f"[Warning] Large matrix for Hungarian algorithm: {len(list1)}x{len(list2)} = {matrix_size}"
                )

            # Convert to cost matrix for the Hungarian algorithm
            # Cost is 1 - similarity (because Hungarian minimizes cost)
            cost_matrix = make_cost_matrix(
                self._ranking_matrix(similarity_matrix), lambda x: 1 - x
            )

            # an excluded pair costs more than every allowed assignment can sum
            # to, so the solver picks one only when no allowed pairing is left,
            # and it is dropped below. Dropping it alone after an unconstrained
            # solve would give up the allowed pairing the exclusion makes room for.
            # The sentinel is derived from the allowed costs, not assumed from
            # scores in [0, 1].
            excluded_pairs = set()
            if self.is_pair_excluded is not None:
                for i, item1 in enumerate(list1):
                    for j, item2 in enumerate(list2):
                        if self.is_pair_excluded(item1, item2):
                            excluded_pairs.add((i, j))
                if excluded_pairs:
                    allowed = [
                        cost_matrix[i][j]
                        for i in range(len(list1))
                        for j in range(len(list2))
                        if (i, j) not in excluded_pairs
                    ]
                    highest = max(allowed, default=0.0)
                    spread = highest - min(allowed, default=0.0)
                    excluded_cost = highest + min(len(list1), len(list2)) * spread + 1.0
                    for i, j in excluded_pairs:
                        cost_matrix[i][j] = excluded_cost

            # Compute the optimal assignment
            matched_indices = [
                pair
                for pair in _MUNKRES.compute(cost_matrix)
                if tuple(pair) not in excluded_pairs
            ]

            # Clean up to help with memory usage
            del cost_matrix
            # Let Python's automatic garbage collection handle cleanup
            # Explicit gc.collect() was causing 97% performance overhead

        except ScoreOutOfRangeError:
            # A bad score is the caller's to fix and the message says how, so
            # it goes out alone, without a printed copy and a traceback.
            raise
        except Exception as e:
            print(f"Error in Hungarian matching: {str(e)}")
            traceback.print_exc()
            raise

        for pair in matched_indices:
            for emit in pair_warnings.get(tuple(pair), ()):
                warn_if_kept(emit)
        return matched_indices, similarity_matrix

    def calculate_metrics(self, list1: Any, list2: Any) -> dict:
        """Calculate matching metrics between two lists.

        The assignment decides what is paired. ``match_threshold`` then splits
        the paired items into TP and FD. It never puts a pair back into ``fn``
        or ``fa``, so only an item left with no partner is counted there.

        Args:
            list1: First list, typically ground truth. A bare value counts as
                a list of one, and a JSON string holding a list is parsed into
                one. Every count below is over the prepared list.
            list2: Second list, typically prediction, prepared the same way.

        Returns:
            The same nine keys for every input, empty lists included. Below,
            ``m`` and ``n`` are the two prepared lengths and ``k`` is the pair
            count, which is ``min(m, n)`` unless ``is_pair_excluded`` leaves
            pairs out.

                matched_pairs: ``k`` tuples of ``(i, j, score)``
                tp: pairs scoring at or above ``match_threshold``
                fa: predictions with no partner, ``n`` minus ``k``
                fd: pairs scoring below ``match_threshold``
                fp: the rollup ``fd`` plus ``fa``, equal to ``n`` minus ``tp``
                fn: ground truth items with no partner, ``m`` minus ``k``
                precision: ``tp / (tp + fp)``, and 1.0 if both lists are empty
                recall: ``tp / (tp + fn + fd)``, and 1.0 if list1 is empty
                f1: the harmonic mean of precision and recall

            ``recall`` follows the ``recall_with_fd=True`` convention and cannot
            be recomputed from the ``fn`` beside it: ``fd`` is in its denominator
            and not in ``fn``, so the project's default ``TP / (TP + FN)`` over
            these keys gives a different, higher number.

        Note:
            ``recall`` counts an FD against the score.
            :meth:`MetricsHelper.calculate_derived_metrics` defaults to the
            other convention, so the same counts read lower here than they do
            as ``cm_recall`` there.

            The threshold test is ``ThresholdHelper.is_above_threshold``, the
            one every classification gate listed in Meeting a Threshold uses.
            It accepts a score up to ``1e-10`` under the threshold, so
            ``0.7 + 0.1`` against ``0.8`` is a TP.

            ``match_threshold=0.0`` is used elsewhere as a capture all
            sentinel. Every score satisfies ``>= 0.0``, so ``tp`` then counts
            pairs rather than true positives and must not be read.
        """
        # Imported here so stickler.algorithms does not load the evaluator
        # package at import time; the evaluator imports this module.
        from stickler.structured_object_evaluator.models.threshold_helper import (
            ThresholdHelper,
        )

        prepared_list1, prepared_list2 = self._prepare_lists(list1, list2)
        m, n = len(prepared_list1), len(prepared_list2)

        if m == 1 and n == 1:
            # Fast path for the only assignment there can be, which skips
            # match() and the solver. #224: a one item list has to classify
            # exactly like a longer one, so this branch produces the pair and
            # stops. The counting below is then shared, not repeated.
            with hold_pair_warnings() as held:
                score = self._score(prepared_list1[0], prepared_list2[0])
            if not -1e-6 <= score <= 1.0 + 1e-6:
                raise ScoreOutOfRangeError(
                    self._score_out_of_range_message(score, 0, 0)
                )
            is_excluded = self.is_pair_excluded is not None and self.is_pair_excluded(
                prepared_list1[0], prepared_list2[0]
            )
            matched_pairs = [] if is_excluded else [(0, 0, score)]
            if matched_pairs:
                for emit in held:
                    warn_if_kept(emit)
        else:
            # An empty list needs no branch of its own. match() returns no
            # pairs for one, which is what the counting below expects.
            matched_indices, similarity_matrix = self.match(
                prepared_list1, prepared_list2
            )
            matched_pairs = [
                (i, j, similarity_matrix[i, j]) for i, j in matched_indices
            ]

        # match() assigns exactly min(m, n) pairs unless pairs are excluded. The
        # four counts below cover m + n - k items, so an item left without an
        # allowed partner lands in fn or fa. The threshold splits the pairs into
        # tp and fd. It does not un-match them, which is why a paired item never
        # reaches fn or fa.
        tp = sum(
            1
            for _, _, score in matched_pairs
            if ThresholdHelper.is_above_threshold(score, self.match_threshold)
        )
        k = len(matched_pairs)
        fd, fn, fa = k - tp, m - k, n - k
        fp = fd + fa

        # tp + fp == n and tp + fn + fd == m, so the documented rates can use
        # the two lengths as their denominators. A side with no items has
        # nothing to be right or wrong about, so its rate is 1.0.
        precision = tp / n if n else (1.0 if m == 0 else 0.0)
        recall = tp / m if m else 1.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )

        return {
            "matched_pairs": matched_pairs,
            "tp": tp,
            "fa": fa,
            "fd": fd,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    def __call__(self, list1: Any, list2: Any) -> Tuple[int, int]:
        """Legacy interface for compatibility with traditional evaluator.

        Returns only tp and fp counts, which is the format expected by the
        traditional Hungarian class.

        Args:
            list1: First list (ground truth)
            list2: Second list (prediction)

        Returns:
            Tuple of (tp, fp) counts
        """
        metrics = self.calculate_metrics(list1, list2)
        return metrics["tp"], metrics["fp"]

    def binary_compare(self, list1: Any, list2: Any) -> Tuple[int, int]:
        """Utility method for binary comparison, aliases __call__ method.

        This method supports the binary comparison interface used by other comparators
        and returns true positives and false positives as counts.

        Args:
            list1: First list (ground truth)
            list2: Second list (prediction)

        Returns:
            Tuple of (tp, fp) counts
        """
        return self.__call__(list1, list2)
