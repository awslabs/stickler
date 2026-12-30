"""Comparison helper for StructuredModel field comparison operations.

This module provides utilities for comparing fields, lists, and nested structures
within StructuredModel instances.
"""

import collections.abc
import datetime
import decimal
import enum
import typing
import uuid
from typing import Any, Dict, List, Optional, get_args, get_origin

from pydantic import BaseModel

from stickler.comparators.base import BaseComparator
from stickler.comparators.exact import ExactComparator

from .hungarian_helper import (
    HungarianHelper,
    is_plain_model,
    is_refused_pair,
    mixes_model_kinds,
    partition_scored_pairs,
)
from .null_helper import NullHelper
from .optional_annotation import (
    is_union,
    union_args,
    unwrap_annotated,
    unwrap_optional,
)
from .threshold_helper import ThresholdHelper


class _ClassGatedComparator(BaseComparator):
    """Applies the object-pair gate to a list element, else delegates.

    List elements reach a comparator through the Hungarian cost matrix, which
    sees values, not the field, so without this wrapper a list element skips
    the gate that a singular field value goes through (#319). Installed when
    at least one element of EITHER list is a model; `_judges` below then
    judges only a pair the gate has a rule for. Any other pair, such as dict
    against dict, is delegated untouched. See #327 for whether a refused
    element should pair at all.

    The matcher holds the gate's warnings back and emits those of the pairs it
    keeps; see `stickler.utils.pair_warnings`.
    """

    def __init__(self, inner: BaseComparator, model_cls=None, field_name: str = ""):
        super().__init__(getattr(inner, "threshold", 0.5))
        self._inner = inner
        self._model_cls = model_cls
        self._field_name = field_name

    def _judges(self, gt_val: Any, pred_val: Any) -> bool:
        """Whether this pair is the wrapper's business at all.

        Two models, whose classes must agree, or a plain model on EITHER side,
        which the field's comparator must be able to score.
        """
        return (
            is_plain_model(gt_val)
            or is_plain_model(pred_val)
            or (isinstance(gt_val, BaseModel) and isinstance(pred_val, BaseModel))
        )

    def _refuses(self, gt_val: Any, pred_val: Any) -> bool:
        from .configuration_helper import ConfigurationHelper

        return not ConfigurationHelper.can_compare_object_pair(
            self._model_cls, self._field_name, self._inner, gt_val, pred_val
        )

    def _compare(self, str1: Any, str2: Any) -> float:
        if self._judges(str1, str2) and self._refuses(str1, str2):
            return 0.0
        return self._inner.compare(str1, str2)


class _CollectionElementComparator(BaseComparator):
    """Scores tuple/set list elements as one value under an inferred comparator (#717).

    Reuses ``_same_kind_of_collection`` and ``_ONE_VALUE`` from
    :func:`scalar_pair_comparator`, so tuples and sets inside ``List[Any]``
    obey the same value rule as standalone fields (#688).
    """

    def __init__(self, inner: BaseComparator):
        super().__init__(getattr(inner, "threshold", 0.5))
        self._inner = inner

    def _compare(self, str1: Any, str2: Any) -> float:
        if isinstance(str1, _COLLECTIONS) or isinstance(str2, _COLLECTIONS):
            if _same_kind_of_collection(str1, str2):
                return _ONE_VALUE.compare(str1, str2)
            return 0.0
        return self._inner.compare(str1, str2)


def _holds_a_collection(items: List[Any]) -> bool:
    """Whether any element is a tuple, set, or frozenset."""
    return any(isinstance(item, _COLLECTIONS) for item in items)


def _is_comparator_inferred(model_cls: Any, field_name: str) -> bool:
    """Whether the field's comparator was inferred rather than declared."""
    if model_cls is None or not field_name:
        return False
    from .configuration_helper import ConfigurationHelper

    return not ConfigurationHelper.get_comparison_info(
        model_cls, field_name
    ).comparator_explicit


def _element_comparator(
    gt_list: List[Any],
    pred_list: List[Any],
    comparator: BaseComparator,
    model_cls: Any,
    field_name: str,
) -> BaseComparator:
    """The field's comparator, with the rules for models and collections around it."""
    if any(issubclass(t, BaseModel) for t in {*map(type, gt_list), *map(type, pred_list)}):
        comparator = _ClassGatedComparator(
            comparator, model_cls=model_cls, field_name=field_name
        )
    if (
        _holds_a_collection(gt_list) or _holds_a_collection(pred_list)
    ) and _is_comparator_inferred(model_cls, field_name):
        comparator = _CollectionElementComparator(comparator)
    return comparator


def model_list_helper(
    gt_list: List[Any],
    pred_list: List[Any],
    comparator: BaseComparator,
    *,
    threshold: float,
    model_cls: Any = None,
    field_name: str = "",
) -> HungarianHelper:
    """The matcher for a list of models held in ``field_name``.

    ``comparator`` and ``threshold`` are the field's own. They are read only
    when the lists hold a plain model or a scalar beside ``StructuredModel``
    ones.
    """
    if not mixes_model_kinds(gt_list, pred_list):
        return HungarianHelper(model_cls, field_name)
    elements = _element_comparator(
        gt_list, pred_list, comparator, model_cls, field_name
    )
    return HungarianHelper(model_cls, field_name, elements, threshold)


def is_model_list_pair(gt_list: List[Any], pred_list: List[Any]) -> bool:
    """Whether two lists are compared as lists of models.

    They are when the first present element is a ``StructuredModel`` (#386), or
    when they hold a plain model or a scalar beside ``StructuredModel`` ones,
    in any order (#685).
    """
    from .structured_model import StructuredModel

    return isinstance(
        NullHelper.first_present(gt_list, pred_list), StructuredModel
    ) or mixes_model_kinds(gt_list, pred_list)


def _match_non_structured_lists(
    gt_list: List[Any],
    pred_list: List[Any],
    comparator: BaseComparator,
    *,
    model_cls=None,
    field_name: str = "",
    threshold: Optional[float] = None,
) -> List[tuple]:
    """Use the same raw-value matcher and class gate for scoring and direct reports."""
    from stickler.algorithms.hungarian import HungarianMatcher

    gt_indices = NullHelper.present_indices(gt_list)
    pred_indices = NullHelper.present_indices(pred_list)
    gt_list = [gt_list[i] for i in gt_indices]
    pred_list = [pred_list[i] for i in pred_indices]
    matcher = HungarianMatcher(
        _element_comparator(gt_list, pred_list, comparator, model_cls, field_name),
        match_threshold=0.0,
        normalize_values=False,
    )
    matcher._tie_break_threshold = threshold
    pairs = matcher.calculate_metrics(gt_list, pred_list)["matched_pairs"]
    return [(gt_indices[i], pred_indices[j], score) for i, j, score in pairs]


def _maybe_absent(val: Any) -> bool:
    """Whether ``val`` could be absent under *either* of ``NullHelper``'s rules.

    A cheap over-approximation, used only to decide whether it is worth reading
    a field's annotation to find out which rule applies. It must stay a
    superset of both :meth:`NullHelper.is_effectively_null_for_lists` and
    :meth:`NullHelper.is_effectively_null_for_primitives`: returning ``False``
    for something either one calls absent would silently skip the true-negative
    and false-negative handling in
    :meth:`ComparisonHelper.compare_field_raw`. Returning ``True`` too often
    only costs the lookup it was meant to avoid.

    ``test_maybe_absent_is_a_superset_of_both_null_rules`` pins that property so
    adding a case to either predicate without widening this one fails loudly.
    """
    return (
        val is None
        or NullHelper.is_nan(val)
        or (isinstance(val, (str, dict)) and len(val) == 0)
        or (
            isinstance(val, list)
            and all(NullHelper.is_absent_element(item) for item in val)
        )
    )


# Scalar types beyond str/int/float that a model field commonly declares.
# `datetime.date` covers `datetime.datetime`, its subclass.
_SCALAR_TYPES = (
    datetime.date,
    datetime.time,
    datetime.timedelta,
    decimal.Decimal,
    uuid.UUID,
)
_NUMBERS = (int, float, decimal.Decimal)
# A list, dict or model on either side mismatches in scalar-pair comparison.
_STRUCTURED = (list, dict, BaseModel)
# Scores a tuple or set pair under an inferred comparator (#391).
_ONE_VALUE = ExactComparator()
_COLLECTIONS = (tuple, set, frozenset)

# PEP 695 `type X = ...` aliases exist from Python 3.12.
_TypeAliasType = getattr(typing, "TypeAliasType", None)


def list_pair_is_one_value(
    model_cls: Any, field_name: str, comparator: Any, gt_val: Any, pred_val: Any
) -> bool:
    """Whether a list field's pair is one value for its comparator, not a collection.

    ``[x1, y1, x2, y2]`` under ``BBoxIoUComparator`` is one box, not four
    numbers (#635). The comparator declares that per value through
    ``scores_as_one_value``; a comparator without the method never does.

    The prediction's shape must not decide it, or a prediction shaped like
    ``[[x1, y1], [x2, y2]]`` would collapse a list of boxes into one decision
    and drop the other ground-truth boxes from recall. So the annotation
    decides when it names the element type: scalar elements (``List[float]``,
    ``Sequence[int]``) make the field one value, whichever side parses, so a
    malformed side is one FD; sequence elements (``List[List[float]]``) keep it
    a collection. Only an annotation that does not say (bare ``list``,
    ``List[Any]``) is decided by the ground truth, or by the prediction when
    the ground truth is absent. A side may be ``None`` or a list with no present
    element (``[]``, ``[None]``, #386), so one box against nothing is one FN or FA.

    Read by both score readers and both list collectors, so ``compare()``,
    ``compare_with()``, ``non_matches`` and ``field_comparisons`` agree (#233).
    """
    if not all(v is None or isinstance(v, list) for v in (gt_val, pred_val)):
        return False
    scores_as_one_value = getattr(comparator, "scores_as_one_value", None)
    if not callable(scores_as_one_value):
        return False
    present = [
        v for v in (gt_val, pred_val) if not NullHelper.is_effectively_null_for_lists(v)
    ]
    reads_whole = [scores_as_one_value(v) for v in present]
    if not any(reads_whole):
        return False
    field_info = model_cls.model_fields.get(field_name)
    elements_are_scalar = (
        _list_elements_are_scalar(field_info.annotation) if field_info else None
    )
    if elements_are_scalar is None:
        return reads_whole[0]
    return elements_are_scalar


def _list_elements_are_scalar(annotation: Any) -> Optional[bool]:
    """True for scalar elements, False for sequence elements, None if unnamed."""
    annotation, _ = unwrap_optional(unwrap_annotated(annotation))
    annotation = unwrap_annotated(annotation)
    args = get_args(annotation)
    if get_origin(annotation) not in (list, collections.abc.Sequence) or not args:
        return None
    return _element_is_scalar(args[0])


def _element_is_scalar(element: Any) -> Optional[bool]:
    """True for a scalar type, False for a sequence type, None if it does not say.

    Any union arm that is a sequence makes the element a sequence, so
    ``List[Union[List[float], str]]`` stays a list of boxes. An element that is
    not a type, such as a ``TypeVar``, does not say, so the value decides.
    """
    element = unwrap_annotated(element)
    if element is Any:
        return None
    if is_union(element):
        answers = {_element_is_scalar(arm) for arm in union_args(element)}
        if False in answers:
            return False
        return None if None in answers else True
    # NewType and PEP 695 aliases name the type they stand for.
    if hasattr(element, "__supertype__"):
        return _element_is_scalar(element.__supertype__)
    if _TypeAliasType is not None and isinstance(element, _TypeAliasType):
        return _element_is_scalar(element.__value__)
    origin = get_origin(element) or element
    if not isinstance(origin, type):
        return None
    return not (
        issubclass(origin, collections.abc.Sequence)
        and not issubclass(origin, (str, bytes))
    )


def scalar_pair_comparator(
    comparator: BaseComparator, gt_val: Any, pred_val: Any, *, comparator_explicit: bool
) -> Optional[BaseComparator]:
    """The comparator that scores a pair of non-structured values, or None.

    None means the pair mismatches. The one rule for such a pair, read by both
    ``ComparisonDispatcher`` (``compare_with``) and
    :meth:`ComparisonHelper.compare_field_raw` (``compare`` and the Hungarian
    cost matrix). Spelling it in each let the two disagree, the contradiction
    #233 rules out.

    A comparator the field **declared** is called for non-structured pairs: the
    caller chose it for this field's values, and it decides what it can score.
    A list, dict or model on either side mismatches here, even under a declared
    comparator. Structured pairs are handled by their own rules. Declared
    comparators cover pairs such as ``bytes``, a custom class, or a ``date``
    against its ISO string under ``DateComparator``.

    A comparator that was **inferred** sees only values it can be trusted
    with, since it was never chosen for them. An arbitrary object would reach
    ``LevenshteinComparator`` as its repr, and two distinct
    ``<Foo object at 0x...>`` reprs are near-identical strings. So the pair
    must be:

    - ``str``/``int``/``float``, as before;
    - two numbers, ``Decimal`` included;
    - ``date``/``time``/``timedelta``/``UUID`` values of related type (``date``
      and ``datetime`` are);
    - members of related ``Enum`` classes. Checked first, because an
      ``IntEnum``/``StrEnum`` member is also an ``int``/``str``, and two
      different such classes, or a member against a bare value, are a
      mismatch.

    Two tuples, or two sets, are one value each and go to ``ExactComparator``
    instead (#391), as a tuple or set annotation already infers. The value
    decides here, so an ``Any`` field holding them scores the
    same as a ``Tuple`` or ``Set`` field.

    Before #383 the dispatcher accepted only the first bullet, and a declared
    comparator for anything else was never called.
    """
    if isinstance(gt_val, _STRUCTURED) or isinstance(pred_val, _STRUCTURED):
        return None
    if comparator_explicit:
        return comparator
    if _same_kind_of_collection(gt_val, pred_val):
        return _ONE_VALUE
    if isinstance(gt_val, enum.Enum) or isinstance(pred_val, enum.Enum):
        related = (
            isinstance(gt_val, enum.Enum)
            and isinstance(pred_val, enum.Enum)
            and _related(gt_val, pred_val)
        )
        return comparator if related else None
    if isinstance(gt_val, (str, int, float)) and isinstance(
        pred_val, (str, int, float)
    ):
        return comparator
    if isinstance(gt_val, _NUMBERS) and isinstance(pred_val, _NUMBERS):
        return comparator
    if (
        isinstance(gt_val, _SCALAR_TYPES)
        and isinstance(pred_val, _SCALAR_TYPES)
        and _related(gt_val, pred_val)
    ):
        return comparator
    return None


def _same_kind_of_collection(a: Any, b: Any) -> bool:
    """Both tuples, or both sets; a tuple against a set or list is neither.

    A set means ``set`` or ``frozenset``: a dict view is an abstract set too,
    but its members need not be hashable, so it keeps its rule from before.
    """
    sets = (set, frozenset)
    return (isinstance(a, tuple) and isinstance(b, tuple)) or (
        isinstance(a, sets) and isinstance(b, sets)
    )


def _related(a: Any, b: Any) -> bool:
    return isinstance(a, type(b)) or isinstance(b, type(a))


class ComparisonHelper:
    """Helper class for StructuredModel field comparison operations."""

    @staticmethod
    def compare_unordered_lists(
        gt_list: List[Any],
        pred_list: List[Any],
        comparator: BaseComparator,
        threshold: float,
        clip_under_threshold: bool = True,
        model_cls=None,
        field_name: str = "",
        matching_sink: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Compare two lists as unordered collections using Hungarian matching.

        Args:
            gt_list: Ground truth list
            pred_list: Prediction list
            comparator: Comparator to use for item comparison
            threshold: Minimum score to consider a match
            clip_under_threshold: Whether a sub-threshold element contributes 0.0
                rather than its own score
            model_cls: Owning model, passed to the element gate. Names the field
                in the gate's warning; the verdict does not depend on it.
            field_name: Field being compared, likewise for the warning. Both
                default to a falsy value so a caller with no field in hand still
                gets the gate -- it refuses the same pairs either way, and only
                the warning is less specific.
            matching_sink: Optional side map populated with selected pairs and
                the classification decisions made by this scoring pass.

        Returns:
            Dictionary with confusion matrix metrics including:
            - tp: True positives (matches that meet the threshold,
              per ``ThresholdHelper.is_above_threshold``)
            - fd: False discoveries (matches that do not meet it)
            - fa: False alarms (unmatched prediction items)
            - fn: False negatives (unmatched ground truth items)
            - fp: Total false positives (fd + fa)
            - overall_score: Similarity score for backward compatibility
        """
        # Empty lists reach here and fall through to `unordered_list_metrics`,
        # which scores two of them 1.0. `ComparisonDispatcher` short-circuits an
        # absent list field before this function is called, but only for fields
        # `_is_list_field` recognizes -- a list held in an `Any`-annotated field
        # arrives here empty.

        # A None element is absent: it is not matched, counted or scored, and a
        # list of only None is empty (#386). Every count and score below is
        # over what remains. Saved reporting pairs must use original indices.
        if matching_sink is not None:
            gt_indices = NullHelper.present_indices(gt_list)
            pred_indices = NullHelper.present_indices(pred_list)
        gt_list = NullHelper.present(gt_list)
        pred_list = NullHelper.present(pred_list)

        from .structured_model import StructuredModel

        # Use the appropriate comparator based on item types
        # Import here to avoid circular import
        mixed = mixes_model_kinds(gt_list, pred_list)
        if mixed or (
            (gt_list or pred_list)
            and all(
                isinstance(item, StructuredModel)
                for item in gt_list[:1] + pred_list[:1]
            )
        ):
            # Pair scorable GT items before unasked-only GT items so an unasked
            # GT item never steals a prediction from an asked GT item (#706).
            matched_pairs, unscored_flags = model_list_helper(
                gt_list,
                pred_list,
                comparator,
                threshold=threshold,
                model_cls=model_cls,
                field_name=field_name,
            ).get_scorable_first_matching_info(gt_list, pred_list)

            # Replace raw scores with threshold-applied scores from individual comparison
            # This ensures consistency between individual and list comparison results
            threshold_corrected_pairs = []
            reporting_pairs = []
            for gt_idx, pred_idx, raw_score in matched_pairs:
                if gt_idx < len(gt_list) and pred_idx < len(pred_list):
                    gt_item = gt_list[gt_idx]
                    pred_item = pred_list[pred_idx]

                    # Settled by the matcher: a refused pair, at 0.0, or two
                    # elements that are not `StructuredModel`s.
                    if is_refused_pair(gt_item, pred_item, mixed=mixed) or (
                        mixed and not isinstance(gt_item, StructuredModel)
                    ):
                        threshold_corrected_pairs.append((gt_idx, pred_idx, raw_score))
                        if matching_sink is not None:
                            reporting_pairs.append((gt_idx, pred_idx, raw_score))
                        continue

                    # Use individual comparison with threshold application (same as .compare_with())
                    individual_result = gt_item.compare_with(pred_item)
                    threshold_applied_score = (
                        None
                        if individual_result.get("unscored")
                        else individual_result["overall_score"]
                    )

                    threshold_corrected_pairs.append(
                        (gt_idx, pred_idx, threshold_applied_score)
                    )
                    if matching_sink is not None:
                        reporting_score = (
                            threshold_applied_score
                            if threshold_applied_score is not None
                            else gt_item.compare(pred_item)
                        )
                        reporting_pairs.append((gt_idx, pred_idx, reporting_score))
                else:
                    threshold_corrected_pairs.append((gt_idx, pred_idx, raw_score))
                    if matching_sink is not None:
                        reporting_pairs.append((gt_idx, pred_idx, raw_score))

            scoring_pairs, scoring_gt_list, scoring_pred_list, unscored_gt_indices = (
                partition_scored_pairs(
                    threshold_corrected_pairs, gt_list, pred_list, unscored_flags
                )
            )

            # Use a very low threshold since we've already applied thresholds in individual comparison
            classification_threshold = (
                0.01  # Almost everything that's not 0.0 should be TP
            )
            result = ComparisonHelper.unordered_list_metrics(
                matched_pairs=scoring_pairs,
                clip_under_threshold=clip_under_threshold,
                gt_list=scoring_gt_list,
                pred_list=scoring_pred_list,
                classification_threshold=classification_threshold,
                matching_sink=matching_sink,
            )
            if (
                not scoring_pairs
                and unscored_gt_indices
                and not scoring_gt_list
                and not scoring_pred_list
            ):
                result["overall_score"] = None
                result["raw_overall_score"] = None
            if matching_sink is not None:
                matching_sink["pairs"] = [
                    (gt_indices[i], pred_indices[j], score)
                    for i, j, score in reporting_pairs
                ]
            return result
        else:
            # Use the provided comparator for other types
            # Use match_threshold=0.0 to capture ALL matches, not just those above threshold
            # This allows us to keep track of partial matches for scoring.
            #
            # `0.0` is a capture-all sentinel: only `matched_pairs` is read
            # below, and classification happens against
            # `classification_threshold` instead. Do not read `tp`/`fp`/`fn`
            # from a matcher built this way -- every pair satisfies
            # `score >= 0.0`, so its `tp` counts pairs, not true positives.
            #
            # `normalize_values=False` because comparators own their own
            # normalization: `ExactComparator.case_sensitive`,
            # `LevenshteinComparator._normalize`, `FuzzyComparator._normalize`.
            # The matcher's normalization is a legacy pre-comparator behavior
            # that lowercases, collapses whitespace and `str()`-coerces every
            # item before the comparator sees it, which silently overrides the
            # field's declared comparator -- it defeated #199 for every
            # list-typed field, and made `List[bbox]` unscoreable because
            # stringified coordinates cannot be parsed. Items must reach the
            # comparator exactly as the caller supplied them, so that a list
            # field and a scalar field score the same pair identically.
            # Gate the element comparator on class identity. See
            # _ClassGatedComparator; skipped entirely for ordinary primitive
            # lists so the cost matrix stays unwrapped.
            classification_threshold = threshold

            matched_pairs = _match_non_structured_lists(
                gt_list, pred_list, comparator,
                model_cls=model_cls, field_name=field_name,
                threshold=threshold,
            )

        result = ComparisonHelper.unordered_list_metrics(
            matched_pairs=matched_pairs,
            clip_under_threshold=clip_under_threshold,
            gt_list=gt_list,
            pred_list=pred_list,
            classification_threshold=classification_threshold,
            matching_sink=matching_sink,
        )
        if matching_sink is not None:
            matching_sink["pairs"] = [
                (gt_indices[i], pred_indices[j], score) for i, j, score in matched_pairs
            ]
        return result

    @staticmethod
    def unordered_list_metrics(
        matched_pairs: List[Any],
        gt_list: List[Any],
        pred_list: List[Any],
        classification_threshold: float,
        clip_under_threshold: bool = True,
        matching_sink: Dict[str, Any] | None = None,
    ):
        """
        Classify and score the already matched pairs of an unordered list comparison.

        No matching happens here: the callers, such as ``compare_unordered_lists``,
        pair the items first. A pair at or above the threshold is a true positive
        and one below it a false discovery; the items left over on either side are
        false negatives (ground truth) and false alarms (prediction).

        Args:
            matched_pairs: ``(gt_index, pred_index, score)`` tuples, one per matched pair
            gt_list: Ground truth list
            pred_list: Prediction list
            classification_threshold: Minimum score for a pair to count as a true positive
            clip_under_threshold: Whether a sub-threshold pair contributes 0.0 to
                ``overall_score`` rather than its own score
            matching_sink: Optional side map populated with the pairs, the
                threshold and the verdict for each pair

        Returns:
                Dictionary with confusion matrix metrics including:
                - tp: True positives (matches that meet the threshold,
                  per ``ThresholdHelper.is_above_threshold``)
                - fd: False discoveries (matches that do not meet it)
                - fa: False alarms (unmatched prediction items)
                - fn: False negatives (unmatched ground truth items)
                - fp: Total false positives (fd + fa)
                - overall_score: Similarity score for backward compatibility
                - raw_overall_score: The same coverage-scaled mean with no
                  element clipped, so ``sum(pair scores) / max(len)``. Only
                  ``raw_similarity_score`` reads it; no score or count does.
        """
        tp = 0  # True positives (score meets the threshold)
        fd = 0  # False discoveries (score does not meet it, including 0)

        verdicts = [
            ThresholdHelper.is_above_threshold(score, classification_threshold)
            for _, _, score in matched_pairs
        ]
        if matching_sink is not None:
            matching_sink.update(
                pairs=matched_pairs,
                threshold=classification_threshold,
                verdicts=verdicts,
            )

        for is_match in verdicts:
            if is_match:
                tp += 1
            else:
                # All matches below threshold are False Discoveries, including 0.0 scores
                fd += 1

        # False negatives are unmatched ground truth items
        fn = len(gt_list) - len(matched_pairs)

        # False alarms are unmatched prediction items
        fa = len(pred_list) - len(matched_pairs)

        # Total false positives include both false discoveries and false alarms
        fp = fd + fa

        # Use threshold-applied scores for consistency with individual comparison
        # This ensures list comparison matches the same scoring logic as individual comparison
        if not matched_pairs:
            # Two empty lists agree perfectly: there is nothing to find and
            # nothing was found. Scoring that 0.0 made an object whose only
            # field is an empty list compare as a total mismatch against an
            # identical object, which then classified as a false discovery even
            # though `compare_with` reported a perfect match. The dispatcher
            # already treats both-empty as a true negative with score 1.0; this
            # keeps the raw path in agreement with it.
            # See https://github.com/awslabs/stickler/issues/233
            overall_score = 1.0 if not gt_list and not pred_list else 0.0
            raw_overall_score = overall_score
        else:
            # Apply threshold to each similarity score (same logic as individual
            # comparison), UNLESS the field turned clipping off.
            #
            # `clip_under_threshold` means one thing everywhere: a value that
            # missed its bar contributes 0.0 rather than its partial similarity.
            # This is the list spelling of it, per ELEMENT, and it used to be
            # unconditional here -- so a list field could not opt out while a
            # scalar field could, and `clip_under_threshold=False` was silently a
            # no-op on every list. Two fields declaring the same comparator, the
            # same threshold and the same values then disagreed:
            #
            #     raw 0.5625, threshold 0.9, clip_under_threshold=False
            #       scalar field   0.5625
            #       list field     0.0000     <- opted out, still clipped
            #
            # The default is True, so an ordinary `List[str]` is unchanged; only a
            # field that asked to keep partial credit now gets it. Classification
            # is deliberately NOT affected: the counts above already ran, so a
            # sub-threshold pair stays one `fd` either way. Only the score moves.
            threshold_applied_similarities = []
            for (_, _, score), is_match in zip(matched_pairs, verdicts):
                if is_match:
                    threshold_applied_similarities.append(score)
                elif clip_under_threshold:
                    # Below threshold gets 0.0 (same as individual comparison clipping)
                    threshold_applied_similarities.append(0.0)
                else:
                    threshold_applied_similarities.append(score)

            # Average the threshold-applied similarities
            avg_threshold_similarity = sum(threshold_applied_similarities) / len(
                threshold_applied_similarities
            )

            # Scale by coverage ratio (matched pairs / max list size)
            max_items = max(len(gt_list), len(pred_list))
            coverage_ratio = len(matched_pairs) / max_items if max_items > 0 else 1.0
            overall_score = avg_threshold_similarity * coverage_ratio

            # The unclipped twin, for `raw_similarity_score` (#330). Reported
            # only: `overall_score` above stays the field's score, and the
            # counts were settled before either was computed. Same arithmetic
            # as above, so the two are bit-identical when nothing was clipped.
            raw_similarities = [score for _, _, score in matched_pairs]
            raw_overall_score = (
                sum(raw_similarities) / len(raw_similarities)
            ) * coverage_ratio

        return {
            "tp": tp,
            "fd": fd,
            "fa": fa,
            "fn": fn,
            "fp": fp,
            "overall_score": overall_score,
            "raw_overall_score": raw_overall_score,
        }

    @staticmethod
    def compare_field_raw(
        structured_model_instance, field_name: str, other_value: Any
    ) -> float:
        """Compare a single field with a value WITHOUT applying thresholds.

        This version is used by the compare method to get raw similarity scores.

        Args:
            structured_model_instance: StructuredModel instance
            field_name: Name of the field to compare
            other_value: Value to compare with

        Returns:
            Raw similarity score between 0.0 and 1.0 without threshold filtering
        """
        # Import here to avoid circular import
        from .configuration_helper import ConfigurationHelper

        info = ConfigurationHelper.get_comparison_info(
            structured_model_instance.__class__, field_name
        )

        # We should always get a ComparableField object now
        comparator = info.comparator

        # Get field value from self
        self_value = getattr(structured_model_instance, field_name)

        # Read absence the same way `ComparisonDispatcher` does. It scores a
        # field absent on both sides as a true negative worth 1.0 and a field
        # absent on exactly one side as FN/FA worth 0.0 (STEP 3 for list fields,
        # STEP 4 for everything else). Without the same rule here the two score
        # readers disagree: `compare_with` reports a perfect match while the raw
        # similarity lands under `match_threshold`, so the same pair is a perfect
        # match and a false discovery at once.
        #
        # What counts as absent is per-kind, exactly as the dispatcher defines
        # it: for a list field `None` and `[]` both mean "no items"; for
        # everything else `None`, `""` and `{}` all mean "no value". Both
        # predicates treat `None` as absent, which is why this subsumes the bare
        # `is None` check that used to stand here.
        # See https://github.com/awslabs/stickler/issues/233
        #
        # `_maybe_absent` guards the annotation lookup rather than duplicating
        # it. This function runs once per field per pairwise comparison, which
        # is every cell of a Hungarian cost matrix -- 60x60 objects of 20 fields
        # is 72,000 calls -- and `_is_list_field` re-reads `model_fields` and
        # destructures the annotation on each one. The bare `is None` check this
        # replaced short-circuited before doing any of that, so consulting the
        # annotation unconditionally cost ~23% on that shape. The guard is the
        # union of the two predicates below, so anything either one would call
        # absent still reaches it and the outcome is unchanged; both sides being
        # populated, the overwhelmingly common case, now skips the lookup.
        if _maybe_absent(self_value) or _maybe_absent(other_value):
            if structured_model_instance._is_list_field(field_name):
                is_absent = NullHelper.is_effectively_null_for_lists
            else:
                is_absent = NullHelper.is_effectively_null_for_primitives

            self_is_null = is_absent(self_value)
            other_is_null = is_absent(other_value)
            if self_is_null or other_is_null:
                return 1.0 if self_is_null and other_is_null else 0.0

        if list_pair_is_one_value(
            structured_model_instance.__class__,
            field_name,
            comparator,
            self_value,
            other_value,
        ):
            return comparator.compare(self_value, other_value)

        # Handle lists with special processing
        if isinstance(self_value, list) and isinstance(other_value, list):
            threshold = 0.0  # Use zero threshold for raw comparisons
            result = ComparisonHelper.compare_unordered_lists(
                self_value,
                other_value,
                comparator,
                threshold,
                model_cls=structured_model_instance.__class__,
                field_name=field_name,
            )
            return result["overall_score"]

        # Handle nested StructuredModel objects
        from .structured_model import StructuredModel

        if isinstance(self_value, StructuredModel) and type(self_value) is type(
            other_value
        ):
            return self_value.compare(other_value)

        # Handle dictionary objects using the field's configured comparator
        if isinstance(self_value, dict) and isinstance(other_value, dict):
            return comparator.compare(self_value, other_value)

        # A pair of models this field cannot score is not comparable, and this
        # function must agree with `compare_with` about that. Its own comment
        # above forbids the two readers disagreeing (#233), and without the gate
        # they did, on BOTH of its rules in turn: `compare()` returned 1.0 for
        # Cat/Dog and 0.4167 for Base/Sub, then 1.0 for two identical models on
        # an `Any` field, where `compare_with` reported 0.0 and a false discovery
        # each time. `compare()` also feeds the Hungarian cost matrix, so a
        # List[Holder] paired those items at zero cost and then called the field
        # a mismatch.
        #
        # `can_compare_object_pair` rather than either rule spelled out here:
        # composing them in one place is what stops this reader adopting a new
        # rule's first half and missing its second, which is how both of the
        # above arrived. The mapping half of the same gate is applied one frame
        # up, in `StructuredModel.compare_field_raw`, before a dict pair can
        # reach here.
        if not ConfigurationHelper.can_compare_object_pair(
            structured_model_instance.__class__,
            field_name,
            comparator,
            self_value,
            other_value,
        ):
            return 0.0

        if isinstance(self_value, BaseModel) and isinstance(other_value, BaseModel):
            return comparator.compare(self_value, other_value)

        # Every other pair goes through the dispatcher's own rule, so a pair
        # `compare_with` calls a mismatch scores 0.0 here too (#233, #383).
        # That includes a tuple or set against a list, dict, or model under a
        # declared comparator, which this reader used to score on its own (#719).
        pair_comparator = scalar_pair_comparator(
            comparator,
            self_value,
            other_value,
            comparator_explicit=info.comparator_explicit,
        )
        if pair_comparator is None:
            return 0.0

        # Use the comparator to calculate raw similarity (no threshold)
        return pair_comparator.compare(self_value, other_value)
