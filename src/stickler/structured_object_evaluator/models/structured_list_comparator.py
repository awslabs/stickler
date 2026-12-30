"""
Dedicated class for handling Hungarian matching of List[StructuredModel] fields.

This class extracts the Hungarian matching logic from StructuredModel to improve
code organization and maintainability. Object assignment and recursive field
evaluation are separate: only assigned pairs that meet the element model's
``match_threshold`` are evaluated field by field.
"""

from statistics import fmean
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from .comparable_field import ComparableField
from .comparison_helper import ComparisonHelper, model_list_helper
from .hungarian_helper import (
    is_refused_pair,
    mixes_model_kinds,
    partition_scored_pairs,
)
from .metrics_helper import MetricsHelper
from .null_helper import NullHelper
from .reporting_context import ReportingContext
from .result_helper import ResultHelper
from .threshold_helper import ThresholdHelper

if TYPE_CHECKING:
    from .structured_model import StructuredModel


class StructuredListComparator:
    """Handles comparison of List[StructuredModel] fields using Hungarian matching."""

    def __init__(
        self,
        parent_model: "StructuredModel",
        report_context: ReportingContext | None = None,
    ):
        """Initialize the comparator with reference to parent model.

        Args:
            parent_model: The StructuredModel instance that owns the list field
        """
        self.parent_model = parent_model
        self.report_context = report_context
        # See ComparisonDispatcher.moving_fields.
        self.moving_fields: List[str] = []
        self.raw_moving_fields: List[str] = []
        self._score_moves = False
        self._raw_moves = False

    def compare_struct_list_with_scores(
        self,
        gt_list: List["StructuredModel"],
        pred_list: List["StructuredModel"],
        field_name: str,
    ) -> dict:
        """Enhanced structural list comparison that returns both metrics AND scores.

        Args:
            gt_list: Ground truth list of StructuredModel objects
            pred_list: Predicted list of StructuredModel objects
            field_name: Name of the list field being compared

        Returns:
            Dictionary with overall metrics, nested field details, and scores
        """
        # Get field configuration - same as original
        info = self.parent_model.__class__._get_comparison_info(field_name)
        weight = info.weight

        # A None element is absent: it is not matched, counted or scored (#386).
        # Counts and scores use compact lists; reports read the original lists.
        orig_gt_list, orig_pred_list = gt_list, pred_list
        if self.report_context is not None:
            gt_indices = NullHelper.present_indices(gt_list)
            pred_indices = NullHelper.present_indices(pred_list)
        gt_list = NullHelper.present(gt_list)
        pred_list = NullHelper.present(pred_list)

        # Use the list element model's match_threshold, not the parent field's
        # threshold; read from the element class, not from a leading None (#322).
        element = NullHelper.first_present(gt_list, pred_list)
        if element is not None and hasattr(element.__class__, "match_threshold"):
            match_threshold = element.__class__.match_threshold
        else:
            # Fallback to default if no match_threshold defined
            match_threshold = getattr(
                self.parent_model.__class__, "match_threshold", 0.7
            )

        # A list may hold more than one class, and plain models or scalars
        # beside StructuredModels. Each pair is then held to the bar of its own
        # ground truth, so the order of the elements does not decide it: the
        # class's `match_threshold`, or the field's threshold for a plain model
        # or a scalar.
        mixed = mixes_model_kinds(gt_list, pred_list)
        fallback_bar = info.threshold if mixed else match_threshold

        # Empty-list handling lives in the field comparison dispatcher, not here.

        # Calculate object-level metrics using extracted method
        (
            object_level_metrics,
            matched_pairs,
            verdicts,
            pair_thresholds,
            unscored_flags,
            vetoed_pairs,
        ) = self._calculate_object_level_metrics(
            gt_list, pred_list, fallback_bar, field_name, info
        )

        # The field's score and its unclipped twin (#330).
        matching = None
        if self.report_context is not None:
            matching = {
                "pairs": matched_pairs,
                "threshold": match_threshold,
                "pair_thresholds": pair_thresholds,
                "verdicts": verdicts,
                "pair_results": {},
                "vetoed_pairs": vetoed_pairs,
            }
        list_score, raw_similarity = self._calculate_struct_list_similarity(
            matched_pairs,
            gt_list,
            pred_list,
            info,
            matching,
            verdicts=verdicts,
            clip=self._list_clip(field_name),
            unscored_flags=unscored_flags,
        )
        if self._score_moves:
            self.moving_fields.append(field_name)
        if self._raw_moves:
            self.raw_moving_fields.append(field_name)
        if matching is not None:
            matching["pairs"] = [
                (gt_indices[i], pred_indices[j], score) for i, j, score in matched_pairs
            ]
            matching["pair_results"] = {
                (gt_indices[i], pred_indices[j]): child
                for (i, j), child in matching["pair_results"].items()
            }
            matching["vetoed_pairs"] = {
                (gt_indices[i], pred_indices[j]): name
                for (i, j), name in vetoed_pairs.items()
            }
            self.report_context.lists[field_name] = matching

        # Get field-level details for nested structure (but DON'T aggregate to list level)
        # THRESHOLD-GATED RECURSION: Only generate field details for good matches
        field_details = self._calculate_nested_field_metrics(
            gt_list,
            pred_list,
            matched_pairs,
            verdicts,
        )

        from .comparison_engine import _record_active_list_matches

        _record_active_list_matches(
            orig_gt_list,
            orig_pred_list,
            [(gt_list[i], pred_list[j]) for i, j, _ in matched_pairs],
        )

        # Build final result structure
        final_result = {
            "overall": object_level_metrics,  # Count OBJECTS, not fields
            "fields": field_details,  # Field-level details kept separate
            # Report-only; the score is `threshold_applied_score`.
            "raw_similarity_score": raw_similarity,
            "similarity_score": list_score,
            "threshold_applied_score": list_score,
            "weight": weight,
        }
        # In a mixed list, an accepted plain model is one leaf with no fields,
        # which `aggregate` would lose beside a StructuredModel's fields.
        fieldless_items = sum(
            is_match and not isinstance(gt_list[i], StructuredModel)
            for (i, _, _), is_match in zip(matched_pairs, verdicts)
        )
        if mixed and fieldless_items:
            final_result["fieldless_items"] = fieldless_items

        return final_result

    def _list_clip(self, field_name: str) -> bool:
        """Whether this list field zeroes a pair its element class rejected.

        Only a ``clip_under_threshold`` the author stated turns it on (#415).
        A value reaches this comparator by what it holds, not by its
        annotation (``List[Any]``, a union of models), so the decision reads
        the field's own setting rather than the annotation: one left unstated
        keeps partial credit on every spelling, as it did before the flag was
        honoured. ``object_grade_clip`` is the rule the class-definition and
        read-time paths apply to a ``List[StructuredModel]`` too.
        """
        from .configuration_helper import ConfigurationHelper

        field_info = type(self.parent_model).model_fields.get(field_name)
        extra = getattr(field_info, "json_schema_extra", None)
        if not callable(extra):
            return False
        return ConfigurationHelper.object_grade_clip(extra)

    def _calculate_object_level_metrics(
        self,
        gt_list: List["StructuredModel"],
        pred_list: List["StructuredModel"],
        fallback_bar: float,
        field_name: str,
        info: "ComparableField",
    ) -> tuple:
        """Calculate object-level metrics using Hungarian matching.

        Args:
            gt_list: Ground truth list
            pred_list: Predicted list
            fallback_bar: Threshold for a pair whose ground truth is not a
                ``StructuredModel``, which has its class's own
            field_name: Name of the list field
            info: Field comparison info

        Returns:
            Object metrics, pairs, pair verdicts, and pair thresholds. A refused
            pair's threshold is None: it is an FD that no threshold decided.
        """
        # Use Hungarian matching for OBJECT-LEVEL counts.
        # Pair scorable GT items before unasked-only GT items so an unasked
        # GT item (which scores 1.0 under compare()) never steals a prediction
        # from an asked GT item (#706).
        helper = model_list_helper(
            gt_list,
            pred_list,
            info.comparator,
            threshold=info.threshold,
            model_cls=type(self.parent_model),
            field_name=field_name,
        )
        matched_pairs, unscored_flags = helper.get_scorable_first_matching_info(
            gt_list, pred_list
        )
        vetoed_pairs = getattr(helper, "_vetoed_pairs", {})
        mixed = mixes_model_kinds(gt_list, pred_list)
        pair_thresholds = [
            None
            if is_refused_pair(gt_list[i], pred_list[j], mixed=mixed)
            else getattr(type(gt_list[i]), "match_threshold", fallback_bar)
            for i, j, _ in matched_pairs
        ]

        # Count OBJECTS, not individual fields
        tp_objects = 0  # Objects whose similarity meets match_threshold
        fd_objects = 0  # Objects whose similarity does not meet it
        verdicts = [
            bar is not None and ThresholdHelper.is_above_threshold(score, bar)
            for (_, _, score), bar in zip(matched_pairs, pair_thresholds)
        ]
        for is_match in verdicts:
            if is_match:
                tp_objects += 1
            else:
                fd_objects += 1

        # Count unmatched objects
        matched_gt_indices = {idx for idx, _, _ in matched_pairs}
        matched_pred_indices = {idx for _, idx, _ in matched_pairs}
        fn_objects = len(gt_list) - len(matched_gt_indices)  # Unmatched GT objects
        fa_objects = len(pred_list) - len(
            matched_pred_indices
        )  # Unmatched pred objects

        # Build list-level metrics counting OBJECTS (not fields)
        object_level_metrics = {
            "tp": tp_objects,
            "fa": fa_objects,
            "fd": fd_objects,
            "fp": fa_objects + fd_objects,  # Total false positives
            "tn": 0,  # No true negatives at object level for non-empty lists
            "fn": fn_objects,
        }

        return (
            object_level_metrics,
            matched_pairs,
            verdicts,
            pair_thresholds,
            unscored_flags,
            vetoed_pairs,
        )

    def _calculate_struct_list_similarity(
        self,
        matched_pairs: List[Any],
        gt_list: List["StructuredModel"],
        pred_list: List["StructuredModel"],
        info: "ComparableField",
        matching: Dict[str, Any] | None = None,
        verdicts: List[bool] | None = None,
        clip: bool = False,
        unscored_flags: List[bool] | None = None,
    ) -> tuple:
        """Calculate the score of a structured list, and its unclipped twin.

        Args:
            gt_list: Ground truth list
            pred_list: Predicted list
            info: Field comparison info
            matching: Side map receiving accepted child traversals when reporting
            verdicts: Per-pair acceptance against the element class's
                ``match_threshold``, aligned with ``matched_pairs``.
            clip: The field's resolved ``clip_under_threshold``. When True, a
                pair ``verdicts`` rejected scores 0.0. A pair of plain models
                in a mixed list follows ``info.clip_under_threshold`` instead,
                as it does in a list of plain models.

        Returns:
            ``(score, raw_score)``, each between 0.0 and 1.0. ``score`` is the
            field's score, from each item's own ``overall_score``.
            ``raw_score`` is the same coverage-scaled mean with no pair, and no
            field of an item, clipped. It is reported as
            ``raw_similarity_score`` only. An item whose class overrides
            ``compare_with()`` reports one score, which counts in both.
        """
        from .comparison_engine import ComparisonEngine
        from .structured_model import StructuredModel

        # Reuse the already-matched pairs instead of re-running Hungarian matching.
        mixed = mixes_model_kinds(gt_list, pred_list)
        threshold_corrected_pairs = []
        clips = []
        unclipped_pairs = []
        moved_pairs: List[bool] = []
        for pair_index, (gt_idx, pred_idx, raw_score) in enumerate(matched_pairs):
            clips.append(clip)
            if gt_idx < len(gt_list) and pred_idx < len(pred_list):
                gt_item = gt_list[gt_idx]
                pred_item = pred_list[pred_idx]

                # The matcher's score stands for a refused pair, which is 0.0,
                # and for a pair the field's comparator scored.
                scored_as_elements = mixed and not isinstance(gt_item, StructuredModel)
                if scored_as_elements or is_refused_pair(
                    gt_item, pred_item, mixed=mixed
                ):
                    if scored_as_elements:
                        clips[-1] = info.clip_under_threshold
                    threshold_corrected_pairs.append((gt_idx, pred_idx, raw_score))
                    unclipped_pairs.append((gt_idx, pred_idx, raw_score))
                    moved_pairs.append(False)
                    continue

                # Use individual comparison with threshold application (same as .compare_with())
                if type(gt_item).compare_with is StructuredModel.compare_with:
                    child_context = None
                    if matching is not None and matching["verdicts"][pair_index]:
                        child_context = ReportingContext()
                        matching["pair_results"][(gt_idx, pred_idx)] = child_context
                    engine = ComparisonEngine(gt_item)
                    individual_result = engine.compare_with(
                        pred_item, _report_context=child_context
                    )
                    unclipped_score = (
                        None
                        if individual_result.get("unscored")
                        else engine.unclipped_score
                    )
                    moved_pairs.append(engine.score_moves)
                else:
                    # Preserve custom compare_with overrides, which may not
                    # expose an internal traversal for report reuse.
                    individual_result = gt_item.compare_with(pred_item)
                    unclipped_score = (
                        None
                        if individual_result.get("unscored")
                        else individual_result["overall_score"]
                    )
                    moved_pairs.append(False)
                threshold_applied_score = (
                    None
                    if individual_result.get("unscored")
                    else individual_result["overall_score"]
                )
                unclipped_pairs.append((gt_idx, pred_idx, unclipped_score))

                threshold_corrected_pairs.append(
                    (gt_idx, pred_idx, threshold_applied_score)
                )
            else:
                threshold_corrected_pairs.append((gt_idx, pred_idx, raw_score))
                unclipped_pairs.append((gt_idx, pred_idx, raw_score))
                moved_pairs.append(False)

        # Unscored matched objects and unmatched GT objects with nothing asked
        # remain valid object-level matches/omissions, but contribute neither a
        # numeric score nor list-score coverage.
        if unscored_flags is None:
            from .hungarian_helper import is_unscored_gt_item

            unscored_flags = [is_unscored_gt_item(item) for item in gt_list]
        scoring_pairs, scoring_gt_list, scoring_pred_list, unscored_gt_indices = (
            partition_scored_pairs(
                threshold_corrected_pairs, gt_list, pred_list, unscored_flags
            )
        )

        # Preserve the existing empty-list semantics. Return (None, None) only
        # when matched objects exist and no unmatched objects remain on either
        # side; otherwise score the remaining unmatched objects against coverage.
        if not scoring_pairs:
            if not matched_pairs and not gt_list and not pred_list:
                return 1.0, 1.0
            if unscored_gt_indices and not scoring_gt_list and not scoring_pred_list:
                return None, None

        # Feeds the score only: counts come from `verdicts` (the element
        # class's `match_threshold`), and the field's clip is applied below.
        classification_threshold = 0.01

        match_result = ComparisonHelper.unordered_list_metrics(
            scoring_pairs,
            scoring_gt_list,
            scoring_pred_list,
            classification_threshold,
        )
        scoring_unclipped_pairs = [
            (gt_idx, pred_idx, unclipped)
            for (_, _, score), (gt_idx, pred_idx, unclipped) in zip(
                threshold_corrected_pairs, unclipped_pairs, strict=True
            )
            if score is not None
        ]
        raw_score = ComparisonHelper.unordered_list_metrics(
            scoring_unclipped_pairs,
            scoring_gt_list,
            scoring_pred_list,
            classification_threshold,
        ).get("raw_overall_score", 0.0)

        # `clip_under_threshold` on the list field: a pair the element class's
        # `match_threshold` rejected (an FD, per `verdicts`) contributes 0.0
        # instead of its partial score (#415). It defaults to off, so a list
        # that does not set it scores as before. An unscored pair stays out. The counts were settled by
        # `verdicts` and do not move, and `raw_score` stays unclipped.
        if any(clips) and verdicts is not None:
            clipped_pairs = [
                (gt_idx, pred_idx, 0.0 if clips_pair and not is_match else score)
                for (gt_idx, pred_idx, score), is_match, clips_pair in zip(
                    threshold_corrected_pairs, verdicts, clips, strict=True
                )
                if score is not None
            ]
            match_result = ComparisonHelper.unordered_list_metrics(
                clipped_pairs,
                scoring_gt_list,
                scoring_pred_list,
                classification_threshold,
            )

        # compare() never clips, so any pair that moves moves it.
        self._raw_moves = any(moved_pairs)
        # A pair clipped to 0.0 stays there whatever its own score does.
        self._score_moves = self._raw_moves and (
            not clip
            or verdicts is None
            or any(m and ok for m, ok in zip(moved_pairs, verdicts))
        )
        score = match_result.get("overall_score", 0.0)
        return score, raw_score

    def _calculate_nested_field_metrics(
        self,
        gt_list: List["StructuredModel"],
        pred_list: List["StructuredModel"],
        matched_pairs: List,
        verdicts: List[bool],
    ) -> Dict[str, Dict[str, Any]]:
        """Calculate field-level details for nested structure with threshold-gated recursion.

        Only generates nested field metrics for object pairs whose similarity meets
        match_threshold (``ThresholdHelper.is_above_threshold``). Poor matches and
        unmatched items are treated as atomic units without field-level analysis.

        Args:
            gt_list: Ground truth list
            pred_list: Predicted list
            matched_pairs: List of (gt_idx, pred_idx, similarity) tuples
            verdicts: Object-level acceptance decisions from scoring

        Returns:
            Dictionary mapping field names to their metrics
        """
        field_details = {}

        # Absent elements were dropped upstream, so the first StructuredModel
        # sources the field schema.
        first_index, first_model = next(
            (
                (index, item)
                for index, item in enumerate(gt_list)
                if isinstance(item, StructuredModel)
            ),
            (None, None),
        )
        if first_model is not None:
            model_class = first_model.__class__

            # Filter to good matches only - poor matches get no recursive analysis
            good_matched_pairs = [
                (gt_idx, pred_idx, similarity)
                for (gt_idx, pred_idx, similarity), is_match in zip(
                    matched_pairs, verdicts
                )
                if is_match
                and gt_idx < len(gt_list)
                and pred_idx < len(pred_list)
                and isinstance(gt_list[gt_idx], StructuredModel)
            ]

            if good_matched_pairs:
                # A list may hold more than one model class. As at top level,
                # a pair is classified on its GT item's own fields, so collect
                # the fields of every class, the first element's first.
                classes = [model_class] + [
                    type(gt_list[gt_idx]) for gt_idx, _, _ in good_matched_pairs
                ]
                sub_field_names = dict.fromkeys(
                    name for cls in classes for name in cls.model_fields
                )
                # If the first element's pair is not a match, the first matched
                # element may be of another class, so each pair is read by its
                # own class rather than handed that one's annotation.
                first_is_matched = any(
                    gt_idx == first_index for gt_idx, _, _ in good_matched_pairs
                )

                for sub_field_name in sub_field_names:
                    if sub_field_name == "extra_fields":
                        continue

                    pairs = [
                        pair
                        for pair in good_matched_pairs
                        if sub_field_name in type(gt_list[pair[0]]).model_fields
                    ]
                    owner = type(gt_list[pairs[0][0]]) if pairs else model_class
                    reader = owner if first_is_matched else None
                    # Before #400 only the first element's class was read, and a
                    # field it did not route as a nested model or a list never
                    # reached the dispatcher. Such a field counts a pair the
                    # dispatcher raises on, rather than raise.
                    may_fall_back = not _routes_directly(model_class, sub_field_name)

                    # Check if this field is a List[StructuredModel] that needs hierarchical treatment
                    field_info = owner.model_fields.get(sub_field_name)
                    is_hierarchical_field = (
                        field_info and owner._is_structured_field_type(field_info)
                    )

                    if is_hierarchical_field:
                        # Handle hierarchical fields with recursive aggregation - ONLY for good matches
                        field_details[sub_field_name] = self._handle_hierarchical_field(
                            sub_field_name,
                            gt_list,
                            pred_list,
                            pairs,
                            reader,
                            may_fall_back,
                        )
                    else:
                        # Handle primitive fields with simple aggregation - ONLY for good matches
                        field_details[sub_field_name] = (
                            self._handle_non_hierarchical_field(
                                sub_field_name,
                                gt_list,
                                pred_list,
                                pairs,
                                owner,
                                reader,
                                may_fall_back,
                            )
                        )

        return field_details

    @staticmethod
    def _dispatch_pairs(
        sub_field_name: str,
        gt_list: List["StructuredModel"],
        pred_list: List["StructuredModel"],
        matched_pairs: List,
        reader: Optional[type] = None,
        may_fall_back: bool = False,
    ) -> List[Dict[str, Any]]:
        """Classify one sub-field of each matched pair, as at top level.

        Each pair goes through the GT item's dispatcher. A prediction of
        another class may not have the field, so it reads as missing, as at top
        level.

        Args:
            reader: The class whose annotation of the sub-field decides how
                every pair is read, or ``None`` for each pair's GT item's
                class. A sub-field it declares as neither a nested model nor a
                list, such as ``Any`` or ``Union[A, B]``, is read by value.
                Two rules then differ from the dispatcher, which picks null
                rules from the annotation. An empty list is null, as the
                classification docs say, so two absent values are a TN and an
                absent list facing a non-list reads as ``None``; two lists
                still go to the list comparator. If the
                dispatcher raises, two lists are classified by
                :func:`_comparator_result`, and two models by
                :func:`_compare_with_result`.
            may_fall_back: Whether a pair not read by value is classified the
                same way when the dispatcher raises, rather than raise. True
                for a sub-field the list's first element's class does not
                route as a nested model or a list, which before #400 never
                reached the dispatcher.
        """
        pair_results = []
        for gt_idx, pred_idx, _ in matched_pairs:
            if gt_idx < len(gt_list) and pred_idx < len(pred_list):
                gt_item = gt_list[gt_idx]
                gt_sub_value = getattr(gt_item, sub_field_name, None)
                pred_sub_value = getattr(pred_list[pred_idx], sub_field_name, None)
                field_info = type(gt_item).model_fields.get(sub_field_name)
                field_extra = getattr(field_info, "json_schema_extra", None)

                # An unasked decision field contributes no nested evaluation metrics.
                if gt_sub_value is None and getattr(
                    field_extra, "_decision_spec", None
                ):
                    continue
                by_value = not _routes_directly(reader or type(gt_item), sub_field_name)

                if by_value:
                    gt_absent = _is_absent(gt_sub_value)
                    pred_absent = _is_absent(pred_sub_value)
                    if gt_absent and pred_absent:
                        weight = gt_item._get_comparison_info(sub_field_name).weight
                        pair_results.append(
                            ResultHelper.create_true_negative_result(weight)
                        )
                        continue
                    if not (
                        isinstance(gt_sub_value, list)
                        and isinstance(pred_sub_value, list)
                    ):
                        gt_sub_value = None if gt_absent else gt_sub_value
                        pred_sub_value = None if pred_absent else pred_sub_value

                try:
                    pair_result = gt_item._dispatch_field_comparison(
                        sub_field_name, gt_sub_value, pred_sub_value
                    )
                except (AttributeError, TypeError):
                    if not (by_value or may_fall_back):
                        raise
                    if isinstance(gt_sub_value, list) and isinstance(
                        pred_sub_value, list
                    ):
                        pair_result = _comparator_result(
                            gt_item, sub_field_name, gt_sub_value, pred_sub_value
                        )
                    elif isinstance(gt_sub_value, StructuredModel) and isinstance(
                        pred_sub_value, StructuredModel
                    ):
                        pair_result = _compare_with_result(
                            gt_item, sub_field_name, gt_sub_value, pred_sub_value
                        )
                    else:
                        raise
                if pair_result is not None:
                    pair_results.append(pair_result)
        return pair_results

    def _handle_hierarchical_field(
        self,
        sub_field_name: str,
        gt_list: List["StructuredModel"],
        pred_list: List["StructuredModel"],
        matched_pairs: List,
        reader: Optional[type] = None,
        may_fall_back: bool = False,
    ) -> Dict[str, Any]:
        """Handle hierarchical List[StructuredModel] fields via recursive aggregation.

        Recurses to handle arbitrary nesting depth.

        Args:
            reader, may_fall_back: As for :meth:`_dispatch_pairs`.
        """

        # Process good matched pairs only
        pair_results = self._dispatch_pairs(
            sub_field_name, gt_list, pred_list, matched_pairs, reader, may_fall_back
        )

        # Use recursive aggregation function
        aggregated_result = self._recursive_aggregate_metrics(pair_results)

        # Add derived metrics recursively
        self._add_derived_metrics_recursively(aggregated_result)

        # The mean over the matched pairs. List matching ignores order, so a
        # reported score must too; `fmean` sums exactly, so it does (#428).
        for key in (
            "raw_similarity_score",
            "similarity_score",
            "threshold_applied_score",
        ):
            scores = [
                result[key]
                for result in pair_results
                if key in result and result[key] is not None
            ]
            if scores:
                aggregated_result[key] = fmean(scores)
        if pair_results and "weight" in pair_results[0]:
            aggregated_result["weight"] = pair_results[0]["weight"]

        return (
            aggregated_result
            if pair_results
            else {"overall": {"tp": 0, "fa": 0, "fd": 0, "fp": 0, "tn": 0, "fn": 0}}
        )

    def _recursive_aggregate_metrics(
        self, pair_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Recursively aggregate metrics from multiple pair results - handles arbitrary depth."""
        aggregated = {
            "overall": {"tp": 0, "fa": 0, "fd": 0, "fp": 0, "tn": 0, "fn": 0},
            "fields": {},
        }

        for pair_result in pair_results:
            # Aggregate overall metrics
            if "overall" in pair_result:
                for metric in ["tp", "fa", "fd", "fp", "tn", "fn"]:
                    aggregated["overall"][metric] += pair_result["overall"].get(
                        metric, 0
                    )

            if "fieldless_items" in pair_result:
                aggregated["fieldless_items"] = (
                    aggregated.get("fieldless_items", 0)
                    + pair_result["fieldless_items"]
                )

            # Recursively aggregate fields
            if "fields" in pair_result:
                aggregated["fields"] = self._recursive_merge_fields(
                    aggregated["fields"], pair_result["fields"]
                )

        return aggregated

    def _recursive_merge_fields(
        self, target_fields: Dict[str, Any], source_fields: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Recursively merge field metrics - TRUE recursion for arbitrary depth."""
        for field_name, field_metrics in source_fields.items():
            if field_name not in target_fields:
                # Initialize field in target with same structure as source
                if "overall" in field_metrics:
                    # Hierarchical structure
                    target_fields[field_name] = {
                        "overall": {
                            "tp": 0,
                            "fa": 0,
                            "fd": 0,
                            "fp": 0,
                            "tn": 0,
                            "fn": 0,
                        },
                        "fields": {},
                    }
                else:
                    # Flat structure
                    target_fields[field_name] = {
                        "tp": 0,
                        "fa": 0,
                        "fd": 0,
                        "fp": 0,
                        "tn": 0,
                        "fn": 0,
                    }

            # Aggregate metrics based on structure type
            if "overall" in field_metrics:
                # Hierarchical structure - aggregate overall and recurse into fields
                for metric in ["tp", "fa", "fd", "fp", "tn", "fn"]:
                    target_fields[field_name]["overall"][metric] += field_metrics[
                        "overall"
                    ].get(metric, 0)

                if "fieldless_items" in field_metrics:
                    target_fields[field_name]["fieldless_items"] = (
                        target_fields[field_name].get("fieldless_items", 0)
                        + field_metrics["fieldless_items"]
                    )

                # RECURSIVE CALL: Handle nested fields at arbitrary depth
                if "fields" in field_metrics:
                    if "fields" not in target_fields[field_name]:
                        target_fields[field_name]["fields"] = {}
                    target_fields[field_name]["fields"] = self._recursive_merge_fields(
                        target_fields[field_name]["fields"], field_metrics["fields"]
                    )
            else:
                # Flat structure - aggregate directly
                for metric in ["tp", "fa", "fd", "fp", "tn", "fn"]:
                    target_fields[field_name][metric] += field_metrics.get(metric, 0)

        return target_fields

    def _add_derived_metrics_recursively(self, metrics_dict: Dict[str, Any]) -> None:
        """Recursively add derived metrics to all levels of the structure."""
        metrics_helper = MetricsHelper()

        # Add derived metrics to overall if present
        if "overall" in metrics_dict:
            metrics_dict["overall"]["derived"] = (
                metrics_helper.calculate_derived_metrics(metrics_dict["overall"])
            )

        # Recursively process fields
        if "fields" in metrics_dict:
            for field_name, field_data in metrics_dict["fields"].items():
                if "overall" in field_data:
                    # Hierarchical structure - the recursion adds its derived metrics
                    self._add_derived_metrics_recursively(field_data)  # RECURSIVE CALL
                elif "tp" in field_data:
                    # Flat structure with metrics - add derived metrics directly
                    field_data["derived"] = metrics_helper.calculate_derived_metrics(
                        field_data
                    )
                # If neither "overall" nor "tp" is present, it might be an empty structure - skip

    def _handle_non_hierarchical_field(
        self,
        sub_field_name: str,
        gt_list: List["StructuredModel"],
        pred_list: List["StructuredModel"],
        matched_pairs: List,
        owner: type,
        reader: Optional[type] = None,
        may_fall_back: bool = False,
    ) -> Dict[str, Any]:
        """Handle non-hierarchical fields with aggregation across matched pairs.

        Handles both true primitive fields (str, int, etc.) and simple list fields
        (List[str], List[int], etc.). Every pair is classified through
        _dispatch_field_comparison, as at top level, so a simple list field uses
        PrimitiveListComparator for element-level comparison, and keeps its
        nested ``fields``. In any other field, such as ``Any`` or
        ``Union[A, B]``, a model keeps its nested ``fields`` for ``aggregate``
        when every pair has them. A model of another class than the GT value is
        an FD, with none.

        Args:
            owner: The model class that declares ``sub_field_name``, whose
                annotation decides the result's shape.
            reader, may_fall_back: As for :meth:`_dispatch_pairs`.

        See: https://github.com/awslabs/stickler/issues/33
        """
        is_simple_list = _annotation_is_list(
            owner.model_fields[sub_field_name].annotation
        )
        # Classify through the dispatcher, as top level does. Calling the
        # comparator directly skipped its guards, so a dict it cannot score
        # raised instead of scoring an FD (#400). A list-annotated field, such
        # as `Union[str, List[str]]`, already sent every pair straight to the
        # dispatcher, so it is not read by value.
        pair_results = self._dispatch_pairs(
            sub_field_name, gt_list, pred_list, matched_pairs, reader, may_fall_back
        )
        aggregated_result = self._recursive_aggregate_metrics(pair_results)

        # `aggregate` sums a node's children when it has any, so keep the
        # subtree only if every pair has one. Otherwise a pair with flat
        # counts, such as a model against `None`, would drop out of it.
        every_pair_has_fields = bool(pair_results) and all(
            result.get("fields") for result in pair_results
        )
        if not is_simple_list and not every_pair_has_fields:
            # A leaf: counts only, as before.
            return {"overall": aggregated_result["overall"]}

        self._add_derived_metrics_recursively(aggregated_result)
        return aggregated_result


def _routes_directly(cls: type, field_name: str) -> bool:
    """Whether ``cls`` declares ``field_name`` as a nested model or a list.

    Such a field, such as ``Optional[Inner]`` or ``List[Any]``, goes to the
    dispatcher directly. Any other, such as ``Any`` or ``Union[A, B]``, is read
    by value first. A field ``cls`` does not declare is neither.
    """
    info = cls.model_fields.get(field_name)
    return info is not None and (
        cls._is_structured_field_type(info) or _annotation_is_list(info.annotation)
    )


def _is_absent(value: Any) -> bool:
    """Whether a value is absent, by its own type rather than its annotation."""
    if isinstance(value, list):
        return NullHelper.is_effectively_null_for_lists(value)
    return NullHelper.is_effectively_null_for_primitives(value)


def _compare_with_result(
    gt_item: "StructuredModel", sub_field_name: str, gt_value: Any, pred_value: Any
) -> Optional[Dict[str, Any]]:
    """One TP or FD for two models in a list item, from ``gt_value.compare_with()``.

    The verdict is ``gt_value.compare_with(pred_value)`` against the field's
    threshold. Used for two models of one class when the dispatcher raises: the
    item's ``compare_with()`` returns a score without recursing, so the pair
    keeps the count it had before #400. If the models' own ``compare_with()`` recurses, it raises the
    same way. No nested ``fields`` are kept, so ``aggregate`` counts the pair
    as this one TP or FD.
    """
    threshold = gt_item._get_comparison_info(sub_field_name).threshold
    result = gt_value.compare_with(pred_value)
    if result.get("unscored") or result["overall_score"] is None:
        return None
    return _tp_or_fd(result["overall_score"], threshold)


def _comparator_result(
    gt_item: "StructuredModel", sub_field_name: str, gt_value: list, pred_value: list
) -> Dict[str, Any]:
    """One TP or FD from the field's comparator, for two lists the dispatcher cannot score.

    The dispatcher scores a list whose first GT element is a model as a list of
    models. That raises when a matched GT element has no ``compare_with()``, or
    when a prediction is a plain pydantic model. At top level, and in a list
    item whose ``compare_with()`` recurses, scoring the item raises first. An
    item whose ``compare_with()`` returns a score without recursing never
    scores the field, so the pair keeps the count it had before #400: the
    comparator's score for the two lists, absent elements dropped, against the
    field's threshold. No nested ``fields`` are kept.
    """
    info = gt_item._get_comparison_info(sub_field_name)
    score = info.comparator.compare(
        NullHelper.present(gt_value), NullHelper.present(pred_value)
    )
    return _tp_or_fd(score, info.threshold)


def _tp_or_fd(score: float, threshold: float) -> Dict[str, Any]:
    """A TP if ``score`` meets ``threshold``, else an FD, with no nested ``fields``."""
    if ThresholdHelper.is_above_threshold(score, threshold):
        counts = {"tp": 1, "fa": 0, "fd": 0, "fp": 0, "tn": 0, "fn": 0}
    else:
        counts = {"tp": 0, "fa": 0, "fd": 1, "fp": 1, "tn": 0, "fn": 0}
    return {"overall": counts, "fields": {}}


# Import needed at bottom to avoid circular imports
from .structured_model import StructuredModel, _annotation_is_list  # noqa: E402
