"""Comparison dispatcher for StructuredModel field comparisons.

This module provides the ComparisonDispatcher class that routes field comparisons
to appropriate handlers based on field type and null states.
"""

from typing import Any, Dict, Optional

from pydantic import BaseModel

from .comparison_helper import (
    is_model_list_pair,
    list_pair_is_one_value,
    scalar_pair_comparator,
)
from .configuration_helper import ConfigurationHelper
from .null_helper import NullHelper
from .reporting_context import ReportingContext
from .result_helper import ResultHelper
from .structured_model import StructuredModel
from .unopened_counts import holds_models, unopened_counts


class ComparisonDispatcher:
    """Dispatches field comparisons to appropriate handlers based on field type.

    This class is responsible for routing field comparisons to the correct
    comparison handler based on:
    - Field type (primitive, list, structured)
    - Null states (None, empty lists, etc.)
    - Hierarchical structure requirements

    It uses match-statement based dispatch for clear, traceable logic flow.
    """

    def __init__(
        self,
        model: "StructuredModel",
        report_context: Optional[ReportingContext] = None,
    ):
        """Initialize dispatcher with the ground truth model.

        Args:
            model: The ground truth StructuredModel instance
        """
        self.model = model
        self.report_context = report_context

        # Initialize comparators lazily to avoid circular imports
        self._field_comparator = None
        self._primitive_list_comparator = None
        self._structured_list_comparator = None

    @property
    def field_comparator(self):
        """Lazy initialization of FieldComparator."""
        if self._field_comparator is None:
            from .field_comparator import FieldComparator

            self._field_comparator = FieldComparator(self.model, self.report_context)
        return self._field_comparator

    @property
    def primitive_list_comparator(self):
        """Lazy initialization of PrimitiveListComparator."""
        if self._primitive_list_comparator is None:
            from .primitive_list_comparator import PrimitiveListComparator

            self._primitive_list_comparator = PrimitiveListComparator(
                self.model, self.report_context
            )
        return self._primitive_list_comparator

    @property
    def structured_list_comparator(self):
        """Lazy initialization of StructuredListComparator."""
        if self._structured_list_comparator is None:
            from .structured_list_comparator import StructuredListComparator

            self._structured_list_comparator = StructuredListComparator(
                self.model, self.report_context
            )
        return self._structured_list_comparator

    def moving_fields(self) -> tuple[list[str], list[str]]:
        """Fields whose score the 1.3.0 rule for absent fields would move.

        First those that move this object's ``compare_with()`` score, then those
        that move its ``compare()`` score. See ``score_change_notice``.
        """
        moving: list[str] = []
        raw_moving: list[str] = []
        if self._field_comparator is not None:
            moving += self._field_comparator.moving_fields
            raw_moving += self._field_comparator.raw_moving_fields
        if self._structured_list_comparator is not None:
            moving += self._structured_list_comparator.moving_fields
            raw_moving += self._structured_list_comparator.raw_moving_fields
        return moving, raw_moving

    def dispatch_field_comparison(
        self, field_name: str, gt_val: Any, pred_val: Any
    ) -> Dict[str, Any]:
        """Dispatch field comparison using match-based routing.

        This is the core dispatch logic that routes to the appropriate
        comparison handler based on field type and null states.

        The dispatch follows this decision tree:
        1. Check if field is a list type → handle list-specific null cases
        2. Check for primitive null cases → handle TN/FA/FN
        3. Route based on value types:
           - Primitive types → FieldComparator
           - List types → PrimitiveListComparator or StructuredListComparator
           - StructuredModel types → FieldComparator
           - Mismatched types → FD result

        Args:
            field_name: Name of the field being compared
            gt_val: Ground truth value
            pred_val: Predicted value

        Returns:
            Comparison result with structure:
            {
                "overall": {"tp": int, "fa": int, "fd": int, "fp": int, "tn": int, "fn": int},
                "fields": dict,  # Present for hierarchical fields
                "raw_similarity_score": float,
                "similarity_score": float,
                "threshold_applied_score": float,
                "weight": float
            }
        """
        result = self._dispatch(field_name, gt_val, pred_val)
        # A model that is missing, extra or beside something else has no fields
        # in the result, so its values are counted for `aggregate` here.
        if (
            not result.get("fields")
            and "unopened" not in result
            and (holds_models(gt_val) or holds_models(pred_val))
            and not (result["overall"]["tp"] or result["overall"]["tn"])
        ):
            result["unopened"] = unopened_counts([(gt_val, pred_val)])
        return result

    def _dispatch(
        self, field_name: str, gt_val: Any, pred_val: Any
    ) -> Dict[str, Any]:
        """The routing :meth:`dispatch_field_comparison` describes."""
        # ============================================================================
        # STEP 1: Get field configuration
        # ============================================================================
        # Extract field-specific settings (weight, threshold, comparator) from the
        # model's field configuration. These settings control how the field is compared.
        info = self.model._get_comparison_info(field_name)
        weight = info.weight
        threshold = info.threshold

        # ============================================================================
        # STEP 2: Determine field type and null states
        # ============================================================================
        # Check if this field is ANY list type (including Optional[List[str]],
        # Optional[List[StructuredModel]], etc.). This determines which dispatch
        # path to take.
        is_list_field = self.model._is_list_field(field_name)

        # Get hierarchical needs for both ground truth and prediction.
        # These flags control whether we need to maintain hierarchical structure
        # for list fields (e.g., List[StructuredModel] vs List[str]).
        gt_needs_hierarchy = self.model._should_use_hierarchical_structure(
            gt_val, field_name
        )
        pred_needs_hierarchy = self.model._should_use_hierarchical_structure(
            pred_val, field_name
        )

        # A list the comparator reads as one value, such as a box, is one
        # decision: one TP or FD, and one FN or FA against an absent side,
        # as a tuple-typed box already is (#635).
        if list_pair_is_one_value(
            self.model.__class__, field_name, info.comparator, gt_val, pred_val
        ):
            if NullHelper.is_effectively_null_for_lists(gt_val):
                return ResultHelper.create_false_alarm_result(weight)
            if NullHelper.is_effectively_null_for_lists(pred_val):
                return ResultHelper.create_false_negative_result(weight)
            return self.field_comparator.compare_primitive_with_scores(
                gt_val, pred_val, field_name
            )

        # ============================================================================
        # STEP 3: Handle list field null cases (early exit)
        # ============================================================================
        # For list fields, we need special handling of null cases (None or empty lists).
        # This includes:
        # - Both None/empty → TN (True Negative)
        # - GT None/empty, Pred populated → FA (False Alarm)
        # - GT populated, Pred None/empty → FN (False Negative)
        # - Both populated → Continue to type-based dispatch (returns None)
        if is_list_field:
            list_result = self.handle_list_field_dispatch(gt_val, pred_val, weight)
            if list_result is not None:
                # Early exit: null case handled, return result
                return list_result
            # If None returned, both lists are populated - continue to type-based dispatch

        # ============================================================================
        # STEP 4: Handle primitive field null cases (early exit)
        # ============================================================================
        # For non-hierarchical primitive fields, handle null cases using match statements.
        # This provides clear, traceable logic for:
        # - Both null → TN (True Negative)
        # - GT null, Pred non-null → FA (False Alarm)
        # - GT non-null, Pred null → FN (False Negative)
        # - Both non-null → Continue to type-based dispatch
        if not (gt_needs_hierarchy or pred_needs_hierarchy):
            gt_effectively_null_prim = NullHelper.is_effectively_null_for_primitives(
                gt_val
            )
            pred_effectively_null_prim = NullHelper.is_effectively_null_for_primitives(
                pred_val
            )

            match (gt_effectively_null_prim, pred_effectively_null_prim):
                case (True, True):
                    # Both null → True Negative
                    return ResultHelper.create_true_negative_result(weight)
                case (True, False):
                    # GT null, Pred non-null → False Alarm
                    return ResultHelper.create_false_alarm_result(weight)
                case (False, True):
                    # GT non-null, Pred null → False Negative
                    return ResultHelper.create_false_negative_result(weight)
                case _:
                    # Both non-null, continue to type-based dispatch
                    pass

        # ============================================================================
        # STEP 5: Type-based dispatch to specialized comparators
        # ============================================================================
        # Route the comparison to the appropriate handler based on the runtime types
        # of the ground truth and prediction values. This is the core dispatch logic.

        # CASE 1: A pair of non-structured values, for the field's comparator.
        # `scalar_pair_comparator` is the rule, shared with
        # compare_field_raw so compare() and compare_with() agree: a declared
        # comparator is always called, and an inferred one sees str/int/float,
        # numbers incl. Decimal, and related date/time/UUID/Enum values, or
        # gives way to ExactComparator for two tuples or two sets (#391).
        # Before #383 only str/int/float got here; everything else fell
        # through to CASE 6 and scored 0.0 without the comparator being called.
        pair_comparator = scalar_pair_comparator(
            info.comparator,
            gt_val,
            pred_val,
            comparator_explicit=info.comparator_explicit,
        )
        if pair_comparator is not None:
            return self.field_comparator.compare_primitive_with_scores(
                gt_val, pred_val, field_name, comparator=pair_comparator
            )

        # CASE 2: Both are lists (non-empty, null/empty cases already handled in STEP 3)
        # Determine if this is a structured list or primitive list by inspecting elements
        elif isinstance(gt_val, list) and isinstance(pred_val, list):
            if is_model_list_pair(gt_val, pred_val):
                # Delegate to StructuredListComparator for List[StructuredModel]
                return self.structured_list_comparator.compare_struct_list_with_scores(
                    gt_val, pred_val, field_name
                )
            else:
                # Delegate to PrimitiveListComparator for List[primitive]
                return (
                    self.primitive_list_comparator.compare_primitive_list_with_scores(
                        gt_val, pred_val, field_name
                    )
                )

        # CASE 3: Two nested StructuredModels of one class
        # Delegate to FieldComparator for nested object comparison
        elif isinstance(gt_val, StructuredModel) and type(gt_val) is type(pred_val):
            return self.field_comparator.compare_structured_field(
                gt_val, pred_val, field_name, threshold
            )

        # CASE 4/5: Dicts and plain BaseModels are scored as whole objects. Two
        # StructuredModels of different classes also land here, and are refused.
        # The shared gate checks shape and comparator support (#297, #319).
        # Pass values unchanged: the comparator decides coercion (#135).
        # Reuse the resolved comparator without another configuration lookup.
        elif (isinstance(gt_val, dict) and isinstance(pred_val, dict)) or (
            isinstance(gt_val, BaseModel) and isinstance(pred_val, BaseModel)
        ):
            if not ConfigurationHelper.can_compare_object_pair(
                self.model.__class__, field_name, info.comparator, gt_val, pred_val
            ):
                return self._not_comparable(weight)

            return self.field_comparator.compare_primitive_with_scores(
                gt_val, pred_val, field_name
            )

        # CASE 6: Mismatched types (e.g., str vs int, list vs str, struct vs primitive)
        # This is a False Discovery - types don't match
        else:
            return self._not_comparable(weight)

    @staticmethod
    def _not_comparable(weight: float) -> Dict[str, Any]:
        """One false discovery, scoring 0.0: the pair cannot be compared.

        Object-pair refusals and mismatched types share this result shape.
        ``not_comparable`` marks it, so a reader of the field result does not
        take the 0.0 for a compared score, which a threshold of 0.0 would
        accept as a match (#509).
        """
        return {
            "overall": {"tp": 0, "fa": 0, "fd": 1, "fp": 1, "tn": 0, "fn": 0},
            "fields": {},
            "raw_similarity_score": 0.0,
            "similarity_score": 0.0,
            "threshold_applied_score": 0.0,
            "weight": weight,
            "not_comparable": True,
        }

    def handle_list_field_dispatch(
        self, gt_val: Any, pred_val: Any, weight: float
    ) -> Optional[Dict[str, Any]]:
        """Handle list field comparison with early exit for null cases.

        This method handles special cases for list fields:
        - Both None/empty → True Negative
        - GT None/empty, Pred populated → False Alarm
        - GT populated, Pred None/empty → False Negative
        - Both populated → Return None to continue processing

        Args:
            gt_val: Ground truth list value (may be None or empty)
            pred_val: Predicted list value (may be None or empty)
            weight: Field weight for scoring

        Returns:
            Comparison result dictionary if early exit needed (null cases),
            None if both lists are populated and should continue to type-based dispatch
        """
        # Check if lists are effectively null (None, empty, or only None elements)
        # This is different from primitive null checking because empty lists
        # are semantically meaningful for list fields
        gt_effectively_null = NullHelper.is_effectively_null_for_lists(gt_val)
        pred_effectively_null = NullHelper.is_effectively_null_for_lists(pred_val)

        # Use match statement for clear, traceable dispatch logic
        # Leverage helper methods to avoid code duplication
        match (gt_effectively_null, pred_effectively_null):
            case (True, True):
                # CASE 1: Both None or empty lists → True Negative
                # This is a perfect match - both sides agree there's no data
                return ResultHelper.create_true_negative_result(weight)
            case (True, False):
                # CASE 2: GT=None/empty, Pred=populated list → False Alarm
                # The prediction has data that shouldn't be there
                # Only present elements count: a None element is absent (#386).
                # A value that is not a list counts once.
                count = (
                    len(NullHelper.present(pred_val))
                    if isinstance(pred_val, list)
                    else 1
                )
                return ResultHelper.create_false_alarm_result(weight, count)
            case (False, True):
                # CASE 3: GT=populated list, Pred=None/empty → False Negative
                # The prediction is missing data that should be there
                count = (
                    len(NullHelper.present(gt_val)) if isinstance(gt_val, list) else 1
                )
                return ResultHelper.create_false_negative_result(weight, count)
            case _:
                # CASE 4: Both non-null and non-empty
                # Return None to signal that we should continue to type-based dispatch
                # The actual list comparison will be handled by PrimitiveListComparator
                # or StructuredListComparator depending on element type
                return None
