"""
Comparison configuration for structured model fields.
"""

from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from typing import Any, Dict, Optional, get_args, get_origin

from stickler.comparators.base import BaseComparator
from stickler.comparators.levenshtein import LevenshteinComparator

from .optional_annotation import unwrap_annotated, unwrap_optional
from .threshold_helper import ThresholdHelper


def _may_hold_a_tuple_or_set(annotation: Any, element: bool = False) -> bool:
    """Whether a value of ``annotation``, or an element of its list, may be one.

    ``Any``, ``object`` and a bare ``Sequence`` admit a tuple. A field typed
    ``Sequence[...]`` stores a tuple as a list (#664), so it is read as a list
    is: by its elements, which keep the type they were given. A union of one of
    these with another type is not looked into, so a report says less than it
    could there, and never claims a rule the field cannot use.

    Args:
        annotation: The field's annotation, or the type of its elements.
        element: Whether ``annotation`` is the type of a list's elements.
    """
    annotation = unwrap_annotated(unwrap_optional(annotation)[0])
    if annotation is Any or annotation is object:
        return True
    kind = get_origin(annotation) or annotation
    args = get_args(annotation)
    if kind is Sequence and (element or not args):
        return True
    if element:
        return isinstance(kind, type) and issubclass(kind, (tuple, AbstractSet))
    return kind in (list, Sequence) and any(
        _may_hold_a_tuple_or_set(arg, element=True) for arg in args
    )


class ComparableFieldConfig:
    """Container for field comparison configuration.

    This class holds the configuration for how a field should be compared,
    including which comparator to use, the threshold for considering a match,
    and the weight in scoring.

    Attributes:
        comparator: The comparator to use for string similarity
        threshold: Minimum score to consider a match (like ANLS threshold)
        weight: Weight of this field in the overall score calculation
        clip_under_threshold: Whether to zero out scores below threshold
    """

    def __init__(
        self,
        comparator: Optional[BaseComparator] = None,
        threshold: float = 0.5,
        weight: float = 1.0,
        clip_under_threshold: bool = True,
        comparator_explicit: bool = False,
        annotation: Any = None,
    ):
        """Initialize comparison configuration.

        Args:
            comparator: Comparator to use (default: LevenshteinComparator)
            threshold: Minimum similarity score to consider a match (default: 0.5)
            weight: Weight of this field in the overall score (default: 1.0)
            clip_under_threshold: Whether to zero out scores below threshold (default: True)
            comparator_explicit: Whether the field declared ``comparator``, rather
                than it being inferred. A declared comparator is called for any
                pair of non-structured values (#383).
            annotation: The field's annotation, read only by
                ``per_value_exact``.
        """
        self.comparator = comparator or LevenshteinComparator()
        self.comparator_explicit = comparator_explicit
        self.annotation = annotation
        self.threshold = threshold
        self.weight = weight
        self.clip_under_threshold = clip_under_threshold

    @property
    def per_value_exact(self) -> bool:
        """Whether two tuples, or two sets, in this field are compared exactly.

        An inferred comparator does not score such a pair: ``ExactComparator``
        does (#391, #717). False for a declared comparator, which scores every
        pair, and for a field whose annotation does not admit such a value.

        Worked out when read, because only reports need it, and this object is
        built for every field of every pair that list matching scores (#718).
        """
        return not self.comparator_explicit and _may_hold_a_tuple_or_set(
            self.annotation
        )

    @property
    def comparator_description(self) -> str:
        """The comparator's name, saying so when ``per_value_exact`` applies."""
        name = type(self.comparator).__name__
        return (
            f"{name} (tuples and sets compared exactly)"
            if self.per_value_exact
            else name
        )

    def compare(self, value1: Any, value2: Any) -> float:
        """Compare two values and return a similarity score between 0 and 1.

        Args:
            value1: First value to compare
            value2: Second value to compare

        Returns:
            Similarity score between 0.0 and 1.0, with 0.0 if below threshold
        """
        # Handle None values
        if value1 is None or value2 is None:
            return 1.0 if value1 == value2 else 0.0

        # Use the comparator to calculate similarity
        similarity = self.comparator.compare(value1, value2)

        # Apply threshold if clip_under_threshold is enabled
        if self.clip_under_threshold and ThresholdHelper.is_below_threshold(
            similarity, self.threshold
        ):
            return 0.0

        return similarity

    def __repr__(self) -> str:
        """Return string representation."""
        return f"ComparableFieldConfig(comparator={self.comparator}, threshold={self.threshold}, weight={self.weight}, clip_under_threshold={self.clip_under_threshold})"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a serializable dictionary for JSON schema."""
        return {
            "comparator_type": self.comparator.__class__.__name__,
            "comparator_name": getattr(self.comparator, "name", "unknown"),
            "comparator_config": getattr(self.comparator, "config", {}),
            "threshold": self.threshold,
            "weight": self.weight,
            "clip_under_threshold": self.clip_under_threshold,
        }


def add_comparison_schema(schema: Dict[str, Any], info: ComparableFieldConfig) -> None:
    """Add comparison info to a schema."""
    schema["x-comparison"] = info.to_dict()
