"""Field module for structured model evaluation.

This module provides the ComparableField function for creating fields in structured models
with comparison configuration parameters.
"""

from typing import Any, Dict, Optional

from pydantic import Field

from stickler.comparators.base import BaseComparator
from stickler.comparators.levenshtein import LevenshteinComparator

from .threshold_rule import caller_location, normalize_threshold

# The threshold a field gets when it names neither a threshold nor a comparator
# threshold. Kept as a named constant rather than a literal because it is a
# placeholder: the contract says an unspecified field is inferred from its type
# and name, and this value stands in until inference owns that path (#239). It is
# not a meaningful default, it is the historical one.
_LEGACY_DEFAULT_THRESHOLD = 0.5


class _Unset:
    """Type of ``_DEFAULT_UNSET``, so the signature shows ``unset``."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "unset"


# Distinguishes "caller omitted default" from "caller passed default=None".
# Only the pairing with default_factory needs the distinction: pydantic rejects
# the two together, so an omitted default must not be forwarded, while one the
# caller actually wrote must be, or supplying both would silently drop it
# instead of raising. Comparing against None cannot tell the two apart. An
# instance of a class rather than a bare object(), whose repr made
# inspect.signature() and help() show `default: Any = <object object at 0x...>`.
_DEFAULT_UNSET: Any = _Unset()


def _named_comparator_threshold(comparator: BaseComparator) -> Optional[float]:
    """Return the comparator's threshold if the caller named one, else ``None``.

    A field with no threshold of its own adopts one the caller put on the
    comparator, because ``LevenshteinComparator(threshold=0.9)`` is a clear
    statement of intent that was previously discarded in silence.

    It deliberately does NOT adopt a comparator's *default* threshold. Those
    defaults were only ever read by ``binary_compare()``, never as verdict
    thresholds, so they have not been audited as such and several are wrong for
    the job: ``DateComparator`` defaults to ``1.0`` while awarding partial credit
    of ``0.7`` for a year-less match, so adopting it would clip that feature to
    zero. Auditing every comparator's default is separate work (#246).

    The distinction comes from :attr:`BaseComparator.threshold_was_set`, recorded
    at construction. It cannot be recovered here: every comparator resolves its
    own default before calling ``super().__init__``, so ``DateComparator()`` and
    ``DateComparator(threshold=1.0)`` both arrive holding ``1.0``, and comparing
    against the signature default reads both as unset. That is why
    ``BaseComparator.__init__`` takes ``Optional[float] = None``.

    ``getattr`` with a default rather than a bare attribute read: a comparator
    that never chains to ``BaseComparator.__init__`` has no such attribute, and
    the safe reading of "cannot tell" is "not set".

    Named for what it RETURNS -- the threshold, or None -- not as a predicate.
    A boolean-sounding name invites `if _named_comparator_threshold(c):`, which
    silently drops a deliberate `0.0`; this codebase treats that value as
    meaningful enough to carry its own warning. Both callers test `is not None`.
    """
    if not getattr(comparator, "threshold_was_set", False):
        return None
    return getattr(comparator, "threshold", None)


def _mark_unstated(field, *, threshold: bool = False, clip: bool = False) -> None:
    """Record that an importer, not the author, supplied ``threshold`` / ``clip``.

    The importers have defaults ``ComparableField`` cannot express: a JSON Schema
    type default such as ``ExactComparator@1.0`` for an enum, a nested object's
    0.7, an inferred value. They pass the number, then clear the marker here, so
    the markers keep meaning "the author wrote this on the field". Passing the
    number alone marked every imported field as explicitly configured (#334).

    Written onto the closure ``ComparableField`` just returned, which no caller
    holds a reference to yet, so the shared-field hazard in
    ``StructuredModel._install_object_grade_comparators`` does not apply.
    """
    extra = field.json_schema_extra
    if not callable(extra):
        return
    if threshold:
        extra._threshold_explicit = False
    if clip:
        extra._clip_explicit = False


def ComparableField(
    comparator: Optional[BaseComparator] = None,
    threshold: Optional[float] = None,
    weight: float = 1.0,
    default: Any = _DEFAULT_UNSET,
    *,
    clip_under_threshold: Optional[bool] = None,
    required_match: bool = False,
    # Pydantic Field parameters (all optional, just like Field)
    alias: Optional[str] = None,
    description: Optional[str] = None,
    examples: Optional[list] = None,
    **field_kwargs,
):
    """Create a Pydantic Field with comparison metadata.

    This function creates a proper Pydantic Field with embedded comparison configuration,
    enabling both comparison functionality and native Pydantic features like aliases.

    Args:
        comparator: Comparator to use for field comparison (default: LevenshteinComparator)
        threshold: Minimum similarity score to consider a match. ``None`` means
                  "not specified", in which case a threshold the caller set on
                  the comparator applies, since a threshold is only meaningful
                  next to the metric that produced the score. Otherwise 0.5
                  stands in until inference owns that case (#239)::

                      ComparableField(comparator=ExactComparator(threshold=0.9))
                      # 0.9, taken from the comparator

                      ComparableField(comparator=ExactComparator(), threshold=0.8)
                      # 0.8, stated on the field, which always wins

                      ComparableField(comparator=ExactComparator())
                      # 0.5. A comparator's *default* threshold is not adopted;
                      # see _named_comparator_threshold for why.

                  The threshold the field ends up with, its own or the
                  comparator's, must be a number from 0.0 to 1.0; a
                  ``Decimal``, ``Fraction`` or numpy number is converted to
                  ``float``. Anything else (85, -1, "0.9", True, NaN) raises
                  ``ValueError`` when the ``StructuredModel`` class is
                  defined, naming the model, the field, the value and the
                  line of this call. See ``threshold_rule``. Not yet
                  checked then: an ``Annotated`` field that names something
                  defined further down, its type or a value in this call,
                  when its annotation is a string, as every annotation is
                  under ``from __future__ import annotations``.
        weight: Weight of this field in overall score calculation (default: 1.0)
        default: Default value for the field (default: unset, which means
                 None, or what ``default_factory`` returns if one is given).
                 Pass ``default_factory`` instead for a mutable default such
                 as a list or dict; supplying both raises, as in plain pydantic,
                 except ``default=...`` or ``PydanticUndefined``, which
                 pydantic ignores beside a factory, leaving the field optional.
        clip_under_threshold: Whether to zero out scores below threshold
                  (effective default: True). ``None`` means "not specified",
                  which lets a dict-annotated field default it to False so
                  partial credit survives, while an explicit True or False is
                  always honoured. See StructuredModel.__init_subclass__.
        required_match: Whether a score below this field's resolved threshold
                  vetoes the pair when the owning object is matched inside a
                  list of objects (default: False). A vetoed pair is excluded
                  before the assignment. An object left with no allowed
                  partner is a false negative or a false alarm, never a false
                  discovery. A field that is null on one side fails, null on
                  both passes.
                  Supported fields are str, int, float, bool, Enum and Literal,
                  including their Optional forms.
        alias: Pydantic field alias for serialization (default: None)
        description: Field description for documentation (default: None)
        examples: Example values for the field (default: None)
        **field_kwargs: Additional Pydantic Field arguments

    Returns:
        Pydantic Field with embedded comparison metadata

    Example:
        class MyModel(StructuredModel):
            # Basic usage (no alias):
            name: str = ComparableField(threshold=0.8)

            # With alias (new feature):
            email: str = ComparableField(
                threshold=0.9,
                alias="email_address",
                description="User's email",
                examples=["user@example.com"]
            )
    """

    if "aggregate" in field_kwargs:
        raise TypeError(
            "The 'aggregate' parameter was removed in 1.0; it had no effect. "
            "Aggregation is computed automatically for every node in compare_with() "
            "output. Remove the argument. "
            "See https://github.com/awslabs/stickler/issues/226"
        )

    # Create the actual comparator instance
    actual_comparator = comparator or LevenshteinComparator()
    # Whether the CALLER named a comparator. Recorded because the default is
    # resolved here, before the field's annotation is known, so this is the only
    # place the distinction survives. ConfigurationHelper needs it to give a
    # dict-annotated field a comparator that can actually score a mapping
    # without overriding a choice the user made deliberately.
    comparator_was_explicit = comparator is not None
    # Same reasoning for clip: the dict substitution turns it off so partial
    # credit survives, but must not overwrite a value the caller chose.
    clip_was_explicit = clip_under_threshold is not None
    if clip_under_threshold is None:
        clip_under_threshold = True

    # A threshold is only meaningful next to the metric that produced the score:
    # 0.85 means one thing on edit distance and another on a semantic embedding.
    # So a threshold the caller put on the comparator is a statement of intent
    # about this field, and it used to be discarded in silence. A comparator's
    # *default* threshold is not adopted; see _named_comparator_threshold.
    threshold_was_explicit = threshold is not None
    if threshold is None:
        from_comparator = (
            _named_comparator_threshold(actual_comparator)
            if comparator_was_explicit
            else None
        )
        threshold = (
            from_comparator
            if from_comparator is not None
            else _LEGACY_DEFAULT_THRESHOLD
        )
    # A valid Decimal, Fraction or numpy number becomes the float `float()`
    # gives, so the field's metadata, `explain()` and the field threshold both
    # exports write are a float. The comparator keeps the value it was given:
    # one that exports its own threshold (ANLSStarComparator's config) still
    # writes it as given. An invalid one is kept as written, for the error the
    # class raises when it is defined. So is the value as written, for the
    # error a List[StructuredModel] field raises for a valid one.
    threshold_as_written = threshold
    threshold = normalize_threshold(threshold)

    # Create serializable metadata for JSON schema compatibility
    serializable_metadata = {
        "comparator_type": actual_comparator.__class__.__name__,
        "comparator_name": getattr(actual_comparator, "name", "unknown"),
        "comparator_config": getattr(actual_comparator, "config", {}),
        "threshold": threshold,
        "weight": weight,
        "clip_under_threshold": clip_under_threshold,
    }

    # Create json_schema_extra function that stores runtime data
    def json_schema_extra_func(schema: Dict[str, Any]) -> None:
        schema["x-comparison"] = serializable_metadata

    # HYBRID APPROACH: Store runtime instances as function attributes
    # This works around FieldInfo's __slots__ restriction
    json_schema_extra_func._comparator_instance = actual_comparator
    json_schema_extra_func._comparator_explicit = comparator_was_explicit
    json_schema_extra_func._clip_explicit = clip_was_explicit
    json_schema_extra_func._threshold_explicit = threshold_was_explicit
    json_schema_extra_func._threshold = threshold
    json_schema_extra_func._weight = weight
    json_schema_extra_func._required_match = required_match
    json_schema_extra_func._clip_under_threshold = clip_under_threshold
    json_schema_extra_func._comparison_metadata = serializable_metadata
    # `file:line` of this call, for the threshold error, which is raised when
    # the class is defined and so would otherwise point only at its `class` line.
    set_at = caller_location()
    json_schema_extra_func._set_at = set_at
    json_schema_extra_func._threshold_as_written = threshold_as_written

    # Merge with existing json_schema_extra if provided
    existing_json_schema_extra = field_kwargs.get("json_schema_extra", {})
    if callable(existing_json_schema_extra):

        def enhanced_json_schema_extra(schema: Dict[str, Any]) -> None:
            existing_json_schema_extra(schema)
            json_schema_extra_func(schema)

        # Copy our runtime data to the enhanced function
        enhanced_json_schema_extra._comparator_instance = actual_comparator
        enhanced_json_schema_extra._comparator_explicit = comparator_was_explicit
        enhanced_json_schema_extra._clip_explicit = clip_was_explicit
        enhanced_json_schema_extra._threshold_explicit = threshold_was_explicit
        enhanced_json_schema_extra._threshold = threshold
        enhanced_json_schema_extra._weight = weight
        enhanced_json_schema_extra._required_match = required_match
        enhanced_json_schema_extra._clip_under_threshold = clip_under_threshold
        enhanced_json_schema_extra._comparison_metadata = serializable_metadata
        enhanced_json_schema_extra._set_at = set_at
        enhanced_json_schema_extra._threshold_as_written = threshold_as_written
        final_json_schema_extra = enhanced_json_schema_extra
    elif isinstance(existing_json_schema_extra, dict):

        def enhanced_json_schema_extra(schema: Dict[str, Any]) -> None:
            schema.update(existing_json_schema_extra)
            json_schema_extra_func(schema)

        # Copy our runtime data to the enhanced function
        enhanced_json_schema_extra._comparator_instance = actual_comparator
        enhanced_json_schema_extra._comparator_explicit = comparator_was_explicit
        enhanced_json_schema_extra._clip_explicit = clip_was_explicit
        enhanced_json_schema_extra._threshold_explicit = threshold_was_explicit
        enhanced_json_schema_extra._threshold = threshold
        enhanced_json_schema_extra._weight = weight
        enhanced_json_schema_extra._required_match = required_match
        enhanced_json_schema_extra._clip_under_threshold = clip_under_threshold
        enhanced_json_schema_extra._comparison_metadata = serializable_metadata
        enhanced_json_schema_extra._set_at = set_at
        enhanced_json_schema_extra._threshold_as_written = threshold_as_written
        final_json_schema_extra = enhanced_json_schema_extra
    else:
        final_json_schema_extra = json_schema_extra_func

    # Remove json_schema_extra from field_kwargs to avoid duplication
    clean_field_kwargs = {
        k: v for k, v in field_kwargs.items() if k != "json_schema_extra"
    }

    # Pydantic rejects default and default_factory together. Forward our own
    # default only when the caller did not supply a factory; an explicitly
    # written default still goes through, so supplying both raises there
    # rather than being silently dropped here. An omitted default stays None,
    # which the schema generator reads as a construction-tolerance sentinel
    # rather than as a real default.
    #
    # Testing the VALUE, not just presence: None is pydantic's own signature
    # default for default_factory (a bare FieldInfo with no factory reports
    # default_factory=None, not absence), so a caller that forwards kwargs
    # through -- e.g. copying an existing field's default_factory -- can pass
    # it explicitly without meaning anything by it. `"default_factory" in
    # clean_field_kwargs` would read that as "a real factory was supplied"
    # and drop our default, silently turning an optional field required
    # (awslabs/stickler#360).
    if clean_field_kwargs.get("default_factory") is not None:
        default_kwarg = {} if default is _DEFAULT_UNSET else {"default": default}
    else:
        default_kwarg = {"default": None if default is _DEFAULT_UNSET else default}

    # Create the Field
    field = Field(
        **default_kwarg,
        alias=alias,
        description=description,
        examples=examples,
        json_schema_extra=final_json_schema_extra,
        **clean_field_kwargs,
    )

    return field


def _reconstruct_comparator_from_type(
    comparator_type: str, config: Optional[Dict[str, Any]] = None
) -> BaseComparator:
    """Reconstruct a comparator instance from its type name and configuration.

    Args:
        comparator_type: Name of the comparator class
        config: Configuration dictionary for the comparator

    Returns:
        Reconstructed comparator instance
    """
    config = config or {}

    # Map of comparator type names to their classes
    comparator_map: Dict[str, type] = {
        "LevenshteinComparator": LevenshteinComparator,
    }

    # Import additional comparators as needed
    try:
        from stickler.comparators.exact import ExactComparator

        comparator_map["ExactComparator"] = ExactComparator
    except ImportError:
        pass

    try:
        from stickler.comparators.normalized import NormalizedComparator

        comparator_map["NormalizedComparator"] = NormalizedComparator
    except ImportError:
        pass

    try:
        from stickler.comparators.phone import PhoneComparator

        comparator_map["PhoneComparator"] = PhoneComparator
    except ImportError:
        pass

    try:
        from stickler.comparators.numeric import NumericComparator

        comparator_map["NumericComparator"] = NumericComparator
    except ImportError:
        pass

    try:
        from stickler.comparators.structured import StructuredModelComparator

        comparator_map["StructuredModelComparator"] = StructuredModelComparator
    except ImportError:
        pass

    # Get the comparator class and instantiate it
    comparator_class = comparator_map.get(comparator_type)
    if comparator_class:
        try:
            # Try to instantiate with config if the constructor accepts it
            return comparator_class(**config)
        except TypeError:
            # Fallback to parameterless constructor
            return comparator_class()

    # Default fallback
    return LevenshteinComparator()


# Backward compatibility: Keep some legacy helper functions if needed by existing code
def add_comparison_schema(schema: Dict[str, Any], info: Dict[str, Any]) -> None:
    """Add comparison info to a schema."""
    schema["x-comparison"] = info


__all__ = ["ComparableField"]
