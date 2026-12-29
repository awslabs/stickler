"""Structured model comparison using Pydantic models.

This module provides the StructuredModel class for defining structured data models
with comparison configuration and evaluation capabilities.
"""

import collections.abc
from enum import Enum
from typing import (
    Annotated,
    Any,
    Callable,
    ClassVar,
    Dict,
    ForwardRef,
    Iterable,
    Iterator,
    List,
    Literal,
    Optional,
    Type,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

import typing_extensions
from pydantic import BaseModel, BeforeValidator, Field, ValidationInfo, field_validator
from pydantic.json_schema import GenerateJsonSchema

from stickler.algorithms.hungarian import ScoreOutOfRangeError
from stickler.comparators.anls import ANLSStarComparator
from stickler.comparators.base import BaseComparator
from stickler.comparators.exact import ExactComparator
from stickler.utils.canonical import jsonable_mapping
from stickler.utils.deprecation import warn_once

from .comparable_field import ComparableField, _named_comparator_threshold
from .comparison_helper import ComparisonHelper, _maybe_absent
from .configuration_helper import ConfigurationHelper
from .evaluator_format_helper import EvaluatorFormatHelper
from .null_helper import NullHelper
from .optional_annotation import (
    annotation_is_nullable,
    union_args,
    unwrap_aliases_and_annotated,
    unwrap_annotated,
    unwrap_optional,
)
from .rich_value_helper import RichValueHelper
from .score_change_notice import (
    enter_comparison,
    leave_comparison,
    warn_score_change,
)
from .threshold_helper import ThresholdHelper
from .threshold_helper import model_identity as _model_identity
from .threshold_helper import warn_if_threshold_is_zero as _warn_if_threshold_is_zero
from .threshold_rule import (
    PYTHON,
    SCHEMA,
    as_threshold,
    is_valid_threshold,
    list_comparator_warning,
    list_threshold_error,
    match_threshold_error,
    outside_location,
    python_comparator_source,
    stacklevel_outside,
    threshold_error,
)


def _is_decision_field_info(field_info: Any) -> bool:
    """Whether a FieldInfo is a Choice, Score or Noul decision field."""
    extra = getattr(field_info, "json_schema_extra", None)
    return getattr(extra, "_decision_spec", None) is not None


# Name of the internal field every StructuredModel carries to hold unmatched
# input keys. It is not part of a model's data contract and must not appear in
# an exported JSON Schema.
_EXTRA_FIELDS_KEY = "extra_fields"

# Core-schema wrappers that sit between a field's `default` wrapper and its
# actual type. Unwrapped when deciding whether an annotation is Optional.
_CORE_SCHEMA_WRAPPERS = frozenset(
    {"function-after", "function-before", "function-wrap", "function-plain"}
)


def _core_schema_is_nullable(schema: Dict[str, Any]) -> bool:
    """Whether a pydantic core schema describes an Optional annotation."""
    while schema.get("type") in _CORE_SCHEMA_WRAPPERS:
        schema = schema.get("schema", {})
    return schema.get("type") == "nullable"


class _AnnotationDrivenJsonSchema(GenerateJsonSchema):
    """Schema generator that derives `required` from the annotation.

    ``ComparableField`` gives every field ``default=None`` so that model
    construction tolerates partial predictions (the comparison engine builds
    instances from prediction JSON that may omit fields). Pydantic reads that
    default as "optional", so a rendered schema claims nothing is required and
    downstream consumers (e.g. Strands' ``convert_pydantic_to_tool_spec``)
    tell the LLM every field may be omitted or null.

    The annotation already says what the user meant: ``shipment_id: str`` is
    required, ``notes: Optional[str]`` is not. This generator restores that
    reading for schema purposes only -- a field is required when its
    annotation is non-Optional and it carries no real default -- without
    changing runtime construction. Running at generation time (rather than
    post-processing) means nested models rendered into ``$defs`` get the same
    treatment.
    """

    def field_is_required(self, field, total: bool) -> bool:
        if super().field_is_required(field, total):
            return True
        wrapped = field.get("schema", {})
        if wrapped.get("type") != "default":
            return False
        if "default_factory" in wrapped:
            # A real default (e.g. extra_fields' dict factory): optional.
            return False
        if wrapped.get("default") is not None:
            # An explicit, meaningful default: optional.
            return False
        # default=None on a non-Optional annotation is ComparableField's
        # construction-tolerance sentinel, not a statement that the field is
        # optional.
        return not _core_schema_is_nullable(wrapped.get("schema", {}))


def _compose_schema_generator(
    supplied: Optional[Type[GenerateJsonSchema]],
) -> Type[GenerateJsonSchema]:
    """Mix the annotation-driven requiredness rule into a caller's generator.

    Returns the mixin alone when nothing was supplied, the caller's class
    unchanged when it already carries the rule, and otherwise a synthesised
    subclass putting the mixin first so its ``field_is_required`` wins while
    every other customisation (``$ref`` templates, naming conventions) is
    preserved.
    """
    if supplied is None:
        return _AnnotationDrivenJsonSchema
    if issubclass(supplied, _AnnotationDrivenJsonSchema):
        return supplied
    return type(
        f"AnnotationDriven{supplied.__name__}",
        (_AnnotationDrivenJsonSchema, supplied),
        {},
    )


def _strip_x_comparison(node: Any) -> None:
    """Recursively remove ``x-comparison`` keys from a rendered schema.

    Comparison configuration (comparator, threshold, weight) is evaluation
    metadata, not part of the shape ``model_json_schema()`` describes. Leaving
    it in bloats tool specs sent to LLMs and shows the model the rubric it is
    about to be graded against. The deliberate export path,
    ``to_json_schema()``, still carries the configuration as
    ``x-aws-stickler-*`` extensions.
    """
    if isinstance(node, dict):
        node.pop("x-comparison", None)
        for value in node.values():
            _strip_x_comparison(value)
    elif isinstance(node, list):
        for item in node:
            _strip_x_comparison(item)


def _drop_null_defaults_for_required(schema_obj: Dict[str, Any]) -> None:
    """Remove ``default: null`` from properties listed in ``required``.

    Once a field is marked required, a leftover ``default: null`` is
    contradictory, and schema flatteners (Strands' among them) read it as
    permission to widen the type to nullable.
    """
    required = schema_obj.get("required")
    properties = schema_obj.get("properties")
    if not (isinstance(required, list) and isinstance(properties, dict)):
        return
    for name in required:
        prop = properties.get(name)
        if isinstance(prop, dict) and prop.get("default", ...) is None:
            del prop["default"]


def _strip_extra_fields_property(schema_obj: Dict[str, Any]) -> None:
    """Remove the internal ``extra_fields`` property from a schema object.

    Operates in place on a single JSON Schema object (a top-level schema or a
    ``$defs`` entry): drops it from ``properties`` and from ``required``. A
    no-op when ``extra_fields`` is absent.
    """
    properties = schema_obj.get("properties")
    if isinstance(properties, dict):
        properties.pop(_EXTRA_FIELDS_KEY, None)
    required = schema_obj.get("required")
    if isinstance(required, list) and _EXTRA_FIELDS_KEY in required:
        schema_obj["required"] = [r for r in required if r != _EXTRA_FIELDS_KEY]


def _annotation_is_list(annotation: Any) -> bool:
    """Check whether a type annotation denotes a list, parameterized or not.

    Every spelling of a list annotation has to answer the same way, because the
    answer decides whether a field gets list null semantics (``None`` and ``[]``
    both meaning "no items") or primitive ones. A spelling that reads as
    non-list records no TN when both sides are empty, so it silently drops
    classification evidence rather than failing loudly.

    Four traps make that easy to get wrong, and all four are handled here:

    - ``get_origin`` returns ``list`` only for a *parameterized* spelling, so
      bare ``list`` needs an identity test alongside it. Without one, ``list``
      and ``list | None`` read as non-list while ``list[str]`` and
      ``list[str] | None`` read as lists. ``typing.List`` needs no special case
      -- ``get_origin`` already normalizes it to ``list``.
    - A PEP 604 union (``list | None``) reports ``types.UnionType`` as its
      origin, not ``typing.Union``, so its arms are reached through
      :func:`optional_annotation.union_args` -- the package's single source for
      destructuring a union in every spelling -- rather than a hand-rolled
      origin check.
    - ``Annotated`` survives inside a union, where pydantic does not strip it,
      and ``get_origin`` reports ``Annotated`` rather than the type inside. So
      ``Optional[Annotated[List[str], ...]]`` -- the spelling a
      ``Field(description=...)`` produces, and what ``Annotated[List[str], ...]
      | None`` normalises to -- read as non-list. Arms are unwrapped through
      :func:`optional_annotation.unwrap_annotated` before being tested.
    - ``Sequence[float]`` reports ``collections.abc.Sequence`` as its origin,
      so it read as non-list and ``None`` against ``[]`` was an FA, while the
      same box under ``List[float]`` was a TN.

    Union members are recursed with the same rules rather than a bare ``is
    list``, so a bare and a parameterized member inside one union answer alike.
    Depth needs no special handling: ``typing`` flattens nested unions, so
    ``Optional[list[str] | None]`` is stored as ``Optional[list[str]]``.

    One spelling is still deliberately *not* covered: ``Any`` holding a list at
    runtime. Inferring list-ness from a value rather than an annotation is a
    different question from reading a spelling correctly, and every caller here
    has only the annotation.
    """
    # `Annotated` first: everything below asks about the type inside it, and a
    # wrapper reaching the `get_origin` test would answer for the wrapper.
    annotation = unwrap_annotated(annotation)

    if annotation is list:
        return True

    if get_origin(annotation) is list:
        return True

    # `Sequence[float]` holds the lists `List[float]` holds, so it takes the
    # same list null rule. Bare `Sequence` and `Sequence[Any]` also admit a
    # string, so they are left out, as `Any` is. On Python 3.10
    # `typing_extensions.Any` is a distinct object, so both spellings are tested.
    sequence_args = get_args(annotation)
    if (
        get_origin(annotation) is collections.abc.Sequence
        and sequence_args
        and sequence_args[0] not in (Any, typing_extensions.Any)
    ):
        return True

    # Any union arm being a list is enough, in every spelling. `union_args`
    # is the package's single source for a union's non-None arms and returns
    # `()` for a non-union, so this also bottoms out the recursion.
    return any(_annotation_is_list(arg) for arg in union_args(annotation))


def _annotation_is_parameterized_sequence(annotation: Any) -> bool:
    """Whether ``annotation`` names ``Sequence[...]`` with a type parameter.

    Includes ``Sequence[Any]``: a tuple there is still a finite sequence of
    elements, not one opaque value (#664). Bare ``Sequence`` without ``[...]``
    does not qualify. ``str`` and ``bytes`` are not coerced at the value layer.
    """
    annotation = unwrap_annotated(_unalias(annotation))
    args = get_args(annotation)
    if get_origin(annotation) is collections.abc.Sequence and args:
        return True
    return any(
        _annotation_is_parameterized_sequence(arg) for arg in union_args(annotation)
    )


def _annotation_allows_a_tuple_type(annotation: Any) -> bool:
    """Whether ``annotation`` is a tuple type, or a union with one in it."""
    annotation = unwrap_annotated(_unalias(annotation))
    kind = get_origin(annotation) or annotation
    if isinstance(kind, type) and issubclass(kind, tuple):
        return True
    return any(_annotation_allows_a_tuple_type(arg) for arg in union_args(annotation))


def _coerce_sequence_field_value(annotation: Any, value: Any) -> Any:
    """``value`` as a list, if it is a tuple in a ``Sequence[...]`` field.

    Pydantic turns a tuple into a list for ``List[...]`` but keeps it for
    ``Sequence[...]``, so the same data scored differently (#664). Only a tuple
    is rewritten: ``str`` and ``bytes`` are sequences too, and stay as they are.
    So does a tuple in a union that names a tuple type, which asked for one.
    """
    if (
        isinstance(value, tuple)
        and _annotation_is_parameterized_sequence(annotation)
        and not _annotation_allows_a_tuple_type(annotation)
    ):
        return list(value)
    return value


def _arms(annotation: Any) -> tuple:
    """The types ``annotation`` allows apart from ``None``, unwrapped."""
    annotation = unwrap_annotated(_unalias(annotation))
    return tuple(
        unwrap_annotated(_unalias(arm))
        for arm in union_args(annotation) or (annotation,)
    )


def _held_by(annotation: Any, *origins: type) -> Any:
    """The type a list holds, or a mapping's value type; ``None`` for anything else."""
    args = get_args(annotation)
    return args[-1] if args and get_origin(annotation) in origins else None


def _is_model(annotation: Any) -> bool:
    return isinstance(annotation, type) and issubclass(annotation, StructuredModel)


def _unreached_models(annotation: Any) -> Iterator[tuple]:
    """The models ``annotation`` holds where objects are not paired one to one.

    Yields ``(model, where it sits, what happens to its required_match)``.
    Objects are paired only as the elements of the field's own list. A direct
    nested model is left out, as ``_collect_required_match_fields`` refuses it,
    and so are a tuple and a set, whose values match only when they are equal.
    """
    arms = _arms(annotation)
    for arm in arms:
        if _is_model(arm):
            if len(arms) > 1:
                yield arm, "as one arm of a Union", "is ignored there"
        elif (held := _held_by(arm, list, collections.abc.Sequence)) is not None:
            elements = _arms(held)
            for element in elements:
                if not _is_model(element):
                    yield from _models_compared_whole(element, "in a nested list")
                elif not all(map(_is_model, elements)):
                    yield (
                        element,
                        "in a list that can also hold values that are not objects",
                        "applies only when the first ground truth element that is "
                        "not None is an object",
                    )
        else:
            yield from _models_compared_whole(arm, "")


def _models_compared_whole(
    annotation: Any, where: str, seen: Optional[set] = None
) -> Iterator[tuple]:
    """The models inside a mapping or an inner list, which is compared as one value."""
    if seen is None:
        seen = set()
    for arm in _arms(annotation):
        if _is_model(arm):
            yield arm, where, "is ignored there"
            if arm in seen:
                continue
            seen.add(arm)
            for field_info in arm.model_fields.values():
                yield from _models_compared_whole(field_info.annotation, where, seen)
        elif (held := _held_by(arm, list, collections.abc.Sequence)) is not None:
            yield from _models_compared_whole(held, where, seen)
        elif (held := _held_by(arm, dict, collections.abc.Mapping)) is not None:
            yield from _models_compared_whole(held, "as a Dict value", seen)


def _is_unresolved(annotation: Any) -> bool:
    """Whether ``annotation`` still holds a forward reference pydantic could not resolve.

    ``Annotated`` metadata and ``Literal`` values may be strings, so only the
    type positions are searched.
    """
    if isinstance(annotation, (str, ForwardRef)):
        return True
    origin = get_origin(annotation)
    if origin is Literal:
        return False
    args = get_args(annotation)
    if origin is Annotated:
        args = args[:1]
    return any(_is_unresolved(arg) for arg in args)


def _unalias(annotation: Any) -> Any:
    """``list[Item]`` for a PEP 695 alias ``type Items = list[Item]``, also in a union.

    pydantic keeps the alias as the field's annotation, so a list test on it
    answers False although the field is scored as the list it names. An alias
    whose value names a class not defined yet is left as it is.
    """
    annotation = unwrap_aliases_and_annotated(annotation)
    arms = get_args(annotation) if union_args(annotation) else ()
    if arms and any(type(arm).__name__ == "TypeAliasType" for arm in arms):
        return Union[tuple(_unalias(arm) for arm in arms)]
    return annotation


def _list_element_name(annotation: Any) -> str:
    """``Item`` for ``List[Item]``, ``Optional[List[Item]]`` or ``list[Item] | None``.

    Also for one still unresolved: ``List["Item"]``, or the string
    ``"Optional[List[Item]]"`` that ``from __future__ import annotations`` leaves.
    """
    if isinstance(annotation, ForwardRef):
        annotation = annotation.__forward_arg__
    if isinstance(annotation, str):
        return _string_list_element(annotation) or "the element class"
    annotation = unwrap_annotated(annotation)
    for arm in (annotation, *union_args(annotation)):
        arm = unwrap_annotated(arm)
        if isinstance(arm, (str, ForwardRef)):
            name = _list_element_name(arm)
            if name != "the element class":
                return name
        if get_origin(arm) in (list, List) and get_args(arm):
            element, _ = unwrap_optional(unwrap_annotated(get_args(arm)[0]))
            if isinstance(element, ForwardRef):
                element = element.__forward_arg__
            if isinstance(element, str):
                return _bare_name(element) or "the element class"
            if not isinstance(element, type):
                return "the element class"  # a union of classes, say
            return element.__name__
    return "the element class"


def _is_visibly_list(annotation: Any) -> bool:
    """Whether ``annotation`` is a list, judged before its forward references resolve.

    ``List[...]`` or ``list[...]``, also inside ``Optional``, a union or
    ``Annotated``, whether as objects (``List["Item"]``) or as the string
    ``from __future__ import annotations`` leaves (``"Optional[List[Item]]"``).
    A bare name such as ``"Items"`` is not visibly a list, even if it later
    resolves to one.
    """
    if isinstance(annotation, ForwardRef):
        annotation = annotation.__forward_arg__
    if isinstance(annotation, str):
        return _string_is_list(annotation)
    annotation = unwrap_annotated(annotation)
    if get_origin(annotation) in (list, List) or annotation in (list, List):
        return True
    return any(_is_visibly_list(arm) for arm in union_args(annotation))


def _unquote(text: str) -> str:
    text = text.strip()
    while len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1].strip()
    return text


def _split_top_level(text: str, separator: str) -> List[str]:
    """``text`` split on ``separator`` outside brackets: ``"A[B, C], D"`` on ``,``."""
    parts, depth, start = [], 0, 0
    for i, char in enumerate(text):
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
        elif char == separator and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [part.strip() for part in parts]


def _subscript(text: str) -> tuple:
    """``("List", "Item")`` for ``"typing.List[Item]"``; ``(text, None)`` if bare."""
    text = _unquote(text)
    if not text.endswith("]") or "[" not in text:
        return text.rsplit(".", 1)[-1], None
    head, _, inner = text[:-1].partition("[")
    return head.strip().rsplit(".", 1)[-1], inner


def _string_list_arm(text: str) -> Optional[str]:
    """The ``[...]`` of the list arm of a string annotation, or ``None`` if none."""
    text = _unquote(text)
    arms = _split_top_level(text, "|")
    if len(arms) > 1:
        return next(
            (inner for inner in map(_string_list_arm, arms) if inner is not None),
            None,
        )
    head, inner = _subscript(text)
    if inner is None:
        return None
    if head in ("List", "list"):
        return inner
    if head in ("Optional", "Union"):
        return _string_list_arm("|".join(_split_top_level(inner, ",")))
    if head == "Annotated":
        return _string_list_arm(_split_top_level(inner, ",")[0])
    return None


def _string_is_list(text: str) -> bool:
    return _string_list_arm(text) is not None


def _bare_name(text: str) -> Optional[str]:
    """``Item`` for ``"Item"``, ``"'Item'"``, ``"models.Item"``, ``"Optional[Item]"``
    or ``"Item | None"``."""
    arms = [
        arm for arm in _split_top_level(_unquote(text), "|") if _unquote(arm) != "None"
    ]
    if len(arms) != 1:
        return None
    head, inner = _subscript(arms[0])
    if inner is not None:
        if head == "Union":
            return _bare_name("|".join(_split_top_level(inner, ",")))
        if head not in ("Optional", "Annotated"):
            return None
        return _bare_name(_split_top_level(inner, ",")[0])
    name = _unquote(arms[0])
    return name if name.replace(".", "").replace("_", "a").isalnum() else None


def _string_list_element(text: str) -> Optional[str]:
    inner = _string_list_arm(text)
    return None if inner is None else _bare_name(inner)


def _unresolved_type_name(annotation: Any) -> str:
    """``Vendor`` for ``"Vendor"`` or ``Optional["Vendor"]``; ``""`` if not one name."""
    if isinstance(annotation, ForwardRef):
        annotation = annotation.__forward_arg__
    if isinstance(annotation, str):
        return _bare_name(annotation) or ""
    inner = unwrap_optional(unwrap_annotated(annotation))[0]
    if isinstance(inner, (str, ForwardRef)):
        return _unresolved_type_name(inner)
    return ""


def _element_match_threshold(annotation: Any) -> Optional[float]:
    """The ``match_threshold`` the element class of a resolved list of models sets.

    ``None`` when it keeps ``StructuredModel``'s default, or is not a number.
    """
    annotation = unwrap_annotated(_unalias(annotation))
    for arm in (annotation, *union_args(annotation)):
        arm = unwrap_annotated(arm)
        if get_origin(arm) in (list, List) and get_args(arm):
            element = unwrap_optional(unwrap_annotated(get_args(arm)[0]))[0]
            if not isinstance(element, type):
                return None
            for klass in element.__mro__:
                if klass is StructuredModel:
                    return None
                if "match_threshold" in klass.__dict__:
                    value = klass.__dict__["match_threshold"]
                    return value if type(value) in (int, float) else None
    return None


def _required_annotation(annotation: Any) -> Any:
    """Peel Optional and Annotated in either order for required fields."""
    while True:
        inner = unwrap_optional(unwrap_annotated(annotation))[0]
        if inner is annotation:
            return annotation
        annotation = inner


def _is_label(annotation: Any) -> bool:
    return get_origin(annotation) is Literal or (
        isinstance(annotation, type) and issubclass(annotation, Enum)
    )


def _amend_clip_default(field_info: Any, extra: Any, clip: bool) -> None:
    """Write ``clip`` onto an object-grade field, on a COPY of the metadata.

    For the case where the caller NAMED the comparator, so the substitution below
    does not run and this is the only amendment the field gets. The clip default
    follows the annotation, not the comparator: tying it to the substitution meant
    ``ComparableField(comparator=ANLSStarComparator(leaf_threshold=...))`` -- the
    form the docs recommend for setting the leaf cutoff -- kept clipping on and
    zeroed exactly the partial credit ANLS* produces.

    Copies rather than mutating: one ``ComparableField(...)`` can be bound to
    several fields and pydantic does not clone the closure, so writing in place
    retroactively rewrote the sibling.

    The value comes from ``ConfigurationHelper.object_grade_clip``; this function
    only writes it, so it cannot disagree with the read-time path about what an
    object-grade field's clip setting should be.
    """
    metadata = getattr(extra, "_comparison_metadata", None)
    new_metadata = dict(metadata) if isinstance(metadata, dict) else None

    def amended(
        schema: Dict[str, Any], _metadata=new_metadata, _original=extra
    ) -> None:
        _original(schema)
        if _metadata is not None:
            schema["x-comparison"] = _metadata

    for attribute in dir(extra):
        if attribute.startswith("_") and not attribute.startswith("__"):
            setattr(amended, attribute, getattr(extra, attribute))
    amended._clip_under_threshold = clip
    if new_metadata is not None:
        new_metadata["clip_under_threshold"] = clip
        amended._comparison_metadata = new_metadata
    field_info.json_schema_extra = amended


class StructuredModel(BaseModel):
    """Base class for models with structured comparison capabilities.

    This class extends Pydantic's BaseModel with the ability to compare
    instances using configurable comparison metrics for each field.

    Architecture - Delegation Pattern:
    ----------------------------------
    StructuredModel uses a delegation pattern where comparison logic is
    distributed across specialized helper classes. This refactoring reduced
    the class from 2584 lines to ~1486 lines while maintaining all
    functionality. Several previously-monolithic concerns (recursive
    comparison, dispatch, list comparison, confusion-matrix metrics,
    non-match collection, evaluator formatting) now live in dedicated
    components, with thin delegating shims kept on the model for backward
    compatibility. See the Comparison Engine Architecture page of the docs
    for the full component map.

    The delegation pattern works as follows:
    1. StructuredModel maintains the public API (compare, compare_with, compare_field_raw)
    2. All implementation details are delegated to specialized helper classes
    3. Each helper class has a single, well-defined responsibility
    4. Helpers receive the StructuredModel instance as a parameter (composition)
    5. This avoids circular dependencies and keeps the architecture clean

    Helper Classes and Their Responsibilities:
    ------------------------------------------

    **Model Creation:**
    - ModelFactory: Creates dynamic StructuredModel subclasses from JSON configuration
      - Validates configuration structure
      - Converts field definitions to Pydantic fields
      - Creates model classes using Pydantic's create_model()

    **Comparison Orchestration:**
    - ComparisonEngine: Main orchestrator for the comparison process
      - Coordinates between dispatcher, collectors, and calculators
      - Implements single-traversal optimization
      - Manages compare_recursive and compare_with methods

    **Field Comparison Routing:**
    - ComparisonDispatcher: Routes field comparisons to appropriate handlers
      - Uses match-statement based dispatch for clarity
      - Handles null cases and type mismatches
      - Delegates to specialized comparators based on field type

    **Field-Level Comparison:**
    - FieldComparator: Compares primitive and structured fields
      - Handles string, int, float comparisons
      - Handles nested StructuredModel comparisons
      - Applies threshold-based binary classification

    - PrimitiveListComparator: Compares lists of primitive values
      - Uses Hungarian matching for optimal pairing
      - Returns hierarchical structure for API consistency
      - Handles empty list cases

    - StructuredListComparator: Compares lists of StructuredModels
      - Uses Hungarian matching with object-level similarity
      - Performs threshold-gated recursive analysis
      - Calculates nested field metrics

    **Metrics Calculation:**
    - AggregateMetricsCalculator: Rolls up child metrics to parent nodes
      - Performs recursive traversal of result tree
      - Sums child aggregate metrics to parent
      - Provides universal field-level granularity

    - DerivedMetricsCalculator: Calculates derived metrics
      - Computes precision, recall, F1, accuracy
      - Supports both traditional and FD-inclusive recall
      - Delegates to MetricsHelper for calculations

    **Non-Match Documentation:**
    - NonMatchCollector: Documents non-matching fields
      - Collects object-level non-matches for lists
      - Collects field-level non-matches (legacy format)
      - Handles nested StructuredModel recursion

    **Existing Helpers (Pre-Refactoring):**
    - HungarianHelper: Hungarian algorithm for list matching
    - MetricsHelper: Derived metrics calculation formulas
    - ConfigurationHelper: Field configuration management
    - ComparisonHelper: Comparison utility methods
    - EvaluatorFormatHelper: Output formatting for evaluators
    - NonMatchesHelper: Non-match collection utilities

    Benefits of Delegation Pattern:
    --------------------------------
    1. **Maintainability**: Each class has a single responsibility
    2. **Testability**: Components can be tested in isolation
    3. **Extensibility**: Easy to add new field types or metrics
    4. **Readability**: Clear separation of concerns
    5. **Performance**: No overhead - delegation is just function calls

    Migration Notes:
    ----------------
    - All public APIs remain unchanged (complete backward compatibility)
    - All tests pass without modification (80+ test files)
    - Performance characteristics maintained (single-traversal optimization)
    - No breaking changes for existing users

    Features:
    ---------
    - Field-level comparison configuration via ComparableField
    - Nested model comparison with recursive evaluation
    - Integration with ANLS* comparators
    - JSON schema generation with comparison metadata
    - Unordered list comparison using Hungarian matching
    - Confusion matrix metrics (TP, FP, FN, TN, FA, FD)
    - Aggregate metrics rollup from nested fields
    - Retention of extra fields not defined in the model
    - Dynamic model creation from JSON configuration
    - Threshold-gated recursive analysis for performance

    Example Usage:
    --------------
    ```python
    >>> from stickler import StructuredModel
    >>> from stickler import ComparableField
    >>> from stickler import LevenshteinComparator
    >>>
    >>> class Product(StructuredModel):
    ...     name: str = ComparableField(
    ...         comparator=LevenshteinComparator(),
    ...         threshold=0.8,
    ...         weight=2.0
    ...     )
    ...     price: float = ComparableField(
    ...         comparator=NumericComparator(),
    ...         threshold=0.9
    ...     )
    >>>
    >>> gt = Product(name="Widget", price=29.99)
    >>> pred = Product(name="Widgit", price=29.99)  # Typo in name
    >>>
    >>> # Simple comparison (returns overall similarity score)
    >>> score = gt.compare(pred)
    >>> print(f"Similarity: {score:.2f}")
    >>>
    >>> # Detailed comparison with confusion matrix
    >>> result = gt.compare_with(pred, include_confusion_matrix=True)
    >>> print(f"TP: {result['overall']['tp']}, FD: {result['overall']['fd']}")
    >>> print(f"F1: {result['aggregate']['derived']['cm_f1']:.2f}")
    ```
    """

    # Default match threshold - can be overridden in subclasses
    match_threshold: ClassVar[float] = 0.7

    # read per cell of a Hungarian cost matrix, so both are resolved once per class
    _required_match_fields: ClassVar[tuple] = ()
    # (field name, comparator, threshold) for each of `_required_match_fields`
    _required_match_checks: ClassVar[tuple] = ()

    @classmethod
    def _collect_required_match_fields(cls) -> None:
        """Record the fields that can veto a pair during list matching.

        Refused here, when the class is defined, because a required field is
        scored by its comparator against a threshold, which has no meaning for
        a list or an object whose score is an aggregate.
        """
        required = []
        for field_name, field_info in cls.model_fields.items():
            extra = getattr(field_info, "json_schema_extra", None)
            if not getattr(extra, "_required_match", False):
                continue
            annotation = _required_annotation(field_info.annotation)
            if annotation not in (str, int, float, bool) and not _is_label(annotation):
                raise ValueError(
                    f"Field '{field_name}' sets required_match=True but is "
                    f"annotated {field_info.annotation}. Only str, int, float, bool, "
                    "Enum and Literal fields (including Optional forms) may be required."
                )
            required.append(field_name)
        cls._required_match_fields = tuple(required)
        infos = [(name, cls._get_comparison_info(name)) for name in required]
        cls._required_match_checks = tuple(
            (name, info.comparator, info.threshold) for name, info in infos
        )

        # a nested object is not paired, so its required fields would never
        # veto anything; refuse it instead of ignoring it silently
        for field_name, field_info in cls.model_fields.items():
            annotation = field_info.annotation
            while True:
                inner = unwrap_optional(unwrap_annotated(annotation))[0]
                if inner is annotation:
                    break
                annotation = inner
            if (
                isinstance(annotation, type)
                and issubclass(annotation, StructuredModel)
                and annotation._required_match_fields
            ):
                raise ValueError(
                    f"Field '{field_name}' is a nested {annotation.__name__}, "
                    f"which sets required_match on "
                    f"{list(annotation._required_match_fields)}. A nested object "
                    f"is not paired, so the veto would never apply. Move the "
                    f"required field up to this class, or make the field a "
                    f"List[{annotation.__name__}]."
                )

        cls._warn_unreached_required_match()

    @classmethod
    def _warn_unreached_required_match(cls) -> None:
        """Warn for a field holding objects whose ``required_match`` is ignored.

        A warning, where a direct nested model raises, because these shapes are
        accepted and a class that uses one has to keep loading.
        """
        for field_name, field_info in cls.model_fields.items():
            for model, where, effect in _unreached_models(field_info.annotation):
                if not model._required_match_fields:
                    continue
                identity = _model_identity(cls.__name__, cls.model_fields)
                warn_once(
                    "required-match-unreached",
                    f"{cls.__module__}.{identity}.{field_name}.{model.__name__}.{where}",
                    f"Field '{field_name}' of {identity} holds {model.__name__} "
                    f"{where}. {model.__name__} sets required_match on "
                    f"{list(model._required_match_fields)}, which {effect}. Use "
                    f"a List[{model.__name__}] field to apply it.",
                    category=UserWarning,
                    # As in `warn_if_threshold_is_zero`: the class machinery
                    # sits at varying depths, so no level reaches the user's
                    # `class` line. The message names the field instead.
                    stacklevel=1,
                )

    @classmethod
    def model_rebuild(
        cls,
        *,
        force: bool = False,
        raise_errors: bool = True,
        _parent_namespace_depth: int = 2,
        _types_namespace: Any = None,
    ) -> Optional[bool]:
        """Rebuild the model, then check its required fields again.

        A nested class defined further down (``pos: "Pos"``, or any annotation
        under ``from __future__ import annotations``) is still a string when the
        class is defined, so the nested refusal can only see it here. pydantic
        also calls this on first instantiation. The depth gains one frame so
        pydantic still reads names from the caller, not from this override.
        """
        rebuilt = super().model_rebuild(
            force=force,
            raise_errors=raise_errors,
            _parent_namespace_depth=(
                _parent_namespace_depth + 1 if _parent_namespace_depth > 0 else 0
            ),
            _types_namespace=_types_namespace,
        )
        if rebuilt:
            cls._collect_required_match_fields()
        return rebuilt

    def _first_failed_required_match(self, other: Any) -> Optional[str]:
        """Return the first required field of either object that fails, or ``None``.

        ``self`` is the ground truth. Stops at the first failure so later
        comparators are never invoked for an already-vetoed pair.
        """
        owners = (
            (self.__class__, other.__class__)
            if isinstance(other, StructuredModel) and other.__class__ is not self.__class__
            else (self.__class__,)
        )
        for owner_class in owners:
            for field_name, comparator, threshold in owner_class._required_match_checks:
                if self._required_match_field_fails(
                    owner_class, field_name, comparator, threshold, other
                ):
                    return field_name
        return None

    def _fails_required_match(self, other: Any) -> bool:
        """Whether a required field of either object is not matched by the other.

        ``self`` is the ground truth. Both classes' required fields are read, so
        the same fields are checked whichever class is ground truth. Every field is scored ground truth first, as the field
        itself is scored, because a comparator such as
        ``NumericComparator(relative_tolerance=...)`` is not symmetric.
        """
        return self._first_failed_required_match(other) is not None

    def _required_match_field_fails(
        self,
        owner_class: type,
        field_name: str,
        comparator: Any,
        threshold: float,
        other: Any,
    ) -> bool:
        """Whether one required field fails between ``self`` (ground truth) and ``other``."""
        mine = getattr(self, field_name, None)
        theirs = getattr(other, field_name, None)
        mine_is_null = NullHelper.is_effectively_null_for_primitives(mine)
        theirs_is_null = NullHelper.is_effectively_null_for_primitives(theirs)
        if mine_is_null or theirs_is_null:
            return mine_is_null != theirs_is_null
        score = comparator.compare(mine, theirs)
        if not ThresholdHelper.is_above_threshold(score, threshold):
            if not score >= -1e-6:
                raise ScoreOutOfRangeError(
                    f"{type(comparator).__name__} on {owner_class.__name__}."
                    f"{field_name} returned {score}. A comparator's score must "
                    f"be a finite number between 0.0 and 1.0."
                )
            return True
        return False

    @classmethod
    def _install_object_grade_comparators(cls) -> None:
        """Give object-grade fields a comparator that can score a whole object.

        Four annotations are scored as one object rather than as a scalar: a
        mapping, a plain pydantic ``BaseModel``, and a list of either. See
        ``ConfigurationHelper.is_object_grade_annotation``.

        A fifth annotation is substituted here with a different comparator: a
        tuple, set or frozenset, or a list of one, which gets
        ``ExactComparator`` (#659, #391). See the comment at the branch below
        for why it is not object-grade.

        ``ComparableField`` resolves its comparator default before the field's
        annotation exists, so it cannot know a field is one of those and installs
        the type-blind ``LevenshteinComparator``, which REJECTS mappings and,
        on a model, does something worse than raising: edit distance over
        ``str(model)`` compares the field-name boilerplate that is identical on
        both sides, so ``LineItem(2, 10.5, 'USD')`` against
        ``LineItem(9, 99.9, 'EUR')`` scored 0.8293 and classified as a true
        positive with every value wrong. Deciding here instead is the earliest
        point where the annotation and the field metadata are both available.

        Substituting here rather than at read time (in
        ``ConfigurationHelper.get_comparison_info``) is what keeps the EXPORTED
        configuration honest. The metadata dict mutated below is the same object
        ``json_schema_extra`` writes as ``x-comparison``, so ``to_json_schema()``,
        ``explain()``, the HTML reports and the comparison engine all read one
        consistent answer. Substituting at read time made ``to_json_schema()``
        report ``LevenshteinComparator`` for a field the engine scored with
        ANLS*, and re-importing that schema installed Levenshtein *explicitly*,
        which suppressed the substitution and made the round-tripped model raise
        on a field the original scored fine.

        All four object-grade shapes (a mapping, a plain ``BaseModel``, and a
        list of either) take this one path (#319) when the annotation has
        resolved by class definition. A field whose annotation resolves only
        later, such as a forward reference completed by ``model_rebuild()``,
        misses it and is substituted at read time by
        ``ConfigurationHelper.get_comparison_info`` instead.

        Nothing the caller stated is overridden: an explicit ``comparator`` or an
        explicit ``clip_under_threshold`` is left exactly as written.
        """
        # `model_fields`, not `__annotations__`: under `from __future__ import
        # annotations` (PEP 563) or a quoted annotation, `__annotations__` holds
        # the unresolved string "Dict[str, Any]", which the mapping check below
        # would silently skip, reintroducing the schema/engine divergence this
        # method exists to prevent. `model_fields`'s annotations are already
        # resolved, and its `FieldInfo` is the object every reader consults.
        #
        # A forward reference (`List["Item"]`) is not visible here. Its clip
        # default is resolved when the field is read
        # (`ConfigurationHelper.model_list_clip`), once pydantic has completed
        # the annotation (#691).
        for field_name, field_info in cls.model_fields.items():
            if field_name == _EXTRA_FIELDS_KEY:
                continue
            # `is_object_grade_annotation`, not the memoised
            # `_wants_object_grade_comparison`: this runs while the class is being
            # built, and caching a False computed from an annotation that has not
            # resolved yet would outlive the annotation becoming readable.
            #
            # Substituting at definition time, not read time, keeps
            # `to_json_schema()` in agreement with the engine (#319). The four
            # object-grade shapes get ANLS* below; `List[StructuredModel]`
            # takes only the clip default, and a tuple, set or frozenset, or a
            # list of one, gets ExactComparator.
            if ConfigurationHelper.is_list_of_structured_models(field_info):
                # `List[StructuredModel]` takes the object-grade clip default
                # but keeps its own matcher, so only the clip is amended. Written
                # here so `to_json_schema()` exports the clip the engine uses and
                # a round trip does not turn clipping on (#415).
                extra = getattr(field_info, "json_schema_extra", None)
                if callable(extra):
                    clip = ConfigurationHelper.object_grade_clip(extra)
                    if clip != getattr(extra, "_clip_under_threshold", True):
                        _amend_clip_default(field_info, extra, clip)
                continue

            # A tuple, set or frozenset, or a list of one, gets ExactComparator
            # (#659, #391). It is deliberately NOT object-grade: ANLS* reads a tuple as
            # one of several allowed answers, so `(1, 2)` against `(2, 1)` scored
            # 1.0. It fell to the type-blind LevenshteinComparator, which scores
            # each element by the edit distance between two reprs and gave the
            # swapped pair 0.67. A tuple is one positional value, so it is scored
            # whole. Substituting HERE, not at read time, is what makes the export
            # name it and the round trip keep it: the first version of this fix
            # swapped in `get_comparison_info` alone, and a re-imported model
            # installed Levenshtein explicitly and scored 0.8333 as before.
            object_grade = ConfigurationHelper.is_object_grade_annotation(field_info)
            # A shared Enum class name can make different labels pass the
            # default edit-distance threshold. Use the same exact default
            # as auto inference, including in the exported schema.
            required_label = getattr(
                field_info.json_schema_extra, "_required_match", False
            ) and _is_label(_required_annotation(field_info.annotation))
            if required_label:
                comparator = ExactComparator()
            elif object_grade:
                comparator = ANLSStarComparator()
            elif ConfigurationHelper._is_exact_collection_field(field_info):
                comparator = ExactComparator()
            else:
                continue

            field_default = field_info
            extra = getattr(field_default, "json_schema_extra", None)
            if not callable(extra):
                # A bare annotation with no ComparableField metadata to amend.
                # ConfigurationHelper supplies the default for those instead.
                continue

            # The clip default follows the ANNOTATION, so it applies even when the
            # caller named the comparator. Tying it to the substitution meant
            # `ComparableField(comparator=ANLSStarComparator(leaf_threshold=...))`
            # -- the form the docs recommend for setting the leaf cutoff -- kept
            # clipping on and zeroed exactly the partial credit ANLS* produces.
            # An object is a container: a partly-correct one keeps its score,
            # the same policy nested objects and lists use.
            #
            # Only for the object-grade shapes. A list of tuples is not one of
            # them, and its clip default stays what every other list has: on
            # `dev`, `List[int]`, `List[str]` and `List[List[int]]` all clip, and
            # only the four object-grade shapes do not. This change swaps the
            # comparator of `List[Tuple[...]]` and nothing else about the field.
            clip = (
                ConfigurationHelper.object_grade_clip(extra)
                if object_grade
                else getattr(extra, "_clip_under_threshold", True)
            )

            if getattr(extra, "_comparator_explicit", True):
                # Only the clip default is ours to set, and only on an
                # object-grade field. Written here rather than below because the
                # substitution sets it too, and doing both replaced
                # `json_schema_extra` twice with the same answer.
                #
                # For a list of tuples the comparator is the caller's alone: that
                # annotation is not object-grade, so the clip default that goes
                # with object-grade is not applied to it, and an explicit
                # `LevenshteinComparator()` on it is left exactly as written.
                if object_grade and clip != getattr(
                    extra, "_clip_under_threshold", True
                ):
                    _amend_clip_default(field_default, extra, clip)
                continue

            # Substitute onto a COPY, never onto the shared object. A single
            # `ComparableField(...)` result can be bound to more than one field,
            # and pydantic does not clone the `json_schema_extra` closure, so
            # mutating it in place retroactively rewrote the other field:
            #
            #     SHARED = ComparableField(threshold=0.8)
            #     class M1(StructuredModel): v: str = SHARED
            #     class M2(StructuredModel): v: Dict[str, Any] = SHARED
            #
            # left M1.v -- a plain string field -- scored by ANLS* with clipping
            # off, order-dependently on which class was defined first.
            metadata = getattr(extra, "_comparison_metadata", None)
            new_metadata = dict(metadata) if isinstance(metadata, dict) else None

            def substituted(
                schema: Dict[str, Any], _metadata=new_metadata, _original=extra
            ) -> None:
                _original(schema)
                if _metadata is not None:
                    schema["x-comparison"] = _metadata

            for attribute in dir(extra):
                if attribute.startswith("_") and not attribute.startswith("__"):
                    setattr(substituted, attribute, getattr(extra, attribute))
            substituted._comparator_instance = comparator
            # Now effectively explicit: the decision has been made, and a
            # subclass re-running this must not treat it as unset.
            substituted._comparator_explicit = True
            substituted._clip_under_threshold = clip

            if required_label and not getattr(extra, "_threshold_explicit", False):
                substituted._threshold = 1.0
                if new_metadata is not None:
                    new_metadata["threshold"] = 1.0

            if new_metadata is not None:
                new_metadata["comparator_type"] = comparator.__class__.__name__
                new_metadata["comparator_name"] = comparator.name
                new_metadata["comparator_config"] = comparator.config or {}
                new_metadata["clip_under_threshold"] = clip
                new_metadata["comparator_explicit"] = True
                substituted._comparison_metadata = new_metadata

            field_default.json_schema_extra = substituted

    extra_fields: Dict[str, Any] = Field(default_factory=dict, exclude=True)

    model_config = {
        "arbitrary_types_allowed": True,
        "extra": "allow",  # Allow extra fields to be stored in extra_fields
    }

    @field_validator("*", mode="after")
    @classmethod
    def _store_sequence_tuples_as_lists(cls, value: Any, info: ValidationInfo) -> Any:
        """Hold a tuple in a ``Sequence[...]`` field as the list it stands for.

        Done once here, so every reader of the field sees what it would see for
        ``List[...]`` (#664).
        """
        if not isinstance(value, tuple):
            return value
        return _coerce_sequence_field_value(
            cls.model_fields[info.field_name].annotation, value
        )

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs):
        """Amend field metadata once pydantic has populated ``model_fields``.

        Runs after ``__init_subclass__``, which is the point of using it: the
        mapping substitution needs the RESOLVED annotation and needs to write to
        the ``FieldInfo`` that ``model_fields`` actually holds. Doing it earlier
        meant writing to a ``FieldInfo`` pydantic had not yet copied, so the
        substitution was silently discarded and the read-time fallback in
        ``ConfigurationHelper`` took over -- which is exactly the schema/engine
        divergence ``_install_object_grade_comparators`` exists to prevent.
        """
        super().__pydantic_init_subclass__(**kwargs)
        cls._check_field_thresholds()
        cls._install_object_grade_comparators()
        cls._collect_required_match_fields()
        cls._require_optional_decision_fields()

    @classmethod
    def _require_optional_decision_fields(cls) -> None:
        """Reject a Choice, Score or Noul field that cannot hold None.

        None means the question was not asked (gold) or not answered
        (prediction), so a non-Optional decision field fails on real data.
        """
        for name, info in cls.model_fields.items():
            if not _is_decision_field_info(info):
                continue
            annotation = unwrap_annotated(info.annotation)
            if type(None) not in getattr(annotation, "__args__", ()) and annotation is not Any:
                raise TypeError(
                    f"Decision field {cls.__name__}.{name} must be Optional "
                    f"(e.g. Optional[str]): None means the question was not "
                    f"asked or not answered."
                )

    def __init_subclass__(cls, **kwargs):
        """Validate field configurations when a StructuredModel subclass is defined."""
        super().__init_subclass__(**kwargs)

        # Validate field configurations using class annotations since model_fields isn't populated yet
        if hasattr(cls, "__annotations__"):
            for field_name, field_type in cls.__annotations__.items():
                if field_name == "extra_fields":
                    continue

                # Get the field default value if it exists
                field_default = getattr(cls, field_name, None)

                # Since ComparableField is now always a function that returns a Field,
                # we need to check if field_default has comparison metadata
                if hasattr(field_default, "json_schema_extra") and callable(
                    field_default.json_schema_extra
                ):
                    # Check for comparison metadata
                    temp_schema = {}
                    field_default.json_schema_extra(temp_schema)
                    if "x-comparison" in temp_schema:
                        # This field was created with ComparableField function - validate constraints
                        if cls._is_list_of_structured_model_type(field_type):
                            comparison_config = temp_schema["x-comparison"]

                            # Threshold validation - only flag a threshold the
                            # caller actually wrote on the field.
                            #
                            # Read from the ``_threshold_explicit`` marker, not
                            # by comparing the resolved value against the legacy
                            # 0.5. That comparison used to be a serviceable
                            # proxy, but a field with no threshold of its own now
                            # inherits one the caller put on the comparator, so
                            # `ComparableField(comparator=Lev(threshold=0.9))`
                            # resolves to 0.9 and the proxy would refuse the
                            # class -- blaming a `threshold` parameter that does
                            # not appear at the call site. The marker says
                            # whether it does, because it records only the
                            # field's own `threshold=` argument and is set before
                            # any comparator threshold is folded in.
                            #
                            # The old proxy stays as the `getattr` fallback for a
                            # field whose extra callable predates the marker: a
                            # worse answer than the marker, and a better one than
                            # silently accepting every threshold.
                            threshold = comparison_config.get("threshold", 0.5)
                            threshold_explicit = getattr(
                                field_default.json_schema_extra,
                                "_threshold_explicit",
                                threshold != 0.5,
                            )
                            if threshold_explicit and not is_valid_threshold(
                                threshold
                            ):
                                # The range error, which points at
                                # match_threshold with a number in range. The
                                # one below would echo 85 back as advice.
                                raise cls._threshold_error(
                                    field_name,
                                    field_default.json_schema_extra,
                                    threshold,
                                    field_type,
                                )
                            if threshold_explicit:
                                # The same template, naming the model and the
                                # element class. It does not echo 0.0 back as
                                # advice: the threshold test is `>=`, so
                                # `match_threshold = 0.0` makes every paired
                                # object a true positive, the misconfiguration
                                # warn_if_threshold_is_zero exists to flag.
                                raise list_threshold_error(
                                    getattr(
                                        field_default.json_schema_extra,
                                        "_threshold_as_written",
                                        threshold,
                                    ),
                                    spelling=PYTHON,
                                    field=field_name,
                                    model=cls.__name__,
                                    element=_list_element_name(field_type),
                                    element_match_threshold=_element_match_threshold(
                                        field_type
                                    ),
                                    set_at=getattr(
                                        field_default.json_schema_extra,
                                        "_set_at",
                                        None,
                                    ),
                                )

                            # The same number, written on the comparator instead.
                            #
                            # This PR makes a comparator threshold reach the
                            # field, which makes it reachable here too: it
                            # resolves, is never read (Hungarian matching uses
                            # the element class's `match_threshold`), and said
                            # nothing -- while the identical value written as
                            # `threshold=` raises above with remediation. One
                            # spelling refused loudly and the other swallowed is
                            # the asymmetry this PR exists to remove.
                            #
                            # Warned, not raised: a comparator instance can be
                            # shared across several fields, so refusing the class
                            # would reject a construction that is legitimate
                            # wherever else it is bound. The field-level
                            # `threshold=` argument cannot be shared that way,
                            # which is why that one is still an error.
                            # Read the INSTANCE off the callable. `x-comparison`
                            # carries only `comparator_type` / `comparator_name`
                            # strings, so asking it for a `comparator` returns
                            # None and this branch was dead on arrival.
                            elif (
                                _named_comparator_threshold(
                                    getattr(
                                        field_default.json_schema_extra,
                                        "_comparator_instance",
                                        None,
                                    )
                                )
                                is not None
                            ):
                                # `_model_identity`, not `__qualname__`. Every
                                # dynamically built model is named `DynamicModel`,
                                # so two unrelated ones sharing a field name key
                                # to the same string and only the first ever
                                # warns. The sibling `_warn_if_threshold_is_zero`
                                # call below uses this helper for exactly that
                                # reason, and I keyed on the name anyway.
                                comparator = getattr(
                                    field_default.json_schema_extra,
                                    "_comparator_instance",
                                    None,
                                )
                                warn_once(
                                    "list-of-models-comparator-threshold",
                                    f"{_model_identity(cls.__name__, cls.__annotations__)}"
                                    f".{field_name}",
                                    list_comparator_warning(
                                        _named_comparator_threshold(comparator),
                                        comparator=python_comparator_source(
                                            comparator
                                        ),
                                        field=field_name,
                                        model=cls.__name__,
                                        element=_list_element_name(field_type),
                                        element_match_threshold=_element_match_threshold(
                                            field_type
                                        ),
                                    ),
                                    category=UserWarning,
                                    stacklevel=stacklevel_outside(
                                        through_warn_once=True
                                    ),
                                )

                            # Comparator validation - only flag if explicitly set to non-default type
                            comparator_type = comparison_config.get(
                                "comparator_type", "LevenshteinComparator"
                            )
                            if (
                                comparator_type != "LevenshteinComparator"
                            ):  # Default comparator type
                                raise ValueError(
                                    f"Field '{field_name}' is a List[StructuredModel] and cannot have a "
                                    f"'comparator' parameter in ComparableField. Object comparison uses each "
                                    f"StructuredModel's individual field comparators instead."
                                )
                    else:
                        continue

                    # Same identity scheme as the match_threshold check below:
                    # a dynamically built model is named "DynamicModel", so two
                    # anonymous configs that share a field name (amount, date,
                    # id -- these recur constantly across document schemas)
                    # would otherwise collide and the second would be silent.
                    # Name the parameter the caller actually wrote. Adopting a
                    # comparator threshold means a `0.0` can arrive here from
                    # `Comparator(threshold=0.0)`, and reporting that as
                    # "sets threshold=0.0" points at a `ComparableField` argument
                    # absent from the call site -- the same misattribution this
                    # PR fixes for the `List[StructuredModel]` error one screen up.
                    #
                    # "Not stated on the field" does not imply "from the
                    # comparator": an importer clears the marker on its own
                    # defaults too, and an inferred mapping threshold copies a
                    # `match_threshold` of 0.0. So the comparator is credited only
                    # when it actually named a threshold.
                    extra = field_default.json_schema_extra
                    from_comparator = not getattr(
                        extra, "_threshold_explicit", True
                    ) and (
                        _named_comparator_threshold(
                            getattr(extra, "_comparator_instance", None)
                        )
                        is not None
                    )
                    _warn_if_threshold_is_zero(
                        temp_schema["x-comparison"].get("threshold"),
                        f"{_model_identity(cls.__name__, cls.__annotations__)}.{field_name}",
                        "comparator threshold" if from_comparator else "threshold",
                    )

        # `match_threshold` is a plain class attribute rather than a field, so
        # it is not covered by the loop above. `None` is not checked, as it was
        # not before, but it does not read as unset as a field's
        # `threshold=None` does: the class keeps `None`, and a comparison that
        # reads it (a list of the class, a bare-annotated field, `evaluate()`)
        # raises `TypeError`. A property or method is not a value to check.
        if "match_threshold" in cls.__dict__:
            value = cls.__dict__["match_threshold"]
            if not (
                value is None
                or callable(value)
                or isinstance(value, (property, classmethod, staticmethod))
                or is_valid_threshold(value)
            ):
                raise match_threshold_error(
                    value,
                    spelling=PYTHON,
                    model=cls.__name__,
                    set_at=outside_location(),
                )
            number = as_threshold(value)
            if number is not None and number is not value:
                # A Decimal, Fraction or numpy number, as the float it means.
                cls.match_threshold = number
            _warn_if_threshold_is_zero(
                cls.__dict__["match_threshold"],
                _model_identity(cls.__name__, cls.__annotations__),
                "match_threshold",
            )

    @classmethod
    def _check_field_thresholds(cls) -> None:
        """Raise if a field's threshold is not a number from 0.0 to 1.0.

        Runs from ``__pydantic_init_subclass__`` over ``model_fields``, not from
        ``__init_subclass__`` over class attributes: ``model_fields`` holds the
        metadata of an ``Annotated[str, ComparableField(...)]`` field, which has
        no class attribute, and resolved annotations under
        ``from __future__ import annotations``, where ``__annotations__`` holds
        the string ``"List[Item]"``. ``ComparableField`` cannot check it, since
        it does not know the model or the field yet.

        The resolved value is checked, not the comparator's own: when the field
        states a threshold, the comparator's is never read (``binary_compare()``
        is its only other reader, and the evaluator does not call it). On a
        ``List[StructuredModel]`` field a comparator threshold is not consulted
        either, since Hungarian matching pairs on the element class's
        ``match_threshold``, so only the field's own is checked there, as the
        importers do.

        An annotation still unresolved (a forward reference, such as ``addr:
        Address`` under ``from __future__ import annotations`` with ``Address``
        defined below) is checked now, as one that adopts its comparator's
        threshold, even when it is visibly a list (``List["Item"]``): stickler
        cannot tell yet whether ``Item`` is a model, and nothing checks the
        field once it resolves. Only a list of models does not adopt, so an
        invalid comparator threshold there raises, though the field would
        ignore it once resolved. When the annotation is visibly a list, the
        message says to remove the comparator if the element is a model.
        A bare name for a list of models (``items: "ItemList"``, with
        ``ItemList = List[Item]`` below) raises too, but its message gives
        only the fix for a field that adopts. A PEP 695 alias is
        read as the type it names once the type it names is defined; before
        that, it is checked as adopting.

        An ``Annotated`` annotation that names something defined further down,
        its type or a value in its metadata, is not yet checked when it is a
        string (quoted whole, or under ``from __future__ import annotations``):
        pydantic holds it as one string until ``model_rebuild()``, so its
        ``ComparableField`` does not exist yet and ``json_schema_extra`` is
        empty here.
        """
        for field_name, field_info in cls.model_fields.items():
            if field_name == _EXTRA_FIELDS_KEY:
                continue
            extra = field_info.json_schema_extra
            metadata = getattr(extra, "_comparison_metadata", None)
            if not callable(extra) or not isinstance(metadata, dict):
                continue
            threshold = metadata.get("threshold")
            if is_valid_threshold(threshold):
                continue
            annotation = field_info.annotation
            if (
                not getattr(extra, "_threshold_explicit", True)
                and not _is_unresolved(annotation)
                and cls._is_list_of_structured_model_type(_unalias(annotation))
            ):
                continue
            raise cls._threshold_error(field_name, extra, threshold, annotation)

    @classmethod
    def _threshold_error(
        cls, field_name: str, extra: Any, threshold: Any, annotation: Any
    ) -> ValueError:
        """The shared threshold error for ``field_name``, in Python spelling."""
        comparator = None
        if not getattr(extra, "_threshold_explicit", True):
            comparator = python_comparator_source(
                getattr(extra, "_comparator_instance", None)
            )
        unresolved = _is_unresolved(annotation)
        resolved = _unalias(annotation)
        list_element = None
        element_match_threshold = None
        if (
            _is_visibly_list(annotation)
            if unresolved
            else cls._is_list_of_structured_model_type(resolved)
        ):
            list_element = _list_element_name(resolved)
            if not unresolved:
                element_match_threshold = _element_match_threshold(resolved)
        nested = (
            comparator is not None
            and not unresolved
            and cls._is_structured_model_type(resolved)
        )
        nested_model = None
        if nested:
            inner = unwrap_optional(unwrap_annotated(resolved))[0]
            nested_model = getattr(inner, "__name__", None)
        # One name not defined yet may be an alias of a list of models;
        # ``Dict[str, Later]`` or ``Tuple[Later, ...]`` never is.
        unresolved_name = _unresolved_type_name(annotation) if unresolved else ""
        return threshold_error(
            threshold,
            spelling=PYTHON,
            field=field_name,
            model=cls.__name__,
            comparator=comparator,
            nested=nested,
            nested_model=nested_model,
            list_element=list_element,
            list_unresolved=unresolved
            and (list_element is not None or bool(unresolved_name)),
            unresolved_name=unresolved_name or None,
            element_match_threshold=element_match_threshold,
            set_at=getattr(extra, "_set_at", None),
        )

    def model_post_init(self, __context):
        """Initialize confidence storage after model creation."""
        # Use object.__setattr__ to bypass Pydantic field detection
        object.__setattr__(self, "__stickler_field_confidences__", {})
        cls = self.__class__
        if not cls.__pydantic_complete__:
            # A forward-referenced nested class built only through a parent's
            # list skips model_rebuild(), so check direct nested values here.
            for field_name, field_info in cls.model_fields.items():
                annotation = field_info.annotation
                while True:
                    inner = unwrap_optional(unwrap_annotated(annotation))[0]
                    if inner is annotation:
                        break
                    annotation = inner
                if not isinstance(annotation, (str, ForwardRef)):
                    continue
                value = getattr(self, field_name, None)
                if not (
                    isinstance(value, StructuredModel)
                    and value.__class__._required_match_fields
                ):
                    continue
                try:
                    annotation = get_type_hints(
                        cls,
                        localns={value.__class__.__name__: value.__class__},
                        include_extras=True,
                    )[field_name]
                except NameError:
                    continue
                while True:
                    inner = unwrap_optional(unwrap_annotated(annotation))[0]
                    if inner is annotation:
                        break
                    annotation = inner
                if _is_model(annotation) and annotation._required_match_fields:
                    required = list(annotation._required_match_fields)
                    raise ValueError(
                        f"Field '{field_name}' is a nested {annotation.__name__}, "
                        f"which sets required_match on {required}. A nested object "
                        f"is not paired, so the veto would never apply. Move the "
                        f"required field up to this class, or make the field a "
                        f"List[{annotation.__name__}]."
                    )

    @classmethod
    def _is_list_of_structured_model_type(cls, field_type) -> bool:
        """Check if a field type annotation represents List[StructuredModel].

        Args:
            field_type: The field type annotation

        Returns:
            True if the field is a List[StructuredModel] type
        """
        # Handle direct imports and typing constructs
        origin = get_origin(field_type)
        if origin is list or origin is List:
            args = get_args(field_type)
            if args:
                # Use consolidated method for element type check
                return cls._is_structured_model_type(args[0])

        # Handle Union types (like Optional[List[StructuredModel]]), in every
        # spelling -- `list[Model] | None` reaches here too. Searches every arm
        # rather than requiring a single one, so a wider union such as
        # `Optional[List[Model]] | Any` still resolves to a list of models.
        else:
            for arg in union_args(field_type):
                if cls._is_list_of_structured_model_type(arg):
                    return True

        return False

    def get_field_confidence(self, field_name: str) -> Optional[float]:
        """Get confidence for a field."""
        # Don't create the attribute - just check if it exists
        if not hasattr(self, "__stickler_field_confidences__"):
            return None
        return self.__stickler_field_confidences__.get(field_name)

    def get_all_confidences(self) -> Dict[str, float]:
        """Get all confidences."""
        # Don't create the attribute - return empty dict if no confidence data
        if not hasattr(self, "__stickler_field_confidences__"):
            return {}
        return self.__stickler_field_confidences__.copy()

    def get_field_extras(self, field_name: str) -> Optional[Dict[str, Any]]:
        """Get user-provided extras for a field (non-system metadata from rich values)."""
        if not hasattr(self, "__stickler_field_extras__"):
            return None
        return self.__stickler_field_extras__.get(field_name)

    def get_all_extras(self) -> Dict[str, Dict[str, Any]]:
        """Get all user-provided extras, keyed by field path."""
        if not hasattr(self, "__stickler_field_extras__"):
            return {}
        return self.__stickler_field_extras__.copy()

    # Names the library writes onto instances via object.__setattr__. User
    # JSON containing any of these at the top level would silently shadow
    # the library's own metadata under ``extra: "allow"``, so from_json
    # rejects them up front rather than letting confidence/extras get
    # overwritten by user data.
    _RESERVED_DUNDER_NAMES: ClassVar[frozenset] = frozenset(
        {
            "__stickler_raw_json__",
            "__stickler_field_confidences__",
            "__stickler_field_extras__",
        }
    )

    @classmethod
    def _from_rich_json(
        cls,
        json_data: Dict[str, Any],
        build: Callable[[Dict[str, Any]], "StructuredModel"],
    ) -> "StructuredModel":
        """``build`` the instance from unwrapped values, and attach their metadata."""
        # A System One answer on a decision field becomes a rich value: the
        # predicted answer plus its probability. The answer object itself
        # stays in __stickler_raw_json__ for the decision metrics.
        from stickler.decisions.normalize import answers_to_rich_values

        rich_data = answers_to_rich_values(cls, json_data)
        # Only process rich values on the top-level call
        processed_data, confidences, extras = RichValueHelper.process_rich_values(
            rich_data
        )
        instance = build(processed_data)
        if confidences:
            object.__setattr__(
                instance, "__stickler_field_confidences__", confidences
            )
        if extras:
            object.__setattr__(instance, "__stickler_field_extras__", extras)
        # Unconditional so map/reduce aggregation works when confidence
        # scores are added later; matches the Rich Value Pattern doc.
        object.__setattr__(instance, "__stickler_raw_json__", json_data)
        return instance

    @classmethod
    def from_json(
        cls,
        json_data: Dict[str, Any],
        process_rich_values: Optional[bool] = None,
        process_confidence: Optional[bool] = None,
    ) -> "StructuredModel":
        """Create a StructuredModel instance from JSON data.

        This method handles missing fields gracefully and stores extra fields
        in the extra_fields attribute. When process_rich_values is True,
        rich value structures (e.g., {"_value": "Widget", "_confidence": 0.95})
        are automatically unwrapped, with metadata stored separately.

        Args:
            json_data: Dictionary containing the JSON data
            process_rich_values: Whether to unwrap rich values on this call.
                Set to False for recursive calls where the parent already handled it.
            process_confidence: Deprecated alias for ``process_rich_values``;
                emits a DeprecationWarning. Will be removed in a future
                release.

        Returns:
            StructuredModel instance created from the JSON data

        Raises:
            ValueError: If ``json_data`` contains any reserved
                ``__stickler_*`` dunder name at the top level.
        """
        if isinstance(json_data, dict):
            reserved_in_payload = cls._RESERVED_DUNDER_NAMES.intersection(json_data)
            if reserved_in_payload:
                raise ValueError(
                    f"json_data contains reserved key(s): "
                    f"{sorted(reserved_in_payload)}. The "
                    f"'__stickler_*' namespace is reserved for library "
                    f"metadata and cannot appear in user payloads."
                )

        if process_confidence is not None:
            warn_once(
                "process_confidence_kwarg",
                "",
                "StructuredModel.from_json(process_confidence=...) is "
                "deprecated; use process_rich_values=... instead. Support "
                "for the legacy kwarg will be removed in a future release.",
            )
            if process_rich_values is None:
                process_rich_values = process_confidence

        if process_rich_values is None:
            process_rich_values = True

        if process_rich_values:
            instance = cls._from_rich_json(
                json_data, lambda data: ConfigurationHelper.from_json(cls, data)
            )
        else:
            # Skip rich value processing for recursive calls
            instance = ConfigurationHelper.from_json(cls, json_data)
        return instance

    @classmethod
    def model_from_json(cls, config: Dict[str, Any]) -> Type["StructuredModel"]:
        """Create a StructuredModel subclass from JSON configuration using Pydantic's create_model().

        This method leverages Pydantic's native dynamic model creation capabilities to ensure
        full compatibility with all Pydantic features while adding structured comparison
        functionality through inherited StructuredModel methods.

        The generated model inherits all StructuredModel capabilities:
        - compare_with() method for detailed comparisons
        - Field-level comparison configuration
        - Hungarian algorithm for list matching
        - Confusion matrix generation
        - JSON schema with comparison metadata

        Args:
            config: JSON configuration with fields, comparators, and model settings.
                   Required keys:
                   - fields: Dict mapping field names to field configurations
                   Optional keys:
                   - model_name: Name for the generated class (default: "DynamicModel")
                   - match_threshold: Overall matching threshold (default: 0.7)

                   Field configuration format:
                   {
                       "type": "str|int|float|bool|List[str]|etc.",  # Required
                       "comparator": "LevenshteinComparator|ExactComparator|etc.",  # Optional
                       "comparator_config": {"threshold": 0.9},  # Optional; a threshold the field adopts must be a number from 0.0 to 1.0, else ValueError
                       "threshold": 0.8,  # Optional; default: a threshold named on the comparator (comparator_config or a custom constructor), else 0.5
                       "weight": 2.0,     # Optional, default 1.0
                       "required_match": true,  # Optional, default false
                       "required": true,  # Optional, default false
                       "default": "value", # Optional
                       "description": "Field description",  # Optional
                       "alias": "field_alias",  # Optional
                       "examples": ["example1", "example2"]  # Optional
                   }

        Returns:
            A fully functional StructuredModel subclass created with create_model()

        Raises:
            ValueError: If configuration is invalid or contains unsupported types/comparators
            KeyError: If required configuration keys are missing

        Examples:
            >>> config = {
            ...     "model_name": "Product",
            ...     "match_threshold": 0.8,
            ...     "fields": {
            ...         "name": {
            ...             "type": "str",
            ...             "comparator": "LevenshteinComparator",
            ...             "threshold": 0.8,
            ...             "weight": 2.0,
            ...             "required": True
            ...         },
            ...         "price": {
            ...             "type": "float",
            ...             "comparator": "NumericComparator",
            ...             "default": 0.0
            ...         }
            ...     }
            ... }
            >>> ProductClass = StructuredModel.model_from_json(config)
            >>> isinstance(ProductClass.model_fields, dict)  # Full Pydantic compatibility
            True
            >>> product = ProductClass(name="Widget", price=29.99)
            >>> product.name
            'Widget'
            >>> result = product.compare_with(ProductClass(name="Widget", price=29.99))
            >>> result["overall_score"]
            1.0
        """
        # Delegate to ModelFactory for dynamic model creation
        from .model_factory import ModelFactory

        return ModelFactory.create_model_from_json(config, base_class=cls)

    @classmethod
    def from_json_schema(cls, schema: Dict[str, Any]) -> Type["StructuredModel"]:
        """Create a StructuredModel subclass from a JSON Schema document.

        This method accepts standard JSON Schema documents and creates fully functional
        StructuredModel classes with comparison capabilities. Supports JSON Schema draft-07+.

        Comparison behavior can be customized using x-aws-stickler-* extension fields:

        Field-Level Extensions:
        -----------------------
        - x-aws-stickler-comparator: Comparator algorithm name (built-in or registered custom)
        - x-aws-stickler-comparator-config: Keyword arguments for that comparator
        - x-aws-stickler-threshold: Similarity threshold for match/no-match (0.0-1.0,
          default: a threshold named on the comparator, in
          x-aws-stickler-comparator-config or by a custom comparator's
          constructor, else the type default, such as 0.5 for a string and 0.7
          for a nested object).
          Whichever threshold the field uses must be a number from 0.0 to 1.0;
          any other value raises ValueError naming the model and the field.
        - x-aws-stickler-weight: Field importance in overall scoring (>0.0, default: 1.0)
        - x-aws-stickler-clip-under-threshold: Clip scores below threshold to 0.0
          (bool, default: true; false on a free-form object, an array of them,
          or an array of models)
        - x-aws-stickler-required-match: ``ComparableField(required_match=True)``
          for this property, with the same field rules (bool, default: false)

        An object with properties is scored field by field, so a comparator on
        it, and any comparator-config key but threshold, has no effect and emits
        a UserWarning; a threshold the comparator names still gates it. An array
        of objects with properties reads no comparator config. A free-form
        object, or an array of them, reads both keys.

        Model-Level Extensions:
        -----------------------
        - x-aws-stickler-model-name: Generated class name (default: "DynamicModel")
        - x-aws-stickler-match-threshold: Overall match threshold (default: 0.7)
        - x-aws-stickler-infer-unspecified: Infer a comparator for any property
          that names none, using the same rules stickler.evaluate() uses
          (default: False)

        Supported Features:
        -------------------
        - Primitive types: string, number, integer, boolean, null
        - Draft 7 list-form type unions, including nullable types
        - allOf object composition and multi-arm anyOf / oneOf unions
        - Object schemas inferred from properties when type is omitted
        - Nested objects and arrays (primitive/object items)
        - Required fields, defaults, and descriptions
        - Schema references ($ref with #/definitions/ and #/$defs/)

        Validation constraints (minLength, pattern, minimum, ...) are read for
        comparator selection and then dropped, not enforced. An extraction that
        violates one is an ordinary low-scoring candidate, not a construction error.

        Default Type Mappings:
        ----------------------
        Each property is parsed to a strict Python annotation, the comparator is
        chosen from that annotation, and the annotation is widened back to the JSON
        value type. So format, enum and const do refine the choice even though the
        built field ends up a plain str; read the result back with to_json_schema().

        - string → LevenshteinComparator (threshold: 0.5)
        - number/integer → NumericComparator (threshold: 0.5)
        - boolean → ExactComparator (threshold: 0.5, immaterial: Exact scores 0.0 or 1.0)
        - format date/date-time → DateComparator (threshold: 1.0)
        - enum, const, format uri/uuid/time → ExactComparator (threshold: 1.0)
        - arrays → Hungarian matching with element-appropriate comparators
        - objects → Recursive field-by-field comparison

        Args:
            schema: JSON Schema document as a dictionary

        Returns:
            StructuredModel subclass created from the schema

        Raises:
            ValueError: If schema is invalid or contains unsupported features
            jsonschema.exceptions.SchemaError: If schema doesn't conform to JSON Schema spec

        Examples:
            Basic usage with standard JSON Schema:
            >>> schema = {
            ...     "type": "object",
            ...     "properties": {
            ...         "name": {"type": "string"},
            ...         "age": {"type": "integer"},
            ...         "email": {"type": "string"}
            ...     },
            ...     "required": ["name", "email"]
            ... }
            >>> PersonModel = StructuredModel.from_json_schema(schema)
            >>> person1 = PersonModel(name="Alice", age=30, email="alice@example.com")
            >>> person2 = PersonModel(name="Alicia", age=30, email="alice@example.com")
            >>> result = person1.compare_with(person2)
            >>> # name field uses LevenshteinComparator, age uses NumericComparator

            Advanced usage with x-aws-stickler-* extensions:
            >>> schema = {
            ...     "type": "object",
            ...     "x-aws-stickler-model-name": "Product",
            ...     "x-aws-stickler-match-threshold": 0.8,
            ...     "properties": {
            ...         "name": {
            ...             "type": "string",
            ...             "x-aws-stickler-comparator": "LevenshteinComparator",
            ...             "x-aws-stickler-threshold": 0.9,
            ...             "x-aws-stickler-weight": 2.0,
            ...         },
            ...         "price": {
            ...             "type": "number",
            ...             "x-aws-stickler-comparator": "NumericComparator",
            ...             "x-aws-stickler-threshold": 0.95,
            ...             "x-aws-stickler-clip-under-threshold": true
            ...         }
            ...     },
            ...     "required": ["name"]
            ... }
            >>> ProductModel = StructuredModel.from_json_schema(schema)
            >>> result = product1.compare_with(product2)
            >>> # name field has weight=2.0, price field clips scores below 0.95
        """

        return cls._from_json_schema_internal(schema, field_path="")

    @classmethod
    def from_pydantic(
        cls,
        model_cls: Type,
        *,
        weight_hints: bool = False,
        match_threshold: float = 0.7,
    ) -> Type["StructuredModel"]:
        """Create a StructuredModel subclass from a vanilla pydantic model class.

        Walks the live ``model_cls.model_fields`` and infers a sensible
        comparator/threshold per field from the Python type and field name
        (see ``stickler.auto``): ``bool``/``Enum``/``Literal`` -> Exact,
        ``int``/``float`` -> Numeric, ``date``/``datetime`` -> Date,
        ``str`` -> Levenshtein, with name-token refinement (``*_id`` -> Exact,
        ``*amount`` -> Numeric, ...) gated on type compatibility. Nested
        ``BaseModel`` and ``List[BaseModel]`` fields recurse.

        The result is an ordinary StructuredModel subclass: construct
        instances from your pydantic instances via
        ``Model.from_json(instance.model_dump())``, compare with
        ``compare_with()``, feed pairs to ``BulkStructuredModelEvaluator``,
        or export with ``to_stickler_config()`` / ``to_json_schema()``, edit,
        and rebuild if you want different comparators.

        Args:
            model_cls: A ``pydantic.BaseModel`` subclass (e.g. a Strands
                agent ``response_model``). A StructuredModel subclass is
                returned unchanged (explicit configuration always wins). A
                ``RootModel`` raises ``TypeError``, as this class and at any
                nested model or ``List[BaseModel]`` element the builder
                mirrors: its value has no field name to score it under.
            weight_hints: Apply name-token weight heuristics (default off, so
                weights stay uniform).
            match_threshold: Overall match threshold for the generated model.

        Returns:
            A StructuredModel subclass mirroring ``model_cls`` with inferred
            comparison configuration.

        Examples:
            >>> class Invoice(BaseModel):
            ...     invoice_id: str
            ...     total_amount: float
            >>> InvoiceEval = StructuredModel.from_pydantic(Invoice)
            >>> gt = InvoiceEval.from_json(gt_invoice.model_dump())
            >>> pred = InvoiceEval.from_json(pred_invoice.model_dump())
            >>> gt.compare_with(pred)["overall_score"]
        """
        from ...auto.builder import structured_model_for

        if isinstance(model_cls, type) and issubclass(model_cls, cls):
            return model_cls
        return structured_model_for(
            model_cls,
            weight_hints=weight_hints,
            match_threshold=match_threshold,
        )

    @classmethod
    def _from_json_schema_internal(
        cls, schema: Dict[str, Any], field_path: str
    ) -> Type["StructuredModel"]:
        """Internal method for creating StructuredModel from JSON Schema with field path tracking.

        This is used internally for recursive calls to track field paths for error messages.
        External callers should use from_json_schema() instead.

        Args:
            schema: JSON Schema document as a dictionary
            field_path: Current field path for error messages (e.g., "address.street")

        Returns:
            StructuredModel subclass created from the schema
        """
        # Import dependencies
        from ..utils.json_schema_validator import validate_json_schema
        from .json_schema_field_converter import JsonSchemaFieldConverter
        from .model_factory import ModelFactory

        # Validate against the JSON Schema spec before reading any field from it
        try:
            validate_json_schema(schema)
        except Exception as e:
            raise ValueError(
                f"Invalid JSON Schema: {e}. "
                f"Please ensure the schema conforms to JSON Schema draft-07 specification."
            )

        if "properties" not in schema and not any(
            keyword in schema for keyword in ("allOf", "anyOf", "oneOf", "$ref")
        ):
            raise ValueError("JSON Schema must contain 'properties'")

        # Model-level metadata lives in x-aws-stickler-* extension keys
        model_name = schema.get("x-aws-stickler-model-name", "DynamicModel")
        match_threshold = schema.get("x-aws-stickler-match-threshold", 0.7)

        # Validate model name
        if not isinstance(model_name, str) or not model_name.isidentifier():
            raise ValueError(
                f"x-aws-stickler-model-name must be a valid Python identifier, "
                f"got: {model_name}"
            )

        # Validate match threshold, with the message every path shares.
        if not is_valid_threshold(match_threshold):
            from .json_schema_importer import schema_model_label

            raise match_threshold_error(
                match_threshold, spelling=SCHEMA, model=schema_model_label(schema)
            )

        # Convert through the schema library. Composed/root-ref schemas may not
        # carry ``properties`` at this level; the importer resolves them first.
        properties = schema.get("properties", {})
        required = schema.get("required", [])

        # Create converter and convert properties to field definitions
        converter = JsonSchemaFieldConverter(schema, field_path=field_path)
        field_definitions = converter.convert_properties_to_fields(properties, required)

        # Create the model using ModelFactory
        return ModelFactory.create_model_from_fields(
            model_name=model_name,
            field_definitions=field_definitions,
            match_threshold=match_threshold,
            base_class=cls,
            _scoreable_numbers=True,
        )

    @classmethod
    def _is_structured_field_type(cls, field_info) -> bool:
        """Check if a field represents a structured type that needs special handling.

        Args:
            field_info: Pydantic field info object

        Returns:
            True if the field is a List[StructuredModel] or StructuredModel type
        """
        return ConfigurationHelper.is_structured_field_type(field_info)

    @classmethod
    def _get_comparison_info(cls, field_name: str) -> ComparableField:
        """Extract comparison info from a field.

        Args:
            field_name: Name of the field to get comparison info for

        Returns:
            ComparableField object with comparison configuration
        """
        return ConfigurationHelper.get_comparison_info(cls, field_name)

    def _should_use_hierarchical_structure(self, val: Any, field_name: str) -> bool:
        """Check if a list value should maintain hierarchical structure.

        For lists, we need to check if they should maintain hierarchical structure
        based on their field type configuration.

        Args:
            val: Value to check (typically a list)
            field_name: Name of the field being evaluated

        Returns:
            True if the value should use hierarchical structure, False otherwise
        """
        if isinstance(val, list):
            # Check if this field is configured as List[StructuredModel]
            field_info = self.__class__.model_fields.get(field_name)
            if field_info and self._is_structured_field_type(field_info):
                return True
        return False

    def _is_list_field(self, field_name: str) -> bool:
        """Check if a field is ANY list type.

        Args:
            field_name: Name of the field to check

        Returns:
            True if the field is a list type (List[str], List[StructuredModel], etc.)
        """
        field_info = self.__class__.model_fields.get(field_name)
        if not field_info:
            return False

        field_type = field_info.annotation
        return _annotation_is_list(field_type)

    def _compare_unordered_lists(
        self,
        gt_list: List[Any],
        pred_list: List[Any],
        comparator: BaseComparator,
        threshold: float,
        clip_under_threshold: bool = True,
        field_name: str = "",
    ) -> Dict[str, Any]:
        """Compare two lists as unordered collections using Hungarian matching.

        Args:
            list1: First list
            list2: Second list
            comparator: Comparator to use for item comparison
            threshold: Minimum score to consider a match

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
        return ComparisonHelper.compare_unordered_lists(
            gt_list,
            pred_list,
            comparator,
            threshold,
            clip_under_threshold,
            model_cls=self.__class__,
            field_name=field_name,
        )

    def compare_field_raw(
        self, field_name: str, other_value: Any
    ) -> Optional[float]:
        """Compare a single field with a value WITHOUT applying thresholds.

        This version is used by the compare method to get raw similarity scores.

        Args:
            field_name: Name of the field to compare
            other_value: Value to compare with

        Returns:
            Raw similarity score between 0.0 and 1.0 without threshold filtering,
            or ``None`` when the field has no scorable content (for example, a
            nested model or list with only unasked decisions).
        """
        # Get our field value
        my_value = getattr(self, field_name)

        # A mapping pair whose comparator scores scalars: report 0.0 with a
        # warning rather than letting the comparator raise. The same
        # `can_compare_object_pair` gate the dispatcher and the model half of
        # this function use, so compare() and compare_with() agree (#233).
        if isinstance(my_value, dict) and isinstance(other_value, dict):
            info = self.__class__._get_comparison_info(field_name)
            if not ConfigurationHelper.can_compare_object_pair(
                self.__class__, field_name, info.comparator, my_value, other_value
            ):
                return 0.0

        # If both values are of one StructuredModel class, use recursive compare_with
        if isinstance(my_value, StructuredModel) and type(my_value) is type(
            other_value
        ):
            # Use compare_with for rich comparison, but extract the raw score
            comparison_result = my_value.compare_with(
                other_value,
                include_confusion_matrix=False,
                document_non_matches=False,
                evaluator_format=False,
                recall_with_fd=False,
            )
            if comparison_result.get("unscored"):
                return None
            return comparison_result["overall_score"]

        # For non-StructuredModel fields, use existing logic
        return ComparisonHelper.compare_field_raw(self, field_name, other_value)

    def compare_recursive(self, other: "StructuredModel") -> dict:
        """The ONE clean recursive function that handles everything.

        Enhanced to capture BOTH confusion matrix metrics AND similarity scores
        in a single traversal to eliminate double traversal inefficiency.

        PHASE 2: Delegates to ComparisonEngine while maintaining identical behavior.

        Args:
            other: Another instance of the same model to compare with

        Returns:
            Dictionary with clean hierarchical structure:
            - overall: TP, FP, TN, FN, FD, FA counts + similarity_score
            - fields: Recursive structure for each field with scores
            - non_matches: List of non-matching items
        """
        from .comparison_engine import ComparisonEngine

        engine = ComparisonEngine(self)
        return engine.compare_recursive(other)

    def _dispatch_field_comparison(
        self, field_name: str, gt_val: Any, pred_val: Any
    ) -> dict:
        """Enhanced case-based dispatch using match statements for clean logic flow.

        DEPRECATED: This method now delegates to ComparisonDispatcher.
        Kept for backward compatibility with any external callers.
        """
        from .comparison_dispatcher import ComparisonDispatcher

        dispatcher = ComparisonDispatcher(self)
        return dispatcher.dispatch_field_comparison(field_name, gt_val, pred_val)

    def _add_derived_metrics_to_result(
        self, result: dict, recall_with_fd: bool = False
    ) -> dict:
        """Walk through result and add 'derived' fields with F1, precision, recall, accuracy.

        This method delegates to DerivedMetricsCalculator for the actual implementation.

        Args:
            result: Result from compare_recursive with basic TP, FP, FN, etc. metrics
            recall_with_fd: If True, include FD in recall denominator (TP/(TP+FN+FD))
                           If False, use traditional recall (TP/(TP+FN))

        Returns:
            Modified result with 'derived' fields added at each level
        """
        from .derived_metrics_calculator import DerivedMetricsCalculator

        calculator = DerivedMetricsCalculator()
        return calculator.add_derived_metrics_to_result(result, recall_with_fd)

    def compare(self, other: "StructuredModel") -> float:
        """Compare this model with another and return a scalar similarity score.

        Returns the overall weighted average score regardless of sufficient/necessary field matching.
        This provides a more nuanced score for use in comparators.

        Args:
            other: Another instance of the same model to compare with

        Returns:
            Similarity score between 0.0 and 1.0
        """
        return self._compare_with_nested_scores(other, {})

    def _compare_with_nested_scores(
        self, other: "StructuredModel", nested_scores: Dict[str, float]
    ) -> float:
        """Score as :meth:`compare`, reusing nested models already compared.

        Args:
            other: Another instance of the same model to compare with
            nested_scores: What ``compare_field_raw`` would return for each
                nested-model field a traversal has already scored. Other fields
                are compared here.
        """
        # We'll calculate the overall weighted score directly instead of using compare_with
        # This ensures that sufficient/necessary field rules don't cause a zero score
        # when at least some fields match

        total_score = 0.0
        total_weight = 0.0
        compared_fields = 0

        for field_name in self.__class__.model_fields:
            # Skip the extra_fields attribute in comparison
            if field_name == "extra_fields":
                continue
            if hasattr(other, field_name):
                self_value = getattr(self, field_name)
                other_value = getattr(other, field_name)

                # A true negative is absence of evidence, not evidence that two
                # objects match. Omit absent-on-both fields from the weighted
                # average that Hungarian matching uses. The cheap guard preserves
                # the populated-value fast path in pairwise cost matrices.
                if _maybe_absent(self_value) and _maybe_absent(other_value):
                    is_absent = (
                        NullHelper.is_effectively_null_for_lists
                        if self._is_list_field(field_name)
                        else NullHelper.is_effectively_null_for_primitives
                    )
                    if is_absent(self_value) and is_absent(other_value):
                        continue

                # A decision question with no gold answer was not asked, so it
                # carries no weight even if the other side answered it.
                if self_value is None and _is_decision_field_info(
                    self.__class__.model_fields[field_name]
                ):
                    continue

                # Get field configuration
                info = self.__class__._get_comparison_info(field_name)
                # Use weight from ComparableField object
                weight = info.weight

                # Compare field values WITHOUT applying thresholds
                if field_name in nested_scores:
                    field_score = nested_scores[field_name]
                else:
                    field_score = self.compare_field_raw(field_name, other_value)

                # A nested model with only unasked decisions returns None from
                # compare_with(); treat it as unscored and leave it out of
                # total_weight, just like an unasked decision field (#706).
                if field_score is None:
                    continue

                # Update total score
                compared_fields += 1
                total_score += field_score * weight
                total_weight += weight

        # Calculate overall score
        if total_weight > 0:
            return total_score / total_weight

        # `total_weight == 0` has two causes and they are not the same result.
        #
        # Fields were compared, but every declared weight was zero. The values
        # may disagree completely, so a perfect score is unjustified and would
        # make every pairing in a list of such models free under Hungarian
        # matching. Return 0.0, which is also what `compare_with()` reports.
        if compared_fields:
            return 0.0

        # Nothing was compared: every field was absent on both sides, or the two
        # objects share no fields. Nothing disagreed, so identical empty objects
        # remain a perfect match (#233).
        return 1.0

    def compare_with(
        self,
        other: "StructuredModel",
        include_confusion_matrix: bool = False,
        document_non_matches: bool = False,
        evaluator_format: bool = False,
        recall_with_fd: bool = False,
        add_derived_metrics: bool = True,
        document_field_comparisons: bool = False,
        add_confidence_metrics: bool = False,
        confidence_metrics: Optional[List[Any]] = None,
        add_bbox_metrics: bool = False,
        bbox_iou_thresholds: Optional[Union[float, Iterable[float]]] = None,
    ) -> Dict[str, Any]:
        """Compare this model with another instance using SINGLE TRAVERSAL optimization.

        PHASE 2: Delegates to ComparisonEngine while maintaining identical behavior.

        Args:
            other: Another instance of the same model to compare with
            include_confusion_matrix: Whether to include confusion matrix
                calculations. The result carries two rollup nodes answering
                different questions: `overall` classifies this node's direct
                children (for a list field, whether each pairing was genuine or
                spurious; at the root, its own fields, so the two units can mix
                in one count -- read a list field's own `overall` for a count of
                items), while `aggregate` gives leaf
                detail for the objects that were comparable. A LIST ITEM below
                the element class's `match_threshold` is one FD and is not
                descended into, so lowering `match_threshold` is how you get
                leaf detail for a marginal list item. A single nested
                `StructuredModel` field is not gated this way: its leaves are
                always reported on `aggregate`, and its `overall` verdict comes
                from the field's own `threshold`, not from `match_threshold`.
                See
                https://awslabs.github.io/stickler/Guides/Evaluation/understanding-results/#overall-vs-aggregate
            document_non_matches: Whether to document non-matches for analysis
            evaluator_format: Whether to format results for the evaluator.
                Its ``non_matches`` key is present only with
                ``document_non_matches=True``, as in the default output.
            recall_with_fd: If True, include FD in recall denominator (TP/(TP+FN+FD))
                            If False, use traditional recall (TP/(TP+FN))
            add_derived_metrics: Whether to add derived metrics to confusion matrix
            document_field_comparisons: Whether to document all matches and non matches made in the comparison
            add_confidence_metrics: Whether to add confidence calibration metrics.
                Emits a UserWarning recommending BulkStructuredModelEvaluator for
                statistically meaningful results.
            confidence_metrics: Optional list of ConfidenceMetric instances to compute.
                Defaults to [AUROCMetric()] if not provided. Only used when
                add_confidence_metrics=True. For bulk evaluation, pass the metric
                list to BulkStructuredModelEvaluator instead.
            add_bbox_metrics: Whether to add bounding-box mAP metrics (single-doc
                sanity check). Emits a UserWarning recommending
                BulkStructuredModelEvaluator with BBoxMAPAccumulator for
                statistically meaningful results.
            bbox_iou_thresholds: A single IoU threshold or an iterable of them
                for mAP. Defaults to the COCO range (0.50, 0.55, ..., 0.95).
                Only used when add_bbox_metrics=True.

        Returns:
            Dictionary with comparison results including:
            - field_scores: Scores for each field
            - overall_score: Weighted average score
            - confusion_matrix: (optional) Confusion matrix data if requested
            - non_matches: (optional) Non-match documentation if requested
            - field_comparisons: (optional) Field level comparison information if requested
            - confidence_metrics: (optional) Confidence calibration metrics if requested
        """
        from .comparison_engine import ComparisonEngine

        engine = ComparisonEngine(self)
        token = enter_comparison()
        try:
            result = engine.compare_with(
                other,
                include_confusion_matrix=include_confusion_matrix,
                document_non_matches=document_non_matches,
                evaluator_format=evaluator_format,
                recall_with_fd=recall_with_fd,
                add_derived_metrics=add_derived_metrics,
                document_field_comparisons=document_field_comparisons,
                add_confidence_metrics=add_confidence_metrics,
                confidence_metrics=confidence_metrics,
                add_bbox_metrics=add_bbox_metrics,
                bbox_iou_thresholds=bbox_iou_thresholds,
            )
        finally:
            leave_comparison(token)
        if token is not None and engine.score_moves:
            warn_score_change()
        return result

    def _format_for_evaluator(
        self,
        result: Dict[str, Any],
        other: "StructuredModel",
        recall_with_fd: bool = False,
        recursive_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Format comparison results for evaluator compatibility.

        Args:
            result: Standard comparison result from compare_with
            other: The other model being compared
            recall_with_fd: Whether to include FD in recall denominator
            recursive_result: The ``compare_recursive`` result, whose counts
                give precision and recall

        Returns:
            Dictionary in evaluator format with overall, fields, confusion_matrix
        """
        return EvaluatorFormatHelper.format_for_evaluator(
            self, result, other, recall_with_fd, recursive_result
        )

    @classmethod
    def model_json_schema(cls, **kwargs):
        """Render the model's shape for external consumers.

        This is Pydantic's contract for "describe this shape", and it is what
        schema consumers such as Strands' ``convert_pydantic_to_tool_spec``
        call. Three corrections are applied to the standard rendering so a
        configured ``StructuredModel`` describes the same shape as the plain
        ``BaseModel`` a developer would otherwise write (issue #188):

        - ``required`` is derived from the annotation, so ``shipment_id: str``
          renders required even though ``ComparableField`` assigns
          ``default=None`` for construction tolerance, and required fields do
          not carry a contradictory ``default: null``.
        - Comparison configuration (``x-comparison``) is not emitted.
          Evaluation config is not part of the shape; the deliberate export
          path ``to_json_schema()`` still carries it as ``x-aws-stickler-*``
          extensions.
        - The internal ``extra_fields`` property is not emitted (top level or
          nested ``$defs``); it holds unmatched input keys and is not part of
          the data contract. This also lets the output round-trip through
          ``from_json_schema()`` (issue #214).

        Field-level ``description``, ``examples``, and ``alias`` pass through
        untouched, since those are genuinely useful to a schema consumer.

        Args:
            **kwargs: Arguments to pass to the parent method

        Returns:
            JSON schema describing the model's shape
        """
        # Compose with a caller-supplied generator rather than deferring to it.
        # `schema_generator` is a documented public parameter, and
        # `setdefault` would leave a caller's class in place -- silently
        # dropping the requiredness derivation and rendering `required` as
        # absent again, which is the bug this method exists to fix. The mixin
        # only overrides `field_is_required`, so it composes with anything.
        kwargs["schema_generator"] = _compose_schema_generator(
            kwargs.get("schema_generator")
        )
        schema = super().model_json_schema(**kwargs)

        # `json_schema_extra` attaches `x-comparison` during generation, so the
        # strip below removes it rather than declining to add it. Comparison
        # config is stickler's own bookkeeping and has no meaning to a schema
        # consumer; `to_json_schema()` is the export that deliberately carries
        # it, as `x-aws-stickler-*`.
        for schema_obj in (schema, *schema.get("$defs", {}).values()):
            _strip_extra_fields_property(schema_obj)
            _drop_null_defaults_for_required(schema_obj)
        _strip_x_comparison(schema)

        return schema

    @classmethod
    def to_json_schema(cls) -> Dict[str, Any]:
        """Export model as JSON Schema with x-aws-stickler-* extensions.

        Creates a JSON Schema document compatible with from_json_schema() for
        round-trip serialization. Extracts comparison metadata from fields and
        formats them as x-aws-stickler-* extensions.

        Returns:
            JSON Schema dict with x-aws-stickler-* extensions

        Raises:
            ValueError: For a field that is a union with a model arm, or a
                StructuredModel inside a nested list, which
                to_stickler_config() has no type for, so both exports refuse
                it. The message names the model and the field.

        Example:
            >>> class Product(StructuredModel):
            ...     name: str = ComparableField(threshold=0.8, weight=2.0)
            ...     price: float = ComparableField(threshold=0.95)
            >>> schema = Product.to_json_schema()
            >>> ReconstructedProduct = StructuredModel.from_json_schema(schema)
            >>> # ReconstructedProduct has identical comparison behavior
        """
        from .json_schema_field_converter import (
            PYTHON_TYPE_TO_JSON_TYPE,
            JsonSchemaFieldConverter,
            add_exportable_default,
            first_model_in_type,
            string_accepts_every_value,
            warn_dropped_model_default,
            warn_unmapped_export,
        )

        # schema/field_path unused for export operations - only needed for import
        converter = JsonSchemaFieldConverter(schema={}, field_path="")

        schema = {
            "type": "object",
            "x-aws-stickler-model-name": cls.__name__,
            "properties": {},
            "required": [],
        }

        # Add match_threshold if available (check both attribute names for compatibility)
        threshold = getattr(cls, "match_threshold", None)
        if threshold is None:
            threshold = getattr(cls, "_match_threshold", None)
        if threshold is not None:
            schema["x-aws-stickler-match-threshold"] = threshold

        for field_name, field_info in cls.model_fields.items():
            # Skip extra_fields to avoid circular serialization issues
            if field_name == "extra_fields":
                continue

            field_type = field_info.annotation

            # Validate field has type annotation
            if field_type is None:
                # Defensive: unreachable through normal Pydantic model construction
                raise ValueError(f"Field '{field_name}' has no type annotation")

            # Unwrap Optional and Annotated before type checking. Pydantic keeps
            # Annotated inside a union, so `Annotated[Card, Field(...)] | None`
            # is stored as `Optional[Annotated[Card, ...]]`, and without this
            # the model missed the recursive branch below.
            field_type = ConfigurationHelper.strip_annotation_wrappers(field_type)

            # A union with a model arm, or a StructuredModel inside a nested
            # list, has no type to export as.
            cls._refuse_untyped_export(
                field_info.annotation,
                f"to_json_schema() field '{cls.__name__}.{field_name}'",
            )
            # Check if nested StructuredModel - recursively export to maintain full configuration
            if cls._is_structured_model_type(field_type):
                property_schema = field_type.to_json_schema()
                if (
                    annotation_is_nullable(field_info.annotation)
                    and field_info.is_required()
                ):
                    property_schema["type"] = ["object", "null"]
                metadata = cls._export_metadata(field_name)
                metadata.pop("comparator", None)
                extensions = converter._build_comparison_extensions(
                    metadata, output_format="json_schema"
                )
                property_schema.update(extensions)
            elif get_origin(field_type) is list:
                # Handle List[StructuredModel] or List[primitive]
                args = get_args(field_type)
                if not args:
                    # Defensive: unreachable through normal Pydantic model construction
                    raise ValueError(
                        f"Field '{field_name}' has unparameterized list type. "
                        f"Use List[str], List[int], etc."
                    )
                # Unwrap an optional element before dispatching on it.
                # `_is_structured_model_type` unwraps internally, so without this
                # `List[Optional[Model]]` passed the check and then called
                # `to_json_schema()` on the `Optional[...]` wrapper, which has no
                # such attribute -- an AttributeError instead of a schema. The
                # primitive branch needs it too: `Optional[int]` is not a key in
                # PYTHON_TYPE_TO_JSON_TYPE, so it fell through to "string".
                # Annotated is stripped for the same reason, so
                # `List[Annotated[Card, "m"]]` reaches the recursive branch.
                # Any union with a None arm, not only `Optional[T]`:
                # `List[Union[str, Literal["b"], None]]` wrote string items
                # without null, and the rebuilt model rejected its None items.
                element_is_nullable = annotation_is_nullable(args[0])
                element_type = ConfigurationHelper.strip_annotation_wrappers(args[0])

                if cls._is_structured_model_type(element_type):
                    # List of StructuredModels - recursively export element schema
                    items_schema = element_type.to_json_schema()
                    if element_is_nullable:
                        items_schema = {"anyOf": [items_schema, {"type": "null"}]}
                    property_schema = {
                        "type": "array",
                        "items": items_schema,
                    }
                    # Without the factory's `[]`, `default_factory=list`
                    # imported back as None (#360).
                    add_exportable_default(property_schema, field_info)
                    metadata = cls._export_metadata(field_name)
                    metadata.pop("comparator", None)
                    # Drop the threshold for the same reason as the comparator:
                    # neither is read for a list of models. Hungarian matching
                    # uses each element class's `match_threshold`, which the
                    # recursive `items_schema` above already carries. Exporting
                    # it was worse than redundant -- `from_json_schema()` reads
                    # `x-aws-stickler-threshold` as a threshold the caller named,
                    # and a named threshold on a list-of-model field is an error,
                    # so a model exported here could not be imported back.
                    metadata.pop("threshold", None)
                    extensions = converter._build_comparison_extensions(
                        metadata, output_format="json_schema"
                    )
                    property_schema.update(extensions)
                else:
                    # List of scalars or mappings - build array schema manually.
                    # A mapping element is a free-form `{"type": "object"}`, which
                    # the importer reads back as `dict`. Falling through to "string"
                    # re-imported `List[Dict[...]]` as `List[str]`, which then
                    # rejected the data the original accepted (#333).
                    if cls._is_mapping_element(args[0]):
                        json_element_type = "object"
                    else:
                        json_element_type = PYTHON_TYPE_TO_JSON_TYPE.get(
                            element_type, "string"
                        )
                    property_schema = {
                        "type": "array",
                        "items": {
                            "type": [json_element_type, "null"]
                            if element_is_nullable
                            else json_element_type
                        },
                    }
                    # As above.
                    add_exportable_default(property_schema, field_info)
                    extensions = converter._build_comparison_extensions(
                        cls._export_metadata(field_name), output_format="json_schema"
                    )
                    property_schema.update(extensions)
                    # The element type above is "string" for a list of lists, of
                    # plain models, tuples or unions, which re-imported as List[str]
                    # and rejected the original data (#349). Write the structure
                    # instead, after refusing what both exports refuse.
                    cls._refuse_scalar_export(field_type)
                    if (
                        get_origin(element_type) is list
                        or ConfigurationHelper.is_plain_model_annotation(element_type)
                        or cls._json_tuple_items(element_type) is not None
                        or cls._json_union_schema(element_type) is not None
                    ):
                        property_schema["items"] = cls._json_type_schema(args[0])
                        # The innermost element of a nested list can still be a
                        # string that rejects some of its values.
                        leaf = element_type
                        while get_origin(leaf) is list and get_args(leaf):
                            leaf = ConfigurationHelper.strip_annotation_wrappers(
                                get_args(leaf)[0]
                            )
                        if not cls._has_json_type(leaf):
                            warn_unmapped_export(
                                leaf,
                                f"to_json_schema() field '{cls.__name__}.{field_name}'",
                                "string items",
                                effect="which re-import as strings and reject "
                                "elements the original accepts",
                            )
                        elif (
                            get_origin(element_type) is list
                            and (nested_model := first_model_in_type(element_type))
                            is not None
                        ):
                            warn_unmapped_export(
                                nested_model,
                                f"to_json_schema() field '{cls.__name__}.{field_name}'",
                                'plain objects ("type": "object")',
                                effect="so models inside the nested list rebuild as "
                                "dicts and may score differently",
                            )
                    # The same rule as a scalar field (#636): string items
                    # that reject some element values warn.
                    elif (
                        json_element_type == "string"
                        and element_type is not str
                        and not string_accepts_every_value(element_type)
                    ):
                        warn_unmapped_export(
                            element_type,
                            f"to_json_schema() field '{cls.__name__}.{field_name}'",
                            "string items",
                            effect="which re-import as strings and reject "
                            "elements the original accepts",
                        )
            else:
                # Primitive type - use converter for consistent formatting.
                # field_type is already unwrapped above, so pass whether the
                # original annotation accepts None so nullability round-trips.
                # Any union with a None arm counts: reading only `Optional[T]`
                # wrote a required `Union[str, Literal["b"], None]` as
                # `{"type": "string"}`, and the rebuilt model rejected None.
                property_schema = converter.field_to_property(
                    field_type,
                    field_info,
                    is_nullable=annotation_is_nullable(field_info.annotation),
                    where=f"to_json_schema() field '{cls.__name__}.{field_name}'",
                    metadata=cls._export_metadata(field_name),
                )

            if "default" not in property_schema:
                warn_dropped_model_default(
                    f"to_json_schema() field '{cls.__name__}.{field_name}'",
                    field_info,
                )

            schema["properties"][field_name] = property_schema

            # Add to required if field is required (Pydantic uses is_required())
            if (
                get_origin(field_type) is list
                and isinstance(property_schema, dict)
                and annotation_is_nullable(field_info.annotation)
                and field_info.is_required()
            ):
                property_schema["type"] = ["array", "null"]
            if field_info.is_required():
                schema["required"].append(field_name)

        return schema

    @staticmethod
    def _is_mapping_element(element) -> bool:
        """Whether a list element exports as a mapping from ``to_json_schema()``.

        Any mapping annotation, plus the type ``from_pydantic()`` declares a
        mapping as: ``Annotated[Any, BeforeValidator(jsonable_mapping)]``
        (``_WireDict`` in ``auto/builder.py``). It is ``Any`` so a malformed
        prediction is scored rather than rejected, which hides the mapping from
        :meth:`ConfigurationHelper.is_mapping_annotation`; its items then
        exported as ``"string"`` and the re-imported model rejected its own data.
        """
        if ConfigurationHelper.is_mapping_annotation(element):
            return True
        inner, _ = unwrap_optional(element)
        return get_origin(inner) is Annotated and any(
            isinstance(m, BeforeValidator) and m.func is jsonable_mapping
            for m in inner.__metadata__
        )

    @classmethod
    def _export_metadata(cls, field_name: str) -> Dict[str, Any]:
        """The comparison settings an export writes for a field.

        They are the ones the engine scores the field with, so the importer
        rebuilds that field. The attributes stored on the ``FieldInfo`` can
        differ: a bare annotation stores none, and a field whose annotation
        resolved after class definition stores the comparator and clip chosen
        before its type was known.
        """
        resolved = ConfigurationHelper.get_comparison_info(cls, field_name)
        return {
            "required_match": field_name in cls._required_match_fields,
            "comparator": resolved.comparator,
            "threshold": resolved.threshold,
            "weight": resolved.weight,
            "clip_under_threshold": resolved.clip_under_threshold,
        }

    @staticmethod
    def _unwrap_optional(field_type: Type) -> tuple:
        """Unwrap Optional[T] to (T, True) or return (T, False) if not Optional.

        Recognises every spelling, including ``T | None``. This is load-bearing
        for ``to_json_schema()``: the nested-model branch, the list branch and
        the nullability of a primitive property all key off it, so a spelling it
        fails to recognise falls through to the scalar path and exports as
        ``{"type": "string"}`` -- silently replacing a nested model, or a whole
        array of models, with a string.

        Args:
            field_type: Type annotation to unwrap

        Returns:
            Tuple of (unwrapped_type, is_optional)
        """
        return unwrap_optional(field_type)

    @staticmethod
    def _is_structured_model_type(field_type: Type) -> bool:
        """Check if type is a StructuredModel subclass.

        Handles Union/Optional types by unwrapping them first.

        Args:
            field_type: Type annotation to check

        Returns:
            True if field_type is a StructuredModel subclass
        """
        # Unwrap Optional/Union types
        unwrapped_type, _ = StructuredModel._unwrap_optional(field_type)

        try:
            return isinstance(unwrapped_type, type) and issubclass(
                unwrapped_type, StructuredModel
            )
        except TypeError:
            return False

    @staticmethod
    def _model_export_shape(field_type: Type) -> Optional[str]:
        """Classify an annotation the exporters cannot write by type.

        Returns ``"scalar"`` for a StructuredModel reaching a scalar exporter
        (it is written through its own ``to_json_schema()`` /
        ``to_stickler_config()``, and as a scalar would lose its whole schema),
        ``"nested_list"`` for a StructuredModel inside a nested list,
        ``"union"`` for a union with a model arm, and ``None`` otherwise.
        ``to_stickler_config()`` has no type for the last two, so both exports
        treat them alike. ``Optional`` and ``Annotated`` are stripped at every
        level.

        Pass the field's whole annotation, not a list element: a nested list
        is two list levels, and a model under one level is a list of models,
        which the list branches write and a scalar exporter cannot.
        """
        strip = ConfigurationHelper.strip_annotation_wrappers
        inner, depth = strip(field_type), 0
        while get_origin(inner) is list and get_args(inner):
            inner, depth = strip(get_args(inner)[0]), depth + 1
        if isinstance(inner, type) and issubclass(inner, StructuredModel):
            return "scalar" if depth < 2 else "nested_list"
        if union_args(inner):
            arms = [strip(arm) for arm in union_args(inner)]
            if any(
                isinstance(arm, type) and issubclass(arm, BaseModel) for arm in arms
            ):
                return "union"
        return None

    @staticmethod
    def _refuse_scalar_export(field_type: Type) -> None:
        """Raise for a StructuredModel reaching a scalar exporter.

        See :meth:`_model_export_shape`. A union with a model arm and a
        StructuredModel inside a nested list are refused by
        :meth:`_refuse_untyped_export`, which names the field.
        """
        if StructuredModel._model_export_shape(field_type) == "scalar":
            raise ValueError(
                f"Cannot export {field_type!r} as a scalar: it holds a "
                f"StructuredModel, which the exporters write through its own "
                f"to_json_schema() and to_stickler_config()."
            )

    @staticmethod
    def _refuse_untyped_export(field_type: Type, where: str) -> None:
        """Raise ``ValueError`` for a shape the exporters have no type for.

        A union with a model arm, or a StructuredModel inside a nested list,
        has no type in ``to_stickler_config()``. Written as a string (or a list
        of strings), it re-imports as a different field (#349), so both
        exporters refuse it. ``where`` names the export and the field.
        """
        shape = StructuredModel._model_export_shape(field_type)
        if shape not in ("union", "nested_list"):
            return
        what, fix = {
            "union": (
                "a union with a model arm",
                "Declare the field as a single model type",
            ),
            "nested_list": (
                "a StructuredModel inside a nested list",
                "Wrap the inner list in its own StructuredModel (a list of rows, "
                "each holding a list of models)",
            ),
        }[shape]
        raise ValueError(
            f"{where} cannot export {field_type!r}: to_stickler_config() has no "
            f"type for {what}, and to_json_schema() refuses it too so both "
            f"exports agree. {fix}, or leave it out of the exported model."
        )

    @staticmethod
    def _json_type_schema(element_type: Type) -> Dict[str, Any]:
        """The JSON Schema ``items`` for a list element that is not a model.

        A list is an array of its own element, and a mapping or plain
        ``BaseModel`` is a free-form ``{"type": "object"}``, which
        ``from_json_schema()`` reads back as ``dict``: both are scored as one
        object (``ConfigurationHelper.is_object_grade_annotation``), and the
        types of their values are not exported. Call it after
        :meth:`_refuse_scalar_export`, which rejects what this cannot write.
        """
        from .json_schema_field_converter import PYTHON_TYPE_TO_JSON_TYPE

        nullable = annotation_is_nullable(element_type)
        inner = ConfigurationHelper.strip_annotation_wrappers(element_type)
        if get_origin(inner) is list and get_args(inner):
            schema = {
                "type": "array",
                "items": StructuredModel._json_type_schema(get_args(inner)[0]),
            }
        elif ConfigurationHelper.is_mapping_annotation(
            inner
        ) or ConfigurationHelper.is_plain_model_annotation(inner):
            schema = {"type": "object"}
        elif (items := StructuredModel._json_tuple_items(inner)) is not None:
            # As pydantic writes a tuple. No `"items": false`: the drafts before
            # 2020-12 do not know `prefixItems`, and read it as an empty array.
            schema = {
                "type": "array",
                "prefixItems": items,
                "minItems": len(items),
                "maxItems": len(items),
            }
        elif (union := StructuredModel._json_union_schema(inner)) is not None:
            schema = union
            nullable = nullable or annotation_is_nullable(inner)
        else:
            schema = {"type": PYTHON_TYPE_TO_JSON_TYPE.get(inner, "string")}
            nullable = nullable or annotation_is_nullable(inner)
        return StructuredModel._json_nullable(schema) if nullable else schema

    @staticmethod
    def _json_nullable(schema: Dict[str, Any]) -> Dict[str, Any]:
        """``schema`` with ``null`` added to the types it accepts."""
        if "anyOf" in schema:
            return {**schema, "anyOf": [*schema["anyOf"], {"type": "null"}]}
        types = schema["type"]
        types = types if isinstance(types, list) else [types]
        return {**schema, "type": [*types, "null"]}

    @staticmethod
    def _json_union_schema(annotation: Type) -> Optional[Dict[str, Any]]:
        """The schema of a union, without its ``None`` arm, or None.

        None when the string fallback already accepts every value, and when an
        arm has no schema that round-trips: a type JSON Schema has no name for,
        a list that holds a model, whose own settings would be lost, or a
        tuple. A union field with no declared comparator scores a tuple value
        with ``ExactComparator``, and the rebuilt field, whose comparator is
        declared, would not.
        """
        from .json_schema_field_converter import string_accepts_every_value

        if not union_args(annotation) or string_accepts_every_value(annotation):
            return None
        schemas = []
        for arm in union_args(annotation):
            arm = unwrap_annotated(arm)
            leaf = arm
            while get_origin(leaf) is list and get_args(leaf):
                leaf = ConfigurationHelper.strip_annotation_wrappers(get_args(leaf)[0])
            if (
                ConfigurationHelper.is_plain_model_annotation(leaf)
                or ConfigurationHelper.is_tuple_annotation(leaf)
                or not StructuredModel._has_json_type(leaf)
            ):
                return None
            schema = StructuredModel._json_type_schema(arm)
            if schema not in schemas:
                schemas.append(schema)
        if all(isinstance(schema["type"], str) for schema in schemas) and all(
            len(schema) == 1 and schema["type"] != "object" for schema in schemas
        ):
            types = [schema["type"] for schema in schemas]
            return {"type": types if len(types) > 1 else types[0]}
        return {"anyOf": schemas}

    @staticmethod
    def _json_tuple_items(annotation: Type) -> Optional[List[Dict[str, Any]]]:
        """The ``prefixItems`` of a fixed-length tuple, else None.

        None too when an element has no JSON type: written as a string, it
        would make the whole tuple reject the original's values. A tuple of
        any length (``Tuple[int, ...]``) is None because JSON Schema has only
        the array for it, which re-imports as a list and scores as one, element
        by element rather than as one value. A model in a tuple is a free-form
        object: the tuple is compared whole, so the model's own comparison
        settings are not read.
        """
        args = get_args(annotation)
        if (
            not ConfigurationHelper.is_tuple_annotation(annotation)
            or not args
            or Ellipsis in args
        ):
            return None
        items = []
        for arg in args:
            element = ConfigurationHelper.strip_annotation_wrappers(arg)
            if isinstance(element, type) and issubclass(element, StructuredModel):
                nullable = annotation_is_nullable(arg)
                items.append({"type": ["object", "null"] if nullable else "object"})
            elif StructuredModel._has_json_type(element):
                items.append(StructuredModel._json_type_schema(arg))
            else:
                return None
        return items

    @staticmethod
    def _has_json_type(element: Type) -> bool:
        """Whether :meth:`_json_type_schema` writes a type that accepts every
        value of ``element``, an annotation with its wrappers stripped."""
        from .json_schema_field_converter import (
            PYTHON_TYPE_TO_JSON_TYPE,
            string_accepts_every_value,
        )

        while get_origin(element) is list and get_args(element):
            element = ConfigurationHelper.strip_annotation_wrappers(
                get_args(element)[0]
            )
        return (
            element in PYTHON_TYPE_TO_JSON_TYPE
            or ConfigurationHelper.is_mapping_annotation(element)
            or ConfigurationHelper.is_plain_model_annotation(element)
            or StructuredModel._json_tuple_items(element) is not None
            or StructuredModel._json_union_schema(element) is not None
            or string_accepts_every_value(element)
        )

    @staticmethod
    def _scalar_union_config_type(
        annotation: Type, nullable: bool = False
    ) -> Optional[str]:
        """Name a union of built-in scalars for the existing config resolver.

        Leave other unions to the generic fallback rather than silently
        replacing an unrepresentable arm with a string. `nullable`
        carries an `Optional` the caller already stripped, such as the outer
        one in `Optional[Annotated[Union[int, str], ...]]`.
        """
        arms = union_args(annotation)
        if not arms:
            return None
        names = []
        for arm in arms:
            arm = unwrap_annotated(arm)
            if arm not in (str, int, float, bool, bytes):
                return None
            names.append(arm.__name__)
        name = f"Union[{', '.join(names)}]"
        if nullable or annotation_is_nullable(annotation):
            name = f"Optional[{name}]"
        return name

    @classmethod
    def to_stickler_config(cls) -> Dict[str, Any]:
        """Export model as custom Stickler JSON configuration.

        Creates a configuration dict compatible with model_from_json() for
        round-trip serialization. Extracts comparison metadata and formats
        them in the custom Stickler configuration format.

        Returns:
            Stickler config dict with model_name and fields

        Raises:
            ValueError: For a field that is a union with a model arm, or a
                StructuredModel inside a nested list, which
                to_stickler_config() has no type for, so both exports refuse
                it. The message names the model and the field.

        Example:
            >>> class Product(StructuredModel):
            ...     name: str = ComparableField(threshold=0.8, weight=2.0)
            ...     price: float = ComparableField(threshold=0.95)
            >>> config = Product.to_stickler_config()
            >>> ReconstructedProduct = StructuredModel.model_from_json(config)
            >>> # ReconstructedProduct has identical comparison behavior
        """
        from .json_schema_field_converter import (
            JsonSchemaFieldConverter,
            add_exportable_default,
            first_model_in_type,
            needs_optional_config_type,
            warn_dropped_model_default,
            warn_unmapped_export,
        )
        from .type_resolver import resolve_type_string

        # schema/field_path unused for export operations - only needed for import
        converter = JsonSchemaFieldConverter(schema={}, field_path="")

        config = {"model_name": cls.__name__, "fields": {}}

        # Add match_threshold if available (check both attribute names for compatibility)
        threshold = getattr(cls, "match_threshold", None)
        if threshold is None:
            threshold = getattr(cls, "_match_threshold", None)
        if threshold is not None:
            config["match_threshold"] = threshold

        for field_name, field_info in cls.model_fields.items():
            # Skip extra_fields to avoid circular serialization issues
            if field_name == "extra_fields":
                continue

            field_type = field_info.annotation

            # Validate field has type annotation
            if field_type is None:
                # Defensive: unreachable through normal Pydantic model construction
                raise ValueError(f"Field '{field_name}' has no type annotation")

            # Unwrap Optional and Annotated before type checking, as in
            # to_json_schema().
            field_type = ConfigurationHelper.strip_annotation_wrappers(field_type)

            # As in to_json_schema().
            cls._refuse_untyped_export(
                field_info.annotation,
                f"to_stickler_config() field '{cls.__name__}.{field_name}'",
            )
            # Check if nested StructuredModel - use "structured_model" type
            if cls._is_structured_model_type(field_type):
                nested_config = field_type.to_stickler_config()
                field_config = {
                    "type": (
                        "optional_structured_model"
                        if annotation_is_nullable(field_info.annotation)
                        else "structured_model"
                    ),
                    "fields": nested_config["fields"],
                }
                if field_info.is_required():
                    field_config["required"] = True
                if nested_config.get("model_name"):
                    field_config["model_name"] = nested_config["model_name"]
                if nested_config.get("match_threshold") is not None:
                    field_config["match_threshold"] = nested_config["match_threshold"]
                metadata = cls._export_metadata(field_name)
                metadata.pop("comparator", None)
                extensions = converter._build_comparison_extensions(
                    metadata, output_format="stickler_config"
                )
                field_config.update(extensions)
            elif get_origin(field_type) is list:
                # Handle List[StructuredModel] or List[primitive]
                args = get_args(field_type)
                if not args:
                    # Defensive: unreachable through normal Pydantic model construction
                    raise ValueError(
                        f"Field '{field_name}' has unparameterized list type. "
                        f"Use List[str], List[int], etc."
                    )
                # Unwrap an optional element for the same reason as
                # to_json_schema()'s list branch: the predicate below unwraps, so
                # `List[Optional[Model]]` reached `to_stickler_config()` on the
                # wrapper. The primitive branch below also reads
                # `element_type.__name__`, which a union does not have. Annotated
                # is stripped too, so `List[Annotated[Card, "m"]]` is a list of
                # models.
                element_is_nullable = annotation_is_nullable(args[0])
                element_type = ConfigurationHelper.strip_annotation_wrappers(args[0])

                if cls._is_structured_model_type(element_type):
                    nested_config = element_type.to_stickler_config()
                    field_config = {
                        "type": "list_structured_model",
                        "fields": nested_config["fields"],
                    }
                    if nested_config.get("model_name"):
                        field_config["model_name"] = nested_config["model_name"]
                    if nested_config.get("match_threshold") is not None:
                        field_config["match_threshold"] = nested_config[
                            "match_threshold"
                        ]
                    # `required`, as field_to_stickler_config writes it:
                    # model_from_json() reads a missing one as False, so a
                    # required List[Model] rebuilt as optional.
                    field_config["required"] = field_info.is_required()
                    if (
                        annotation_is_nullable(field_info.annotation)
                        and field_info.is_required()
                    ):
                        warn_unmapped_export(
                            field_info.annotation,
                            f"to_stickler_config() field "
                            f"'{cls.__name__}.{field_name}'",
                            '"list_structured_model"',
                            effect="which rejects None when rebuilt",
                        )
                    # A literal `[]` is written, as field_to_stickler_config
                    # writes one: omitted, model_from_json() reads the missing
                    # default as None and widens the field to Optional, so a
                    # `List[Model]` turned nullable after a second round trip.
                    # A non-empty literal holds model instances, which are not
                    # JSON, so it is still not exported.
                    literal = field_info.default
                    add_exportable_default(
                        field_config,
                        field_info,
                        include_literal=isinstance(literal, list) and not literal,
                        stickler_config=True,
                    )
                    metadata = cls._export_metadata(field_name)
                    metadata.pop("comparator", None)
                    extensions = converter._build_comparison_extensions(
                        metadata, output_format="stickler_config"
                    )
                    field_config.update(extensions)
                    # Pairing reads `match_threshold`, never this threshold, so
                    # one out of range is left out rather than written for
                    # `model_from_json()` to refuse. Only a comparator can put
                    # one here: `ComparableField(threshold=85)` raises.
                    if not is_valid_threshold(field_config.get("threshold", 0.5)):
                        del field_config["threshold"]
                else:
                    # Primitive list - pass element type, then fix up type string.
                    # The whole field is checked first, since the converter
                    # sees only the element.
                    cls._refuse_scalar_export(field_type)
                    field_config = converter.field_to_stickler_config(
                        element_type,
                        field_info,
                        where=None,
                        metadata=cls._export_metadata(field_name),
                    )
                    if ConfigurationHelper.is_mapping_annotation(element_type):
                        # Every mapping element is written `Dict`, the spelling
                        # `model_from_json()` reads. `__name__` wrote
                        # `List[Mapping]` or `List[Counter]`, which it refused.
                        # An optional element keeps its nullability, as
                        # to_json_schema() does, or None elements are rejected.
                        field_config["type"] = (
                            "List[Optional[Dict]]"
                            if element_is_nullable
                            else "List[Dict]"
                        )
                    elif ConfigurationHelper.is_tuple_annotation(element_type):
                        # Named as the singular field is, so the rebuilt list
                        # keeps the element's length and types.
                        tuple_type = field_config["type"]
                        field_config["type"] = (
                            f"List[Optional[{tuple_type}]]"
                            if element_is_nullable
                            else f"List[{tuple_type}]"
                        )
                    elif union_type := cls._scalar_union_config_type(
                        element_type, nullable=element_is_nullable
                    ):
                        # __name__ loses all union arms (or is absent for |).
                        # The importer already accepts parameterized unions.
                        field_config["type"] = f"List[{union_type}]"
                    else:
                        # A plain model's class name is not a type
                        # model_from_json() knows; it is written as `dict`, as
                        # the singular field is.
                        element_name = (
                            "dict"
                            if ConfigurationHelper.is_plain_model_annotation(
                                element_type
                            )
                            # `A | B` has no __name__; write `Union`, as
                            # `List[Union[A, B]]` is written.
                            else getattr(element_type, "__name__", None)
                            or (
                                "Union"
                                if union_args(element_type)
                                else str(element_type)
                            )
                        )
                        field_config["type"] = (
                            f"List[Optional[{element_name}]]"
                            if element_is_nullable and element_name != "Union"
                            else f"List[{element_name}]"
                        )
                    if needs_optional_config_type(field_info):
                        field_config["type"] = f"Optional[{field_config['type']}]"
                    # An element written by its class name, such as
                    # `List[Decimal]`, is a type model_from_json() cannot read
                    # (#636).
                    try:
                        resolve_type_string(field_config["type"])
                    except ValueError:
                        warn_unmapped_export(
                            element_type,
                            f"to_stickler_config() field "
                            f"'{cls.__name__}.{field_name}'",
                            f'"{field_config["type"]}"',
                            effect="which model_from_json() cannot read",
                        )
                    else:
                        if (
                            get_origin(element_type) is list
                            and (nested_model := first_model_in_type(element_type))
                            is not None
                        ):
                            warn_unmapped_export(
                                nested_model,
                                f"to_stickler_config() field "
                                f"'{cls.__name__}.{field_name}'",
                                f'"{field_config["type"]}"',
                                effect="so models inside the nested list rebuild as "
                                "dicts and may score differently",
                            )
            else:
                # Primitive type - use converter for consistent formatting
                field_config = converter.field_to_stickler_config(
                    field_type,
                    field_info,
                    where=f"to_stickler_config() field '{cls.__name__}.{field_name}'",
                    metadata=cls._export_metadata(field_name),
                )

            if "default" not in field_config:
                warn_dropped_model_default(
                    f"to_stickler_config() field '{cls.__name__}.{field_name}'",
                    field_info,
                )

            config["fields"][field_name] = field_config

        return config
