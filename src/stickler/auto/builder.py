"""Build a comparable ``StructuredModel`` from a vanilla pydantic class.

:func:`structured_model_for` is the bridge between a user's plain
``pydantic.BaseModel`` and stickler's comparison engine. It walks the live
``cls.model_fields``, asks :mod:`.inference` for a comparison spec per primitive
field, recurses into nested ``BaseModel`` / ``List[BaseModel]`` fields, and
delegates the actual class creation to the existing
``ModelFactory.create_model_from_fields``.

Why walk ``model_fields`` instead of ``model_json_schema()``? The JSON-schema
path is lossy: it does not support general multi-type unions, enums degrade to
bare strings, and ``datetime`` loses its type. The live annotations keep every
signal inference needs.

Wire form: fields whose JSON form is not a scalar (tuple, set, Any, multi-arm
unions, unparameterized containers, Decimal) are declared with a shadow type
that canonicalizes the value to a deterministic string (``to_jsonable_python``
then ``json.dumps`` with sorted keys), so "compared as their JSON string form"
is actually true rather than a validation error. Both ``model_dump()`` (native
``date``/``Decimal``/``set`` objects) and ``model_dump(mode="json")`` normalize
identically.

``dict`` is the exception: it stays a mapping, normalized key-and-value-wise by
``jsonable_mapping`` rather than stringified, because ANLS* scores it
structurally and cannot do that with a JSON blob. The normalization still runs,
so both dump modes agree for a ``Dict[date, X]``.

Results are cached in a ``WeakKeyDictionary`` keyed on
``(cls, weight_hints, match_threshold, leave_out_excluded)`` so repeated ``evaluate`` calls in a loop are cheap without pinning user classes in memory.
``match_threshold`` is keyed as the ``float`` it is converted to, so equal values share an entry.
"""

from __future__ import annotations

import contextlib
import datetime
import decimal
import enum
import weakref
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    Type,
    get_args,
    get_origin,
)

from pydantic import BaseModel, BeforeValidator, RootModel
from pydantic.fields import FieldInfo

from ..comparators.structured import StructuredModelComparator
from ..structured_object_evaluator.models.comparable_field import ComparableField
from ..structured_object_evaluator.models.comparator_registry import (
    create_comparator,
)
from ..structured_object_evaluator.models.model_factory import ModelFactory
from ..structured_object_evaluator.models.structured_model import StructuredModel
from ..structured_object_evaluator.models.threshold_helper import threshold_from_a_bool
from ..structured_object_evaluator.models.threshold_rule import as_threshold
from ..utils.canonical import (
    canonicalize_json,
    canonicalize_json_sorted,
    jsonable_mapping,
)
from ..utils.optional_annotation import union_args, unwrap_aliases_and_annotated
from .inference import (
    InferredSpec,
    _is_literal,
    _is_mapping,
    infer_field_config,
    unwrap_optional,
)

# Cache of built shadow classes. Keyed by the source pydantic class (weak) ->
# {cache_key: shadow_class}. Weak keys let user classes be garbage-collected.
_CACHE: "weakref.WeakKeyDictionary[type, Dict[Any, Type[StructuredModel]]]" = (
    weakref.WeakKeyDictionary()
)

# StructuredModel reserves this field name for its own extra-field capture;
# a user field with the same name would be silently dropped from scoring.
_RESERVED_FIELD_NAMES = frozenset({"extra_fields"})


class _SourceRef:
    """A weak reference to a class that, unlike ``weakref.ref``, can be pickled.

    cloudpickle, which joblib uses, copies a generated class with its attributes.
    """

    def __init__(self, cls: Optional[type]):
        self._ref = None if cls is None else weakref.ref(cls)

    def __call__(self) -> Optional[type]:
        return None if self._ref is None else self._ref()

    def __reduce__(self):
        return _SourceRef, (self(),)


def structured_model_for(
    cls: Type[BaseModel],
    *,
    weight_hints: bool = False,
    match_threshold: float = 0.7,
    leave_out_excluded: bool = False,
) -> Type[StructuredModel]:
    """Return a ``StructuredModel`` subclass mirroring ``cls`` with inferred config.

    Args:
        cls: A pydantic ``BaseModel`` subclass (e.g. a Strands ``response_model``).
            A ``RootModel`` is refused: here, and at any nested model or
            ``List[BaseModel]`` element this builder mirrors. Its value has no
            field name to score it under.
        weight_hints: Enable name-token weight heuristics (default off).
        match_threshold: Overall match threshold for the generated model.
        leave_out_excluded: Do not mirror a plain model's ``Field(exclude=True)``,
            at any depth. ``evaluate()`` and ``eval_for()`` set this, because they
            read a dump that lacks the field. ``from_pydantic()`` does not: its
            caller supplies the data, which may hold the field.

    Returns:
        A cached ``StructuredModel`` subclass whose fields carry inferred
        comparators, ready for ``compare_with``.
    """
    if not (isinstance(cls, type) and issubclass(cls, BaseModel)):
        raise TypeError(
            f"structured_model_for expects a pydantic BaseModel subclass, got {cls!r}"
        )
    from_a_bool = isinstance(match_threshold, bool)
    match_threshold = _runtime_match_threshold(match_threshold)

    key = _cache_key(weight_hints, match_threshold, leave_out_excluded)
    per_class = _CACHE.get(cls)
    if per_class is not None and key in per_class:
        return per_class[key]

    with threshold_from_a_bool() if from_a_bool else contextlib.nullcontext():
        shadow = _build(
            cls,
            weight_hints=weight_hints,
            match_threshold=match_threshold,
            leave_out_excluded=leave_out_excluded,
            _building=set(),
        )

    if shadow is not cls:
        # Weak, because ``_CACHE`` drops a class nothing else holds.
        shadow._source_ref = _SourceRef(cls)
    _CACHE.setdefault(cls, {})[key] = shadow
    return shadow


def specs_for(
    cls: Type[BaseModel],
    *,
    weight_hints: bool = False,
    match_threshold: float = 0.7,
    _check_buildable: bool = True,
) -> Dict[str, InferredSpec]:
    """Return the inferred spec per field (for ``.explain()``), keyed by
    dotted path.

    Nested ``BaseModel`` / ``List[BaseModel]`` fields appear twice: once as a
    structural row (recursive / Hungarian handling) and once per sub-field
    under a dotted path (``lines.sku``), so every comparator decision at every
    depth is auditable. Primitive-list fields report the spec of the ELEMENT
    type, matching what the builder actually installs.

    Raises the same ``TypeError`` as :func:`structured_model_for` for any class
    it refuses, such as a ``RootModel``: specs for a model that cannot be built
    would describe paths that are never scored. A ``StructuredModel`` is used
    as configured and never built, so it is not checked.

    ``_check_buildable=False`` skips that check, for ``EvalSpec.explain()``: a
    spec either holds the shadow the builder already built, so the check
    cannot fail, or a hand-written ``eval_model``, which the builder's verdict
    on ``cls`` does not bear on.
    """
    if _check_buildable and not (
        isinstance(cls, type) and issubclass(cls, StructuredModel)
    ):
        # Cached, so this is free when the builder already ran (#423).
        structured_model_for(
            cls,
            weight_hints=weight_hints,
            match_threshold=match_threshold,
            leave_out_excluded=True,
        )
    result: Dict[str, InferredSpec] = {}
    _collect_specs(
        cls,
        "",
        weight_hints,
        match_threshold,
        result,
        set(),
    )
    return result


def _inferred_provenance(cls: Type[BaseModel], name: str) -> tuple:
    """The inference trail for a field, or empty if the author configured it.

    ``field_converter`` and ``json_schema_importer`` record this on the
    ``json_schema_extra`` callable when they fill in a parameter the config did
    not name, so a field that was inferred can say so instead of being reported
    as explicitly configured.
    """
    extra = cls.model_fields[name].json_schema_extra
    return tuple(getattr(extra, "_inferred_provenance", ()))


def _collect_specs(
    cls: Type[BaseModel],
    prefix: str,
    weight_hints: bool,
    match_threshold: float,
    result: Dict[str, InferredSpec],
    _visiting: set,
) -> None:
    if cls in _visiting:
        return
    _visiting.add(cls)
    try:
        is_structured = isinstance(cls, type) and issubclass(cls, StructuredModel)
        for name, field_info in cls.model_fields.items():
            if name in _RESERVED_FIELD_NAMES:
                continue
            if not is_structured and field_info.exclude:
                continue
            path = f"{prefix}{name}"
            annotation, _ = unwrap_optional(field_info.annotation)
            kind = _field_kind(annotation)
            if is_structured:
                info = cls._get_comparison_info(name)
                comp_name = type(info.comparator).__name__
                # A config-driven field whose parameters were inferred carries the
                # reasoning that produced them. Reporting every such field as
                # "explicit" claimed the author chose values they never wrote,
                # which is the surface half of #210: a model that looks configured
                # and is not.
                inferred_trail = _inferred_provenance(cls, name)
                provenance = (
                    list(inferred_trail)
                    if inferred_trail
                    else ["explicit: configured on the StructuredModel class"]
                )
                # The bare name would claim a score that a pair of tuples, or of
                # sets, never gets (#718).
                if info.per_value_exact:
                    provenance.append(
                        "value:tuple|set -> ExactComparator per value "
                        "(two tuples, or two sets, are compared exactly)"
                    )
                result[path] = InferredSpec(
                    comparator_name=comp_name,
                    threshold=info.threshold,
                    weight=info.weight,
                    clip_under_threshold=info.clip_under_threshold,
                    required_match=name in cls._required_match_fields,
                    provenance=provenance,
                )
                if kind == "model":
                    _collect_specs(
                        annotation,
                        f"{path}.",
                        weight_hints,
                        match_threshold,
                        result,
                        _visiting,
                    )
                elif kind == "model_list":
                    element, _ = unwrap_optional(_list_element(annotation))
                    _collect_specs(
                        element,
                        f"{path}.",
                        weight_hints,
                        match_threshold,
                        result,
                        _visiting,
                    )
            elif kind == "model":
                result[path] = InferredSpec(
                    comparator_name="StructuredModelComparator",
                    threshold=match_threshold,
                    clip_under_threshold=False,
                    provenance=["type:nested BaseModel -> recursive comparison"],
                )
                _collect_specs(
                    annotation,
                    f"{path}.",
                    weight_hints,
                    match_threshold,
                    result,
                    _visiting,
                )
            elif kind == "model_list":
                result[path] = InferredSpec(
                    comparator_name="Hungarian (per-element StructuredModel)",
                    threshold=match_threshold,
                    provenance=["type:List[BaseModel] -> Hungarian object matching"],
                )
                element, _ = unwrap_optional(_list_element(annotation))
                _collect_specs(
                    element,
                    f"{path}.",
                    weight_hints,
                    match_threshold,
                    result,
                    _visiting,
                )
            elif kind == "primitive_list":
                # Report the element spec (the same one _field_definition
                # installs) so the audit trail matches the built model.
                element, _ = unwrap_optional(_list_element(annotation))
                spec = _primitive_spec(name, element, weight_hints, match_threshold)
                spec.provenance.insert(0, "list: spec applies to each element")
                result[path] = spec
            else:
                result[path] = infer_field_config(
                    name,
                    field_info,
                    weight_hints=weight_hints,
                    match_threshold=match_threshold,
                )
    finally:
        _visiting.discard(cls)


# --- internals --------------------------------------------------------------


def _runtime_match_threshold(match_threshold: Any) -> float:
    """The ``match_threshold`` given at evaluation time, checked and as a ``float``.

    ``evaluate()``, ``eval_for()`` and ``from_pydantic()`` reach this for a plain
    pydantic model. The shared threshold rule (``threshold_rule``) covers the
    class, config and schema paths only, so this keeps the older check and its
    message. Without it, the shadow classes built below would apply the shared
    rule to the runtime value, under the name of a generated class the caller
    never wrote.

    It accepts what that rule accepts, converted as class and field thresholds
    are (``as_threshold``): an ``int`` or ``float``, a ``Decimal``, a
    ``Fraction``, a numpy number or a 0-d numpy array, from 0.0 to 1.0. The
    older check took only ``int`` and ``float``, so another type raised on a
    class's first call and scored on a later one with an equal value, which
    hit the cache. A string, a numpy boolean, NaN, infinity or a number out of
    range raises. A Python ``bool`` is let through as 1.0 or 0.0, as before,
    and ``structured_model_for`` builds under ``threshold_from_a_bool`` so
    ``False`` does not warn that the threshold is 0.0.

    Always a ``float``, so equal values share one cache entry and build alike.
    """
    if isinstance(match_threshold, bool):
        return float(match_threshold)
    number = as_threshold(match_threshold)
    if number is None:
        raise ValueError(
            "match_threshold must be a number between 0.0 and 1.0, "
            f"got: {match_threshold}"
        )
    return float(number)


def _build(
    cls: Type[BaseModel],
    *,
    weight_hints: bool,
    match_threshold: float,
    leave_out_excluded: bool,
    _building: set,
    _path: str = "",
) -> Type[StructuredModel]:
    """Recursively assemble the shadow class for ``cls``.

    Recursive model graphs (self-referential or mutually recursive) cannot be
    mirrored as shadow classes: the shadow for ``cls`` would need itself as a
    field type before it exists. Rather than overflow the stack, raise a clear
    error naming the cycle.

    ``_path`` is where ``cls`` sits: empty when it is the class the caller
    passed, otherwise the dotted field path that reached it (``Holder.pt``,
    ``Holder.items[]``). It names the offending field in a refusal.
    """
    # A RootModel holds one unnamed value, so there are no fields to mirror and
    # no keys for the shadow to read: the worst case scored 1.0 for two values
    # differing in every field. Refused here rather than at the public entry
    # point, so one check covers the class passed in and every model reached
    # from it (#366).
    if issubclass(cls, RootModel):
        where = f" at {_path}" if _path else ""
        raise TypeError(
            f"evaluate() cannot mirror {cls.__name__}{where}: a RootModel holds "
            "one unnamed value, so there is no field name to score it under. "
            "Declare the root value as a named field on a BaseModel instead."
        )

    if cls in _building:
        raise TypeError(
            f"evaluate() does not support recursive models: {cls.__name__} "
            "refers back to itself (directly or via another model). "
            "Evaluate the non-recursive parts, or define a StructuredModel "
            "subclass for this shape explicitly."
        )
    _building.add(cls)
    try:
        field_definitions: Dict[str, Tuple[Any, Any]] = {}

        for name, field_info in cls.model_fields.items():
            # The author keeps it out of the model's output, so it is not graded
            # and its value does not reach a report.
            if leave_out_excluded and field_info.exclude:
                continue
            if name in _RESERVED_FIELD_NAMES:
                raise TypeError(
                    f"evaluate() cannot mirror field {cls.__name__}.{name}: "
                    f"'{name}' is reserved by stickler's comparison engine. "
                    "Rename the field (e.g. with a pydantic alias) to evaluate "
                    "this model."
                )
            field_definitions[name] = _field_definition(
                name,
                field_info,
                weight_hints=weight_hints,
                leave_out_excluded=leave_out_excluded,
                match_threshold=match_threshold,
                _building=_building,
                # The class name anchors the path, so a refusal one level down
                # reads `Holder.pt` rather than a bare `pt`. It goes deeper than
                # the refusals above, which name only the class they are raised
                # for: a nested reserved name reads `Inner.extra_fields`.
                _path=f"{_path}.{name}" if _path else f"{cls.__name__}.{name}",
            )

        # A nested model whose fields are all excluded still says whether it is
        # present, so only the class the caller passed needs a field.
        if not field_definitions and not (_path and cls.model_fields):
            outside = " outside Field(exclude=True)" if cls.model_fields else ""
            raise TypeError(
                f"evaluate() needs at least one field to score; "
                f"{cls.__name__} defines none{outside}."
            )

        model_name = _valid_identifier(f"{cls.__name__}Eval")
        if not field_definitions:
            return type(
                model_name,
                (StructuredModel,),
                {"__module__": __name__, "match_threshold": match_threshold},
            )
        shadow = ModelFactory.create_model_from_fields(
            model_name=model_name,
            field_definitions=field_definitions,
            match_threshold=match_threshold,
            base_class=StructuredModel,
        )
        return shadow
    finally:
        _building.discard(cls)


def _field_definition(
    name: str,
    field_info: FieldInfo,
    *,
    weight_hints: bool,
    leave_out_excluded: bool,
    match_threshold: float,
    _building: set,
    _path: str = "",
) -> Tuple[Any, Any]:
    """Produce a ``(type, Field)`` tuple for one field.

    ``_path`` is this field's own dotted path, forwarded to any model reached
    through it so a refusal can name the field rather than only the class.

    Nullability of the shadow field, and of a list's elements, comes from the
    SOURCE annotation (``Optional[X]`` / ``X | None`` / ``Any`` / ``object``),
    not from required-ness: a required ``Optional[str]`` must still accept
    None, and a non-required plain ``str`` gets a None default only because the
    shadow model needs a placeholder for an omitted value.
    """
    annotation, was_optional = unwrap_optional(field_info.annotation)
    kind = _field_kind(annotation)
    # An omitted optional field materializes as None after model_dump, so the
    # shadow must accept None whenever the source annotation does OR the field
    # can be absent.
    required = field_info.is_required() and not (
        leave_out_excluded and _has_exclude_if(field_info)
    )
    nullable = was_optional or not required or _accepts_anything(annotation)

    if kind == "model":
        child = _shadow_for(
            annotation,
            weight_hints=weight_hints,
            match_threshold=match_threshold,
            leave_out_excluded=leave_out_excluded,
            _building=_building,
            _path=_path,
        )
        # A single nested model may carry an explicit StructuredModelComparator
        # (unlike List[StructuredModel], which __init_subclass__ forbids).
        # clip_under_threshold=False so a mostly-right nested object gets
        # partial credit, consistent with how the same object scores as a
        # one-element List[Model] via Hungarian matching.
        return (
            Optional[child],
            ComparableField(
                comparator=StructuredModelComparator(),
                threshold=match_threshold,
                clip_under_threshold=False,
                weight=1.0,
                default=None,
            ),
        )

    if kind == "model_list":
        element, element_optional = unwrap_optional(_list_element(annotation))
        child = _shadow_for(
            element,
            weight_hints=weight_hints,
            match_threshold=match_threshold,
            leave_out_excluded=leave_out_excluded,
            _building=_building,
            # `[]` marks the element rather than the field: the two reach the
            # builder through different branches, so a refusal should say which.
            _path=f"{_path}[]",
        )
        element_type = Optional[child] if element_optional else child
        list_type = List[element_type]
        # List[StructuredModel] must use default threshold/comparator; Hungarian
        # matching uses each element's match_threshold. Weight-only is allowed.
        return (
            Optional[list_type] if nullable else list_type,
            ComparableField(weight=1.0, default=None),
        )

    if kind == "primitive_list":
        element, element_optional = unwrap_optional(_list_element(annotation))
        spec = _primitive_spec(name, element, weight_hints, match_threshold)
        wire = _scalar_wire_type(element)
        element_nullable = element_optional or _accepts_anything(element)
        element_type = Optional[wire] if element_nullable else wire
        list_type = List[element_type]
        return (
            Optional[list_type] if nullable else list_type,
            _comparable_from_spec(spec, default=None),
        )

    # Primitive scalar.
    spec = infer_field_config(
        name,
        field_info,
        weight_hints=weight_hints,
        match_threshold=match_threshold,
    )
    wire = _scalar_wire_type(annotation)
    default = ... if required else None
    return (
        Optional[wire] if nullable else wire,
        _comparable_from_spec(spec, default=default),
    )


def _shadow_for(
    annotation: Any,
    *,
    weight_hints: bool,
    match_threshold: float,
    leave_out_excluded: bool,
    _building: set,
    _path: str = "",
) -> Type[StructuredModel]:
    """Shadow class for a nested model annotation.

    A field typed as a ``StructuredModel`` subclass already carries its own
    comparators; use it directly instead of re-inferring (which would discard
    the user's explicit configuration). Such a class returns before ``_build``
    runs, so the refusals in ``_build`` do not reach inside one.
    """
    if isinstance(annotation, type) and issubclass(annotation, StructuredModel):
        return annotation
    return _build(
        annotation,
        weight_hints=weight_hints,
        match_threshold=match_threshold,
        leave_out_excluded=leave_out_excluded,
        _building=_building,
        _path=_path,
    )


def _primitive_spec(
    name: str,
    element: Any,
    weight_hints: bool,
    match_threshold: Optional[float] = None,
) -> InferredSpec:
    """Infer a spec for the *element* type of a primitive list."""
    dummy = FieldInfo(annotation=element)
    return infer_field_config(
        name,
        dummy,
        weight_hints=weight_hints,
        match_threshold=match_threshold,
    )


def _comparable_from_spec(spec: InferredSpec, *, default: Any):
    return ComparableField(
        comparator=create_comparator(spec.comparator_name, spec.comparator_config),
        threshold=spec.threshold,
        weight=spec.weight,
        clip_under_threshold=spec.clip_under_threshold,
        default=default,
    )


def _field_kind(annotation: Any) -> str:
    """Classify a (already-optional-unwrapped) annotation."""
    annotation, _ = unwrap_optional(annotation)
    if _is_model(annotation):
        return "model"
    origin = get_origin(annotation)
    if origin in (list, List):
        args = get_args(annotation)
        if not args:
            # Unparameterized List: elements have unknown type; treat as a
            # list of exotic scalars (canonicalized JSON strings).
            return "primitive_list"
        element, _ = unwrap_optional(args[0])
        if _is_model(element):
            return "model_list"
        return "primitive_list"
    return "primitive"


def mirrored_model(annotation: Any) -> Optional[Type[BaseModel]]:
    """The model class the shadow types a field with, itself or per list element."""
    annotation, _ = unwrap_optional(annotation)
    kind = _field_kind(annotation)
    if kind == "model_list":
        annotation, _ = unwrap_optional(_list_element(annotation))
    return annotation if kind in ("model", "model_list") else None


def is_left_out(field_info: FieldInfo, value: Any) -> bool:
    """Whether pydantic leaves this value of a plain model's field out of a dump."""
    if field_info.exclude:
        return True
    return _has_exclude_if(field_info) and bool(field_info.exclude_if(value))


def _has_exclude_if(field_info: FieldInfo) -> bool:
    """Whether a value can be left out of the dump. pydantic 2.12 added this."""
    return getattr(field_info, "exclude_if", None) is not None


def _list_element(annotation: Any) -> Any:
    """Element annotation of a list type; Any when unparameterized."""
    args = get_args(annotation)
    return args[0] if args else Any


def _accepts_anything(annotation: Any) -> bool:
    """Whether the annotation is, or is a union with, ``Any`` or ``object``.

    Both admit ``None`` without naming it.
    """
    annotation = unwrap_aliases_and_annotated(annotation)
    arms = union_args(annotation) or (annotation,)
    return any(arm is Any or arm is object for arm in arms)


def _is_model(annotation: Any) -> bool:
    return isinstance(annotation, type) and issubclass(annotation, BaseModel)


def _stringify_numeric(value: Any) -> Any:
    """Normalize numeric scalars (Decimal, int, float) to their string form.

    Decimal fields arrive as native ``Decimal`` from plain ``model_dump()``
    and as strings from ``mode="json"``; NumericComparator parses either, the
    shadow field just needs one declared type.
    """
    if isinstance(value, (int, float, decimal.Decimal)) and not isinstance(value, bool):
        return str(value)
    return value


def _isoformat_dates(value: Any) -> Any:
    """Convert native date/datetime to ISO strings (strings pass through).

    Lets shadow models accept both wire forms: ``model_dump(mode="json")``
    (already ISO strings) and plain ``model_dump()`` (native date objects).
    """
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    return value


# Shadow types for fields whose JSON wire form is not a scalar.
_WireJson = Annotated[str, BeforeValidator(canonicalize_json)]
_WireJsonSorted = Annotated[str, BeforeValidator(canonicalize_json_sorted)]
#: A dict kept as a dict, with keys and values in JSON form so both
#: model_dump modes agree. See jsonable_mapping.
#:
#: Annotated ``Any`` rather than ``Dict[Any, Any]`` on purpose. A prediction
#: whose schema said "object" may arrive holding a list or a string, and
#: rejecting that at validation time would abort the whole evaluation instead
#: of scoring the document. Left as-is, the dispatcher sees dict-vs-list, finds
#: no matching branch, and classifies it as a false discovery -- which is the
#: right answer for a shape mismatch.
_WireDict = Annotated[Any, BeforeValidator(jsonable_mapping)]
_WireDate = Annotated[str, BeforeValidator(_isoformat_dates)]
_WireNumeric = Annotated[str, BeforeValidator(_stringify_numeric)]


def _scalar_wire_type(annotation: Any) -> Any:
    """The type the shadow field should declare.

    Instances are normalized via ``model_dump(mode="json")`` before comparison,
    so enums/dates arrive in their JSON form. String-form sources declare
    ``str``; enum/Literal members may be non-str (IntEnum, Literal[1, 2]), so
    they canonicalize through ``_WireJson``. Types with no scalar JSON form
    (dict, tuple, set, Any, multi-arm unions) canonicalize to a deterministic
    JSON string so they are genuinely "compared as their JSON string form".
    """
    annotation, _ = unwrap_optional(annotation)

    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        # model_dump emits the member VALUE, which is int for IntEnum.
        return _WireJson
    if _is_literal(annotation):
        return _WireJson
    if isinstance(annotation, type) and issubclass(annotation, datetime.date):
        # Accept both native date objects and ISO strings, so instances
        # validate regardless of how they were dumped.
        return _WireDate
    if annotation is decimal.Decimal:
        # Native Decimal (plain dump) or string (json dump); NumericComparator
        # parses the string form either way.
        return _WireNumeric
    if annotation in (str, int, float, bool):
        return annotation
    if isinstance(annotation, type) and issubclass(annotation, (set, frozenset)):
        return _WireJsonSorted
    origin = get_origin(annotation)
    if origin in (set, frozenset):
        return _WireJsonSorted
    # Same predicate as inference._is_mapping, so the wire type and the inferred
    # comparator cannot disagree about what counts as a mapping.
    if _is_mapping(annotation):
        # Declared as `dict`, NOT canonicalized to a string. ANLS* scores the
        # mapping structurally, which requires it to arrive as a mapping; the
        # dispatcher has a dict branch for exactly this. Stringifying here was
        # what forced dicts through whole-object equality, since a JSON blob
        # can only be compared as a blob.
        #
        # Keys and values are normalized to their JSON form first, so a
        # Dict[date, X] compares equal between model_dump() and
        # model_dump(mode="json"); only the stringify step is skipped.
        return _WireDict
    # Everything else (tuple, Any, multi-arm unions, unknown objects) is
    # compared as its canonical JSON string form. Only dict gets structural
    # treatment: a tuple is positional so canonical JSON is a fair reading of
    # it, and Any/unknown objects have no structure that can be assumed.
    return _WireJson


def _valid_identifier(name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in name)
    if not cleaned or not cleaned[0].isalpha() and cleaned[0] != "_":
        cleaned = f"M_{cleaned}"
    return cleaned


def _cache_key(
    weight_hints: bool, match_threshold: float, leave_out_excluded: bool
) -> Tuple:
    return (weight_hints, match_threshold, leave_out_excluded)
