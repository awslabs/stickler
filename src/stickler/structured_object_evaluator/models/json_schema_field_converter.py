"""JSON Schema export helpers and the field converter entry point.

This module mostly holds the export side: it turns Pydantic fields and their
comparison metadata into JSON Schema properties with x-aws-stickler-*
extensions (``StructuredModel.to_json_schema()``) and into Stickler config
entries (``StructuredModel.to_stickler_config()``). Schema import is
delegated to ``JsonSchemaImporter``; ``JsonSchemaFieldConverter`` keeps the
import entry point for compatibility.
"""

import json
import warnings
from enum import Enum
from typing import (
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    Type,
    get_args,
    get_origin,
)

from pydantic import BaseModel
from pydantic.fields import FieldInfo, PydanticUndefined

from .configuration_helper import ConfigurationHelper
from .optional_annotation import (
    annotation_is_nullable,
    is_union,
    union_args,
    unwrap_aliases_and_annotated,
    unwrap_optional,
)
from .threshold_rule import stacklevel_outside

# Bidirectional type mappings for export
PYTHON_TYPE_TO_JSON_TYPE = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
}

PYTHON_TYPE_TO_STICKLER_TYPE = {
    str: "str",
    int: "int",
    float: "float",
    bool: "bool",
}

# The three builtins ComparableField's own docstring recommends for a mutable
# default (see its `default` Args entry). Calling one to recover the value it
# produces is safe: each takes no arguments, is pure, and has no side effects,
# so invoking it here to export "default": [] cannot do anything a caller
# would not already expect model construction itself to do. Any other factory
# is left unexported rather than invoked blindly -- a caller-supplied callable
# might hit a database, a clock, or a counter, and calling it during export
# (not construction) would be a surprising side effect nobody asked for.
_SAFE_EXPORT_FACTORIES = (list, dict, set)


def _json_value(value: Any) -> Any:
    """Return ``value`` in a form JSON can hold: sets become sorted lists recursively.

    Both exporters write JSON, which has no set type, so a set default --
    from ``default_factory=set``, ``default={"a"}``, or nested inside a
    ``Dict[str, Set[int]]`` / ``List[Set[int]]`` -- made ``json.dumps()`` on
    the export raise ``TypeError: Object of type set is not JSON serializable``.
    Sorted where the elements allow it, so an exported file does not reorder
    between runs under hash randomisation.
    """
    if isinstance(value, (set, frozenset)):
        items = [_json_value(item) for item in value]
        try:
            return sorted(items)
        except TypeError:
            return items
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_json_value(item) for item in value)
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    return value


def resolve_exportable_default(field_info: FieldInfo) -> Tuple[bool, Any]:
    """Return ``(True, value)`` to export, or ``(False, None)`` to omit the key.

    A field built from a real ``default_factory`` (see ``ComparableField``'s
    ``_DEFAULT_UNSET`` handling) reports ``field_info.default is
    PydanticUndefined`` even though ``field_info.is_required()`` is False --
    the factory, not a static value, supplies each instance's default.
    Exporting ``PydanticUndefined`` itself is not JSON serializable, and
    omitting the key rebuilt the field as required (``to_stickler_config()``)
    or with ``None`` (``to_json_schema()``) (awslabs/stickler#360).

    For ``list``/``dict``/``set`` -- the factories ComparableField's own
    docstring recommends -- calling the factory to recover its produced value
    is safe and lets the exported ``"default": []`` round-trip correctly,
    which is what a reader of the exported config or schema expects. Any
    other factory returns ``(False, None)``: guessing at an arbitrary
    callable's value would be worse than omitting the key. Matched by
    identity, because ``in`` compares with ``==`` and would consult a
    caller's factory object's own ``__eq__`` during an export.

    Either kind of value goes through :func:`_json_value`.
    """
    if field_info.default is not PydanticUndefined:
        return True, _json_value(field_info.default)
    factory = field_info.default_factory
    if any(factory is safe for safe in _SAFE_EXPORT_FACTORIES):
        return True, _json_value(factory())
    return False, None


def _exports_as_container(annotation: Any) -> bool:
    """Whether both exporters write this annotation as a list or a mapping.

    Those are the only exported types a factory's ``[]`` or ``{}`` fits.
    Anything else exports as a scalar (``Set[str]`` included, as ``"str"``),
    and a collection default written into a scalar field rebuilt a model
    that rejected every value except its own default. ``Annotated`` is
    stripped too: pydantic keeps it inside a union, so
    ``Optional[Annotated[List[str], ...]]`` read as a scalar and exported no
    default.
    """
    inner = ConfigurationHelper.strip_annotation_wrappers(annotation)
    return get_origin(inner) is list or ConfigurationHelper.is_mapping_annotation(inner)


def _exported_type_holds(
    annotation: Any, value: Any, *, json_schema: bool = False
) -> bool:
    """Whether the type exported for ``annotation`` can hold ``value``.

    Only a collection can be the wrong kind. A list fits a list or a tuple,
    and a mapping fits a mapping or a plain model, which is written as one.
    Any other annotation is written as a scalar (``Set[str]`` as ``"str"``).
    Written where it does not fit, the default rebuilds a field that holds a
    value it would reject. With ``json_schema`` a list fits only a list, and its
    elements are checked too: a tuple's default is not written there. Neither is
    one inside a list with no item type (``List[List]``), because
    ``to_json_schema()`` writes that inner list as a string, nor any element of
    a ``List[Any]``, whose items it writes as strings.
    """
    inner = ConfigurationHelper.strip_annotation_wrappers(annotation)
    if json_schema and inner in (Any, object):
        return False
    if isinstance(value, dict):
        return ConfigurationHelper.is_mapping_annotation(
            inner
        ) or ConfigurationHelper.is_plain_model_annotation(inner)
    if isinstance(value, (list, tuple)):
        if get_origin(inner) is list:
            if not json_schema:
                return True
            item_types = get_args(inner)
            return bool(item_types) and all(
                _exported_type_holds(item_types[0], item, json_schema=True)
                for item in value
            )
        return not json_schema and ConfigurationHelper.is_tuple_annotation(inner)
    return True


def add_exportable_default(
    target: Dict[str, Any],
    field_info: FieldInfo,
    *,
    include_literal: bool = False,
    stickler_config: bool = False,
) -> None:
    """Set ``target["default"]`` to the field's exportable default, if it has one.

    Every export branch calls this, so the rules live in one place: nothing
    for a required field; a factory's value only where the exported type can
    hold it (:func:`_exports_as_container`) and the factory is one
    :func:`resolve_exportable_default` will call; and no collection the
    exported type cannot hold (:func:`_exported_type_holds`). A literal
    ``default=...`` is written with ``include_literal``, as
    ``to_stickler_config()`` passes. Without it, only a list or mapping field's
    is, in its JSON form: that is what a factory's default re-imports as, so
    leaving it out lost the default on the second round trip. One JSON cannot
    hold, such as a list of model instances, is left out.

    With ``stickler_config``, an empty ``[]`` or ``{}`` default on a nullable
    field is not written. A Stickler config has no nullable flag, and
    ``model_from_json()`` widens a field to ``Optional`` only when its default
    is ``None``, so ``Optional[List[int]] = ComparableField(default_factory=list)``
    rebuilt as ``List[int]`` and rejected the ``None`` the original accepts.
    Omitted, the default rebuilds as ``None``, which an empty list or mapping
    scores identically to. Only an empty default is dropped: a non-empty one
    does not score like ``None``, so it is written and still rebuilds
    non-nullable, as before #306. The JSON Schema path keeps the default, and
    its rebuild still accepts ``None`` because the importer
    (``JsonSchemaImporter``) widens every non-required field to ``Optional``,
    not because the exported ``type`` names ``null``.
    """
    if field_info.is_required():
        return
    is_literal = field_info.default is not PydanticUndefined
    if not (is_literal and include_literal):
        if not _exports_as_container(field_info.annotation):
            return
    has_default, value = resolve_exportable_default(field_info)
    if not has_default or not _exported_type_holds(
        field_info.annotation, value, json_schema=not stickler_config
    ):
        return
    if is_literal and not include_literal:
        if value is None:
            return
        try:
            value = json.loads(json.dumps(value, allow_nan=False))
        except (TypeError, ValueError):
            return
    if (
        stickler_config
        and isinstance(value, (list, dict))
        and not value
        and annotation_is_nullable(field_info.annotation)
    ):
        return
    target["default"] = value


def needs_optional_config_type(field_info: FieldInfo) -> bool:
    """Whether ``to_stickler_config()`` must spell out ``Optional[...]``.

    When a nullable field is optional with a ``None`` default,
    ``field_converter`` already widens it to ``Optional[...]`` during import.
    A required field or one with a non-``None`` literal default is not widened
    there, so the exported config type must carry ``Optional[...]`` itself.
    """
    return annotation_is_nullable(field_info.annotation) and (
        field_info.is_required()
        or (
            field_info.default is not None
            and field_info.default is not PydanticUndefined
        )
    )


def _mapping_value_type(annotation: Any) -> Any:
    """The value type a mapping annotation names, or ``Any`` if it names none."""
    args = get_args(annotation)
    return args[1] if len(args) == 2 else Any


def _stickler_mapping_type(annotation: Any) -> str:
    """``Dict[str, int]`` for a mapping of named primitives, else ``dict``.

    ``model_from_json`` resolves both spellings. A key or value type it cannot
    be handed by name (a model, a nested container) falls back to ``dict``,
    which keeps the field a mapping and drops only the per-value check.
    """
    names = [_stickler_scalar_name(arg) for arg in get_args(annotation)]
    if len(names) == 2 and all(names):
        return f"Dict[{names[0]}, {names[1]}]"
    return "dict"


def _stickler_scalar_name(annotation: Any) -> Optional[str]:
    """The config name of a primitive or ``Any``, else None."""
    return "Any" if annotation is Any else PYTHON_TYPE_TO_STICKLER_TYPE.get(annotation)


def _stickler_tuple_name(annotation: Any) -> Optional[str]:
    """The config name of a tuple whose every leaf has one, else None.

    ``Tuple[float, float]``, ``Tuple[int, ...]`` and nested tuples such as
    ``Tuple[Tuple[float, float], Tuple[float, float]]``. A bare ``tuple`` or
    an element with no name (``Optional[int]``, a model) gives None.
    """
    args = get_args(annotation)
    if not ConfigurationHelper.is_tuple_annotation(annotation):
        return None
    if len(args) == 2 and args[1] is Ellipsis:
        args = args[:1]
        suffix = ", ..."
    else:
        suffix = ""
    names = [_stickler_scalar_name(arg) or _stickler_tuple_name(arg) for arg in args]
    if not names or not all(names):
        return None
    return f"Tuple[{', '.join(names)}{suffix}]"


def _stickler_tuple_type(annotation: Any) -> str:
    """The config type of a tuple: its name, or ``tuple`` when it has none.

    ``model_from_json`` resolves both. ``tuple`` keeps the field a tuple and
    drops the length and element checks.
    """
    return _stickler_tuple_name(annotation) or "tuple"


def string_accepts_every_value(annotation: Any) -> bool:
    """Whether a ``str`` field accepts every value ``annotation`` allows.

    The rule for the unmapped-type warning: a type written as a string warns
    only when the re-imported string field rejects some of its values.
    Pydantic's ``str`` accepts a str, an enum member and a ``Literal`` of
    those. It rejects a number, so ``Any``, ``Union[int, str]`` and an enum
    with an int value warn: the original takes ``1`` for ``Level.LOW``, the
    rebuilt field does not. It rejects bytes that are not UTF-8, so ``bytes``
    warns. A ``NewType`` or ``type`` alias is read as the type it names, and
    a union by its arms: it accepts every value only when each arm does. A
    ``None`` arm is skipped, as it is for ``Optional[T]``: the rule judges the
    type, not nullability.
    """
    annotation = unwrap_aliases_and_annotated(annotation)
    if is_union(annotation):
        return all(string_accepts_every_value(arm) for arm in union_args(annotation))
    if isinstance(annotation, type) and issubclass(annotation, str):
        return True
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return all(isinstance(member.value, str) for member in annotation)
    if get_origin(annotation) is Literal:
        return all(
            isinstance(arg.value if isinstance(arg, Enum) else arg, str)
            for arg in get_args(annotation)
        )
    return False


def _contains_model(value: Any) -> bool:
    """Whether ``value`` is or contains a Pydantic ``BaseModel`` instance."""
    if isinstance(value, BaseModel):
        return True
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_contains_model(item) for item in value)
    if isinstance(value, dict):
        return any(
            _contains_model(key) or _contains_model(item)
            for key, item in value.items()
        )
    return False


def first_model_in_type(annotation: Any) -> Optional[Type[BaseModel]]:
    """Return the first ``BaseModel`` subclass nested in ``annotation``, or ``None``."""
    seen: set[int] = set()

    def _walk(node: Any) -> Optional[Type[BaseModel]]:
        node_id = id(node)
        if node_id in seen:
            return None
        seen.add(node_id)
        inner = ConfigurationHelper.strip_annotation_wrappers(node)
        if isinstance(inner, type) and issubclass(inner, BaseModel):
            return inner
        for arg in get_args(inner):
            found = _walk(arg)
            if found is not None:
                return found
        return None

    return _walk(annotation)


def warn_dropped_model_default(where: str, field_info: FieldInfo) -> None:
    """Warn when a non-required field's default or factory holds a model and was dropped."""
    if field_info.is_required():
        return
    has_dropped_literal = (
        field_info.default is not PydanticUndefined
        and field_info.default is not None
        and _contains_model(field_info.default)
    )
    has_dropped_factory = (
        field_info.default_factory is not None
        and not any(
            field_info.default_factory is safe for safe in _SAFE_EXPORT_FACTORIES
        )
        and first_model_in_type(field_info.annotation) is not None
    )
    if not (has_dropped_literal or has_dropped_factory):
        return
    warnings.warn(
        f"{where} drops its default because defaults holding a model are not "
        f"exported; the rebuilt field defaults to None and may score differently "
        f"when omitted.",
        UserWarning,
        stacklevel=stacklevel_outside(),
    )


def warn_unmapped_export(
    field_type: Any,
    where: str,
    written_as: str,
    effect: str = "which re-imports as a string field and rejects values the "
    "original accepts",
) -> None:
    """Warn that ``field_type`` has no export type the importer reads back.

    A warning, not an error: Decimal, UUID, dates and sets reach this path in
    1.0.x exports, and raising would break them in a patch release. Without
    it the rebuilt model rejected the original values with no sign at
    export, as for a tuple (#636).
    """
    warnings.warn(
        f"{where} has no export type for {field_type!r}. It is written as "
        f"{written_as}, {effect}. Declare a type the exporters map, or leave "
        f"the field out of the exported model.",
        UserWarning,
        stacklevel=stacklevel_outside(),
    )


class JsonSchemaFieldConverter:
    """Compatibility entry point for schema import and field export.

    Import delegates to :class:`JsonSchemaImporter`; this class retains the
    existing export helpers used by ``StructuredModel.to_json_schema()``.
    """

    def __init__(self, schema: Dict[str, Any], field_path: str = ""):
        """Initialize with a JSON Schema document.

        Args:
            schema: JSON Schema document (already validated)
            field_path: Current field path for error messages (e.g., "address.street")
        """
        self.schema = schema
        self.field_path = field_path

    def convert_properties_to_fields(
        self, properties: Dict[str, Any], required: List[str]
    ) -> Dict[str, Tuple[Type, Any]]:
        """Delegate JSON Schema parsing and keep only comparison adaptation here."""
        from .json_schema_importer import JsonSchemaImporter

        return JsonSchemaImporter(
            self.schema, field_path=self.field_path
        ).convert_properties_to_fields(properties, required)

    def field_to_property(
        self,
        field_type: Type,
        field_info: FieldInfo,
        is_nullable: bool = False,
        where: str = "field_to_property()",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Convert Pydantic field to JSON Schema property.

        Extracts comparison metadata from the field's json_schema_extra attribute
        and formats it as x-aws-stickler-* extensions compatible with from_json_schema().

        Args:
            field_type: Python type annotation (e.g., str, int, float)
            field_info: Pydantic FieldInfo object containing field metadata
            is_nullable: Whether the source field was Optional[T]; emits the
                list-form ``["X", "null"]`` type so nullability round-trips.
            where: The model and field a warning names, as the exporter
                passes them.
            metadata: The comparison settings to write, as the exporter
                resolves them. Read off ``field_info`` when not given, which
                has none for a bare annotation.

        Returns:
            JSON Schema property dict with x-aws-stickler-* extensions
        """
        # Unwrap Optional[T] in case the caller passes the wrapped type so the
        # nullability still survives the round-trip as the ["X", "null"] idiom.
        # Every spelling, including `X | None`.
        unwrapped, was_optional = unwrap_optional(field_type)
        if was_optional:
            field_type = unwrapped
            is_nullable = True
        elif annotation_is_nullable(field_type):
            is_nullable = True

        # A StructuredModel must never reach the scalar fallback below.
        # `PYTHON_TYPE_TO_JSON_TYPE.get(..., "string")` would silently discard
        # its schema, emitting one that rebuilds into a structurally different
        # model. Raise rather than produce a wrong schema quietly. A union with
        # a model arm, or a model inside a nested list, raises too.
        #
        # Deliberately scoped to models, not to every dict miss: Decimal, UUID
        # and enums still export as "string", with the warning below when a
        # string field rejects some of their values.
        from .structured_model import StructuredModel

        StructuredModel._refuse_untyped_export(field_type, "field_to_property()")
        StructuredModel._refuse_scalar_export(field_type)

        # A mapping exports as an object, not the "string" fallback below: as
        # "string" it re-imported as `Optional[str]` and could not hold one.
        # Object keys are strings in JSON, so only the value type is carried,
        # and only when it is a primitive JSON has a name for.
        #
        # A plain BaseModel is scored as one object, as a mapping is
        # (`ConfigurationHelper.is_object_grade_annotation`), so it exports as a
        # free-form object, which re-imports as `dict`. As "string" it rebuilt
        # as `str` and rejected the original data (#349).
        is_mapping = ConfigurationHelper.is_mapping_annotation(field_type)
        property_schema = StructuredModel._json_union_schema(field_type)
        if property_schema is not None:
            pass
        elif StructuredModel._json_tuple_items(field_type) is not None:
            property_schema = StructuredModel._json_type_schema(field_type)
        elif is_mapping or ConfigurationHelper.is_plain_model_annotation(field_type):
            json_type = "object"
        elif field_type in PYTHON_TYPE_TO_JSON_TYPE:
            json_type = PYTHON_TYPE_TO_JSON_TYPE[field_type]
        else:
            json_type = "string"
            if not string_accepts_every_value(field_type):
                warn_unmapped_export(field_type, where, '"string"')
        if property_schema is None:
            property_schema = {"type": json_type}
        if is_nullable:
            property_schema = StructuredModel._json_nullable(property_schema)
        if is_mapping:
            value_type = PYTHON_TYPE_TO_JSON_TYPE.get(_mapping_value_type(field_type))
            if value_type:
                property_schema["additionalProperties"] = {"type": value_type}
        add_exportable_default(property_schema, field_info)

        # Extract metadata and build extensions using consolidated helper.
        # ``Sequence[Model]`` is exported as a scalar; its clip is still the
        # list-of-models default (#691).
        if metadata is None:
            metadata = ConfigurationHelper.apply_model_list_clip(
                field_info, self._extract_field_metadata(field_info)
            )
        extensions = self._build_comparison_extensions(
            metadata, output_format="json_schema"
        )
        property_schema.update(extensions)

        # A Choice, Score or Noul field records its question, so the import
        # rebuilds a decision field rather than a plain exact-match one.
        from stickler.decisions.primitives import SCHEMA_KEY, field_decision_spec

        spec = field_decision_spec(field_info)
        if spec is not None:
            property_schema[SCHEMA_KEY] = spec.to_schema()

        # Add Pydantic field params
        if field_info.description:
            property_schema["description"] = field_info.description
        if field_info.alias:
            property_schema["alias"] = field_info.alias
        if field_info.examples:
            property_schema["examples"] = field_info.examples

        return property_schema

    def field_to_stickler_config(
        self,
        field_type: Type,
        field_info: FieldInfo,
        where: Optional[str] = "field_to_stickler_config()",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Convert Pydantic field to Stickler config format.

        Extracts comparison metadata and formats it as custom Stickler configuration
        compatible with model_from_json().

        Args:
            field_type: Python type annotation (e.g., str, int, float)
            field_info: Pydantic FieldInfo object containing field metadata
            where: The model and field a warning names, as the exporter
                passes them. None when the caller writes the type itself, as
                the list branch of ``to_stickler_config()`` does for an element.
            metadata: As in :meth:`field_to_property`.

        Returns:
            Stickler field config dict with type, comparator, threshold, etc.
        """
        # As in field_to_property(): a model, a union with a model arm and a
        # model inside a nested list cannot be written as a scalar, and a
        # plain BaseModel is written as `dict`.
        from .structured_model import StructuredModel

        StructuredModel._refuse_untyped_export(field_type, "field_to_stickler_config()")
        StructuredModel._refuse_scalar_export(field_type)
        # A mapping fell back to "str" here, so it rebuilt as a string field
        # that could hold no mapping, including the `{}` its factory exports.
        # A tuple did too, so the rebuilt field rejected the tuple (#636).
        if ConfigurationHelper.is_mapping_annotation(field_type):
            stickler_type = _stickler_mapping_type(field_type)
        elif ConfigurationHelper.is_plain_model_annotation(field_type):
            stickler_type = "dict"
        elif ConfigurationHelper.is_tuple_annotation(field_type):
            # Every tuple gets a type model_from_json() reads back, so none
            # reaches the warning below.
            stickler_type = _stickler_tuple_type(field_type)
        elif field_type in PYTHON_TYPE_TO_STICKLER_TYPE:
            stickler_type = PYTHON_TYPE_TO_STICKLER_TYPE[field_type]
        else:
            stickler_type = "str"
            if (
                where is not None
                and not string_accepts_every_value(field_type)
            ):
                warn_unmapped_export(field_type, where, '"str"')
        if where is not None and needs_optional_config_type(field_info):
            stickler_type = f"Optional[{stickler_type}]"
        field_config = {"type": stickler_type}

        # Extract metadata and build extensions using consolidated helper.
        # As in field_to_property(): a ``Sequence[Model]`` is written as a
        # scalar, and its clip is the list-of-models default (#691).
        if metadata is None:
            metadata = ConfigurationHelper.apply_model_list_clip(
                field_info, self._extract_field_metadata(field_info)
            )
        extensions = self._build_comparison_extensions(
            metadata, output_format="stickler_config"
        )
        field_config.update(extensions)

        # A Choice, Score or Noul field records its question, as
        # field_to_property() does, so model_from_json() rebuilds a decision
        # field rather than a plain exact-match one.
        from stickler.decisions.primitives import field_decision_spec

        spec = field_decision_spec(field_info)
        if spec is not None:
            field_config["decision"] = spec.to_schema()

        # Add Pydantic field params
        field_config["required"] = field_info.is_required()
        add_exportable_default(
            field_config, field_info, include_literal=True, stickler_config=True
        )
        if field_info.description:
            field_config["description"] = field_info.description
        if field_info.alias:
            field_config["alias"] = field_info.alias
        if field_info.examples:
            field_config["examples"] = field_info.examples

        return field_config

    def _build_comparison_extensions(
        self, metadata: Dict[str, Any], output_format: str = "json_schema"
    ) -> Dict[str, Any]:
        """Build comparison extensions in specified format.

        Consolidates duplicate logic from field_to_property() and field_to_stickler_config().

        Args:
            metadata: Extracted field metadata from _extract_field_metadata()
            output_format: Output format - "json_schema" or "stickler_config"

        Returns:
            Dictionary with comparison extensions in the specified format
        """
        extensions = {}
        if output_format not in ("json_schema", "stickler_config"):
            raise ValueError(
                f"Unsupported format: {output_format!r}. Use 'json_schema' or 'stickler_config'."
            )
        prefix = "x-aws-stickler-" if output_format == "json_schema" else ""

        # Export comparator class name and configuration
        if metadata.get("comparator"):
            comparator = metadata["comparator"]
            extensions[f"{prefix}comparator"] = comparator.__class__.__name__

            # Export comparator configuration (e.g., tolerance, case_sensitive)
            if hasattr(comparator, "config") and comparator.config:
                config_key = (
                    f"{prefix}comparator-config"
                    if output_format == "json_schema"
                    else "comparator_config"
                )
                extensions[config_key] = comparator.config

        # Export comparison parameters
        if "threshold" in metadata:
            extensions[f"{prefix}threshold"] = metadata["threshold"]
        if "weight" in metadata:
            extensions[f"{prefix}weight"] = metadata["weight"]
        if metadata.get("clip_under_threshold") is not None:
            clip_key = (
                f"{prefix}clip-under-threshold"
                if output_format == "json_schema"
                else "clip_under_threshold"
            )
            extensions[clip_key] = metadata["clip_under_threshold"]
        # Written only when set, as False is what an absent key means.
        if metadata.get("required_match"):
            required_key = (
                f"{prefix}required-match"
                if output_format == "json_schema"
                else "required_match"
            )
            extensions[required_key] = True
        return extensions

    def _extract_field_metadata(self, field_info: FieldInfo) -> Dict[str, Any]:
        """Extract comparison metadata from field's json_schema_extra.

        Only includes attributes that are explicitly set (no default values).

        Args:
            field_info: Pydantic FieldInfo object

        Returns:
            Dictionary with explicitly set comparator, threshold, weight, etc.
            Empty dict if no metadata found.
        """
        if not hasattr(field_info, "json_schema_extra"):
            return {}

        json_func = field_info.json_schema_extra
        if not callable(json_func):
            return {}

        # Only include attributes that are explicitly set
        metadata = {}

        if hasattr(json_func, "_comparator_instance"):
            metadata["comparator"] = json_func._comparator_instance

        if hasattr(json_func, "_threshold"):
            metadata["threshold"] = json_func._threshold

        if hasattr(json_func, "_weight"):
            metadata["weight"] = json_func._weight

        if hasattr(json_func, "_clip_under_threshold"):
            metadata["clip_under_threshold"] = json_func._clip_under_threshold

        if hasattr(json_func, "_required_match"):
            metadata["required_match"] = json_func._required_match

        return metadata
