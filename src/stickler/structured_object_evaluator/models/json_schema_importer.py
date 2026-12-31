"""Import JSON Schema types while keeping Stickler comparison semantics separate."""

from __future__ import annotations

import difflib
import re
import warnings
from copy import copy, deepcopy
from datetime import date, datetime, time
from decimal import Decimal
from enum import Enum
from typing import (
    Annotated,
    Any,
    Dict,
    FrozenSet,
    Iterator,
    List,
    Literal,
    Optional,
    Set,
    Tuple,
    Type,
    Union,
    get_args,
    get_origin,
)
from uuid import UUID

from json_schema_to_pydantic import create_model as create_pydantic_model
from pydantic import AnyUrl, BaseModel, PydanticUserError, TypeAdapter
from pydantic.fields import FieldInfo

from .comparable_field import (
    _LEGACY_DEFAULT_THRESHOLD,
    ComparableField,
    _mark_unstated,
    _named_comparator_threshold,
)
from .comparator_registry import create_comparator, normalize_comparator_config
from .field_converter import (
    AUTO_COMPARATOR,
    _config_keys_phrase,
    _nested_model_comparator_threshold,
    _nested_model_keys_warning,
    _raise_comparator_threshold,
)
from .model_factory import ModelFactory
from .optional_annotation import is_union, unwrap_optional
from .threshold_rule import (
    SCHEMA,
    as_threshold,
    is_valid_threshold,
    match_threshold_error,
    stacklevel_outside,
    threshold_error,
)


def schema_model_label(schema: Any) -> Optional[str]:
    """The name an error gives a schema's model, or ``None`` if it has none.

    ``x-aws-stickler-model-name`` if set, else ``title``. Never ``DynamicModel``,
    a name the author did not write, nor ``model_identity``, whose
    ``(fields: ...)`` suffix exists for warning dedup.
    """
    if not isinstance(schema, dict):
        return None
    for key in ("x-aws-stickler-model-name", "title"):
        name = schema.get(key)
        if isinstance(name, str) and name:
            return name
    return None


def _class_name(title: str) -> str:
    """A valid class name from a title: ``Box 12 entry`` gives ``Box12Entry``.

    A title that is already one is kept.
    """
    if title.isidentifier():
        return title
    # Not `isalnum`: that keeps `²`, which no identifier may hold.
    kept = (char if f"a{char}".isidentifier() else " " for char in title)
    words = "".join(kept).replace("_", " ").split()
    name = "".join(word[0].upper() + word[1:] for word in words)
    if not name:
        return "DynamicModel"
    return name if name.isidentifier() else f"_{name}"


_JSON_DEFAULTS = {
    str: ("LevenshteinComparator", 0.5),
    float: ("NumericComparator", 0.5),
    int: ("NumericComparator", 0.5),
    bool: ("ExactComparator", 0.5),
}

_PRESERVED_EXAMPLES_KEY = "x-aws-stickler-internal-examples"

# Marks an object that stands in for a `prefixItems` array while the schema
# library parses it. See `_tuple_as_object`.
_TUPLE_KEY = "x-aws-stickler-internal-tuple"

# The value every released `to_json_schema()` wrote for
# `x-aws-stickler-threshold` on a `List[StructuredModel]` property. It could
# write nothing else: a named threshold on that shape is refused at class
# definition. A threshold equal to it therefore carries no authorial intent and
# must not draw a warning. This release stops emitting the key at all, so only
# legacy artifacts reach it.
_EXPORTED_ARRAY_THRESHOLD_SENTINEL = 0.5

# Every extension key this importer honours, on a field. Anything else that LOOKS
# like one is a typo or a wrong prefix, and is rejected rather than dropped.
#
# The asymmetry this closes: a bad extension VALUE already raised a clear error,
# so the schema path taught users it validated their input, then said nothing
# about the case that actually bites. A dropped key leaves a plausible model that
# scores wrong in the direction of over-reporting accuracy, which is the worst
# combination for an evaluation library.
_KNOWN_FIELD_EXTENSIONS = frozenset(
    {
        "x-aws-stickler-decision",
        "x-aws-stickler-comparator",
        "x-aws-stickler-comparator-config",
        "x-aws-stickler-threshold",
        "x-aws-stickler-weight",
        "x-aws-stickler-clip-under-threshold",
        "x-aws-stickler-required-match",
        # Removed in #226. Accepted and ignored so schemas exported by older
        # versions still import.
        "x-aws-stickler-aggregate",
        _PRESERVED_EXAMPLES_KEY,
    }
)

# The subset worth suggesting to an author. `aggregate` is removed and
# `internal-examples` is ours, so offering either as a fix would be misleading.
_DOCUMENTED_FIELD_EXTENSIONS = frozenset(
    {
        "x-aws-stickler-decision",
        "x-aws-stickler-comparator",
        "x-aws-stickler-comparator-config",
        "x-aws-stickler-threshold",
        "x-aws-stickler-weight",
        "x-aws-stickler-clip-under-threshold",
        "x-aws-stickler-required-match",
    }
)

# Model-level keys, read elsewhere but valid, so they must not be flagged.
_KNOWN_MODEL_EXTENSIONS = frozenset(
    {
        "x-aws-stickler-model-name",
        "x-aws-stickler-match-threshold",
        "x-aws-stickler-infer-unspecified",
    }
)

# Prefixes that mean "the author was reaching for a Stickler extension". The
# second appears in our own README, so it is a mistake we taught.
_EXTENSION_PREFIXES = ("x-aws-stickler-", "x-stickler-")


def _property_scope(node: Any) -> str:
    """The keys a property reads: the field keys, which describe how its parent
    scores it, and the model keys too when it generates a StructuredModel.

    An object with no `properties` is a free-form `dict` field, so it generates
    none. One that takes its shape from a `$ref` is left to the check that names
    where the class is built.
    """
    if not isinstance(node, dict):
        return "field"
    if "properties" in node or "patternProperties" in node:
        return "field_or_model"
    declared = node.get("type")
    types = declared if isinstance(declared, list) else [declared]
    if "object" in types and not _builds_no_class(node):
        return "field_or_model"
    return "field"


def _builds_no_class(node: Any) -> bool:
    """Whether a schema generates no class that reads its model keys: it has no
    `properties`, and no `$ref` that could supply them. An `anyOf` or `oneOf` only
    chooses between arms, and each arm that has `properties` generates its own
    class. An `allOf` merges its arms into a class that reads no keys."""
    return isinstance(node, dict) and not any(
        key in node for key in ("properties", "patternProperties", "$ref")
    )


def _closest_known_key(key: str, candidates: FrozenSet[str]) -> Optional[str]:
    """The valid key a typo was probably reaching for, or None.

    Compares the SUFFIX after the prefix, not the whole key. Every valid key
    starts with `x-aws-stickler-`, so whole-string similarity is dominated by
    that shared prefix and returns a confident match for anything at all:
    `x-aws-stickler-zzzzzzzz` scored as a near-miss on `-weight`. Comparing
    suffixes makes both a real suggestion and no suggestion possible, and a wrong
    suggestion is worse than none.

    `candidates` is scoped to the position being checked. Suggesting a key that
    is valid *somewhere* is worse than suggesting nothing: a field-position typo
    of `-match-threshold` used to be answered with "did you mean
    `x-aws-stickler-match-threshold`", and taking that advice imported cleanly
    and did nothing, which is the silent drop this module exists to prevent.
    """
    known = {}
    for full in sorted(candidates):
        for prefix in _EXTENSION_PREFIXES:
            if full.startswith(prefix):
                known[full[len(prefix) :]] = full
                break

    suffix = key
    for prefix in _EXTENSION_PREFIXES:
        if key.startswith(prefix):
            suffix = key[len(prefix) :]
            break

    # An exact suffix match is the wrong-prefix case: `x-stickler-comparator`.
    if suffix in known:
        return known[suffix]
    matches = difflib.get_close_matches(suffix, sorted(known), n=1, cutoff=0.75)
    return known[matches[0]] if matches else None


def _boolean_extension(extra: Dict[str, Any], key: str, field_path: str) -> bool:
    """The value of the boolean extension ``key``, or a ``ValueError`` naming the field."""
    value = extra[key]
    if not isinstance(value, bool):
        raise ValueError(
            f"{key} must be a boolean for field '{field_path}', "
            f"got: {type(value).__name__}"
        )
    return value


def _reject_unknown_extensions(
    extra: Any,
    field_path: str,
    *,
    scope: str = "field",
    merges: bool = True,
) -> None:
    """Raise for any extension-shaped key this importer does not honour here.

    Raising rather than warning, deliberately, and unlike the mapping-comparator
    case elsewhere: a schema is authored once and read deterministically, so there
    is no risk of failing on document N of a corpus after succeeding on N-1. The
    author is present, the mistake is in a file they can edit, and the alternative
    is a model that builds and reports the wrong number.

    `scope` decides which keys are honoured at this position, because the two sets
    are not interchangeable. `x-aws-stickler-match-threshold` on an object is read;
    the same key on a scalar field is dropped. Accepting both everywhere made the
    check pass on keys that do nothing, so a valid-but-misplaced key was exactly
    as silent as the typo it was mistaken for.

    `merges` says whether a one-arm `allOf` of this definition imports, so
    whether the advice for a field key may offer one. It does only when the
    definition, and each alias hop to its end, is typed `"object"` or untyped.
    """
    if not isinstance(extra, dict):
        return

    # Each entry names a set of real keys that are not read here and where they
    # belong instead, so a misplaced key is answered with its position.
    misplaced: Tuple[Tuple[str, FrozenSet[str]], ...]
    # Field keys are read on the property, never on a combiner arm or `items`,
    # so the message names the property for each way a definition is used. An
    # array of objects reads only the weight there, and pairs its elements by
    # the definition's match threshold. The root is no field, so it reads none.
    # A one-arm `allOf` fails to import unless it names an object typed
    # `"object"` or untyped, so only such a definition, or an alias of one, is
    # offered the `allOf`.
    beside = "property that uses this definition: beside its '$ref', or beside the "
    arm = "when the '$ref' is one of its arms"
    no_root = ". A definition used as the root reads no field keys"
    beside_ref = (
        f"{beside}'anyOf' or 'oneOf' {arm}, or on the array property when the "
        f"definition is its 'items' or an arm of them{no_root}"
    )
    combiners = "'anyOf', 'oneOf' or 'allOf'" if merges else "'anyOf' or 'oneOf'"
    of_objects = (
        f"{beside}{combiners} {arm}. When the definition is an "
        "array's 'items' or an arm of them, the array property reads only "
        "'x-aws-stickler-weight', and the elements pair by "
    )
    beside_ref_object = (
        f"{of_objects}this definition's 'x-aws-stickler-match-threshold'{no_root}"
    )
    beside_ref_alias = (
        f"{of_objects}the 'x-aws-stickler-match-threshold' of the object it "
        f"aliases{no_root}"
    )
    # Removed in #226 and ignored wherever it appears, so an older schema that
    # carries it in a definition still imports, as it does on a field.
    removed = frozenset({"x-aws-stickler-aggregate"})
    if scope in ("model", "definition"):
        # A definition is a type that several positions can `$ref`, and not all
        # of them read field keys (`items` does not). Honouring them there would
        # make one key work at one reference and vanish at the next, so they go
        # on the property that uses the definition.
        accepted = _KNOWN_MODEL_EXTENSIONS
        suggestible = _KNOWN_MODEL_EXTENSIONS
        if scope == "model":
            misplaced = (("field", _DOCUMENTED_FIELD_EXTENSIONS),)
            where = f"object '{field_path}'"
        else:
            accepted = accepted | removed
            misplaced = ((beside_ref_object, _DOCUMENTED_FIELD_EXTENSIONS),)
            where = f"definition '{field_path}'"
    elif scope == "value":
        # An `items` or a combiner arm that generates no class of its own: there
        # is nothing for the model keys to configure, and field keys go on the
        # property.
        accepted = frozenset()
        suggestible = frozenset()
        misplaced = (
            ("field", _DOCUMENTED_FIELD_EXTENSIONS),
            ("object with 'properties'", _KNOWN_MODEL_EXTENSIONS),
        )
        where = f"schema '{field_path}'"
    elif scope in ("value_definition", "alias_definition"):
        # A definition that generates no class (a scalar, an array, a combiner,
        # an alias `$ref`, a mapping) reads neither set. Accepting the model keys
        # here passed the check and then dropped them. An alias of an object is
        # used wherever the object is, so its field keys go where the object's do.
        accepted = removed
        suggestible = frozenset()
        misplaced = (
            (
                beside_ref_alias if scope == "alias_definition" else beside_ref,
                _DOCUMENTED_FIELD_EXTENSIONS,
            ),
            ("object definition with 'properties'", _KNOWN_MODEL_EXTENSIONS),
        )
        where = f"definition '{field_path}'"
    elif scope == "tuple_element":
        # A tuple is compared whole, so nothing configures one of its elements.
        accepted = frozenset()
        suggestible = frozenset()
        misplaced = (
            ("property that holds the tuple", _DOCUMENTED_FIELD_EXTENSIONS),
            ("object of a property or an array's 'items'", _KNOWN_MODEL_EXTENSIONS),
        )
        where = f"tuple element '{field_path}'"
    elif scope == "field_or_model":
        # An object-typed property honours both sets, so there is no misplacement
        # to report and nothing to route elsewhere.
        accepted = _KNOWN_FIELD_EXTENSIONS | _KNOWN_MODEL_EXTENSIONS
        suggestible = _DOCUMENTED_FIELD_EXTENSIONS | _KNOWN_MODEL_EXTENSIONS
        misplaced = ()
        where = f"field '{field_path}'"
    else:
        accepted = _KNOWN_FIELD_EXTENSIONS
        suggestible = _DOCUMENTED_FIELD_EXTENSIONS
        misplaced = (("object with 'properties'", _KNOWN_MODEL_EXTENSIONS),)
        where = f"field '{field_path}'"
    valid_here = ", ".join(sorted(suggestible)) or "none"

    for key in extra:
        if not isinstance(key, str):
            continue
        if key in accepted:
            continue
        if not key.startswith(_EXTENSION_PREFIXES):
            continue  # an unrelated x-* extension is none of our business

        # A real key in the wrong position. Naming the position is the whole
        # answer here, so say that instead of offering a spelling correction.
        for other_scope, other_keys in misplaced:
            if key in other_keys:
                raise ValueError(
                    f"Stickler extension '{key}' is not read on {where}. It "
                    f"belongs on the {other_scope}. Left in place it would be "
                    f"dropped silently. Valid keys here: {valid_here}."
                )

        suggestion = _closest_known_key(key, suggestible)
        hint = f" Did you mean '{suggestion}'?" if suggestion else ""
        raise ValueError(
            f"Unrecognized Stickler extension '{key}' on {where}."
            f"{hint} It would otherwise be dropped silently, leaving the "
            "configuration to fall back while its correctly-spelled siblings "
            f"were honoured. Valid keys here: {valid_here}."
        )


def _is_tuple_schema(node: Any) -> bool:
    """Whether an array node is read as a fixed-length tuple.

    It has ``prefixItems`` and no ``items`` schema. With one, further elements
    are allowed, and it is read as a list of ``items``.
    """
    return (
        isinstance(node, dict)
        and isinstance(node.get("prefixItems"), list)
        and node.get("items", False) is False
    )


def _check_tuple_schema(node: Dict[str, Any], path: str) -> None:
    """Raise for a tuple node that does not give one schema per element.

    A missing ``maxItems`` is read as the number of ``prefixItems``.
    """
    items = node["prefixItems"]
    count = len(items)
    if not items or not all(isinstance(item, dict) for item in items):
        problem = "it needs one schema object per element"
    elif node.get("maxItems", count) != count or node.get("minItems", 0) > count:
        problem = f"'minItems' or 'maxItems' disagrees with its {count} elements"
    else:
        return
    location = f" at '{path}'" if path else ""
    raise ValueError(
        f"The prefixItems array{location} cannot be read as a fixed-length "
        f"tuple: {problem}."
    )


def _names_a_tuple(schema: Any, node: Any, seen: Tuple[int, ...] = ()) -> bool:
    """Whether a node is a tuple, itself, through its `$ref`, or in an arm."""
    end = _ref_end(schema, node["$ref"]) if "$ref" in node else node
    if not isinstance(end, dict) or id(end) in seen:
        return False
    return _is_tuple_schema(end) or any(
        _names_a_tuple(schema, arm, (*seen, id(end)))
        for keyword in _COMBINERS
        if isinstance(end.get(keyword), list)
        for arm in end[keyword]
        if isinstance(arm, dict)
    )


def _resolve_local_ref(
    schema: Any, ref: Any
) -> Tuple[Any, Tuple[str, ...], Optional[Tuple[str, ...]], Any]:
    """Resolve a local `$ref`: its node, its pointer, and the innermost
    definition entry that contains it, with that entry's body."""
    if not isinstance(ref, str) or not ref.startswith("#"):
        return None, (), None, None
    pointer = ref[1:]
    if pointer and not pointer.startswith("/"):
        return None, (), None, None
    parts = (
        tuple(
            part.replace("~1", "/").replace("~0", "~")
            for part in pointer[1:].split("/")
        )
        if pointer
        else ()
    )
    node: Any = schema
    entry: Optional[Tuple[str, ...]] = None
    entry_body: Any = None
    position = "schema"
    for index, part in enumerate(parts):
        if not isinstance(node, dict) or part not in node:
            return None, (), None, None
        if position == "definitions":
            entry, entry_body = parts[: index + 1], node[part]
        position = _position_after(position, part)
        node = node[part]
    return node, parts, entry, entry_body


def _refs(node: Any) -> Iterator[Any]:
    """The value of every `$ref` key under a node, wherever it sits."""
    if isinstance(node, dict):
        yield node.get("$ref")
        node = list(node.values())
    if isinstance(node, list):
        for value in node:
            yield from _refs(value)


def _ref_label(target: Tuple[str, ...], entry: Optional[Tuple[str, ...]]) -> str:
    """A whole entry is a definition; a node inside one is an object."""
    kind = "definition" if entry is not None and target == entry else "object"
    return f"{kind} '{'.'.join(target)}'"


def _ref_chain(
    schema: Any, node: Any, where: str, pointer: Optional[Tuple[str, ...]] = None
):
    """The node, then each alias it `$ref`s: every hop is the same class. Each
    hop comes with its label and its JSON pointer (`pointer` for the first,
    None when that node is not a `$ref` target)."""
    seen: set = set()
    while isinstance(node, dict) and id(node) not in seen:
        seen.add(id(node))
        yield node, where, pointer
        node, pointer, entry, _ = _resolve_local_ref(schema, node.get("$ref"))
        where = _ref_label(pointer, entry)


def _ref_end(schema: Any, ref: Any) -> Any:
    """The node a `$ref` leads to through every alias hop, or None."""
    hops = [hop for hop, _, _ in _ref_chain(schema, {"$ref": ref}, "")]
    return hops[-1] if len(hops) > 1 else None


_SCALAR_TYPES = frozenset({"boolean", "integer", "null", "number", "string"})


def _is_scalar_schema(node: Any) -> bool:
    """Whether a schema builds a scalar: it declares only scalar types, or
    none with an `enum` or `const`, and no keyword that builds an object, an
    array or a union."""
    structural = ("$ref", "additionalProperties", "items", "prefixItems")
    if not isinstance(node, dict) or any(
        key in node for key in (*structural, "properties", *_COMBINERS)
    ):
        return False
    declared = node.get("type")
    if declared is None:
        return "enum" in node or "const" in node
    types = declared if isinstance(declared, list) else [declared]
    return bool(types) and all(
        isinstance(value, str) and value in _SCALAR_TYPES for value in types
    )


# Keywords whose value maps names to schemas, and those whose value lists them.
_NAMED_SCHEMA_KEYWORDS = frozenset(
    {"$defs", "definitions", "dependentSchemas", "patternProperties", "properties"}
)
_LISTED_SCHEMA_KEYWORDS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
# Keywords whose value is one schema.
_SINGLE_SCHEMA_KEYWORDS = frozenset(
    {
        "additionalItems",
        "additionalProperties",
        "contains",
        "else",
        "if",
        "items",
        "not",
        "propertyNames",
        "then",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)


def _map_holders(pointer: Tuple[str, ...]) -> List[Optional[str]]:
    """How the walk reads each node along a JSON pointer, as if it entered
    every key: for the root and then for the node after each segment, the
    keyword whose map of schemas by name that node is, or None where it is
    read as a schema. So `pointer[i]` is a name in the map `holders[i]`, or a
    key of a schema where that is None.

    One rule: a key is a keyword only where the node holding it is read as a
    schema. The walk reads a `properties` key of every node it enters as a
    map by name. The other map keywords (`$defs`, `definitions`,
    `dependentSchemas`, `patternProperties`) hold names only as a keyword of
    a schema reached from the root through schema keywords (see
    `_position_after`), so a member named so under `components`, an `x-*`
    payload or a data value is a schema, and so is a property named so. A
    pointer passes only through objects (see `_resolve_local_ref`), so a list
    keyword (`anyOf`, `allOf`, `oneOf`, `prefixItems`) before another segment
    holds an object, which the walk reads as a schema, never as a list."""
    holders: List[Optional[str]] = [None]
    position = "schema"
    for part in pointer:
        holders.append(
            part
            if holders[-1] is None
            and (
                part == "properties"
                or (position == "schema" and part in _NAMED_SCHEMA_KEYWORDS)
            )
            else None
        )
        position = _position_after(position, part)
    return holders


def _walk_position(pointer: Tuple[str, ...]) -> Tuple[str, Optional[str], bool]:
    """Where the walk would meet the node at `pointer` if it entered every
    key: the path it would name, "property" or "items" when the node is one,
    and whether the pointer passes an `x-*` key of a schema.

    Each segment is read as `_map_holders` reads it, so a property NAMED
    `items` or `x-a` is a name, and so is a member named `definitions` or
    `anyOf` of an `x-*` payload, whose own `properties` hold names."""
    path, kind, under_x = "", None, False
    for part, holder in zip(pointer, _map_holders(pointer)):
        kind = None
        if holder is not None:
            kind = "property" if holder == "properties" else None
            path = f"{path}.{part}" if path else part
        elif part == "properties" or part in _COMBINERS:
            pass  # the walk keeps the path for both
        elif part == "items":
            path, kind = f"{path}[]", "items"
        else:
            under_x = under_x or part.startswith("x-")
            path = f"{path}.{part}" if path else part
    return path, kind, under_x


def _is_named_map(pointer: Tuple[str, ...]) -> bool:
    """Whether the walk would meet the node at `pointer` as a map of schemas
    by name, reading each segment as `_map_holders` does."""
    return _map_holders(pointer)[-1] is not None


def _is_entry_named_properties(pointer: Tuple[str, ...]) -> bool:
    """Whether `pointer` names a `$defs` or `definitions` entry called
    `properties`. Such an entry used to be read as the `properties` keyword
    of its set of definitions, a map of properties, so its own shape
    (`patternProperties`, a keyword beside a combiner) was never checked. It
    is read as an entry now, with its keys and contents checked, and its own
    shape still left alone."""
    return pointer[-1:] == ("properties",) and _map_holders(pointer)[-2] in (
        "$defs",
        "definitions",
    )


def _position_after(position: str, key: Any) -> str:
    """What the value under `key` is, in a node at `position`: a "schema", a
    map of schemas by name ("names", or "definitions" for a set of
    definitions), a "list" of schemas, or a "value" that is none of these.

    Only the root, and a node reached from it through schema keywords, is a
    schema. So a `$defs` or `definitions` key holds definitions only as a
    keyword of one, never as a property name, a member of a map no schema
    keyword holds (`components`), or anywhere inside an `x-*` payload or a
    data keyword."""
    if position in ("names", "definitions", "list"):
        return "schema"
    if position != "schema":
        return "value"
    if key in ("$defs", "definitions"):
        return "definitions"
    if key in _NAMED_SCHEMA_KEYWORDS:
        return "names"
    if key in _LISTED_SCHEMA_KEYWORDS:
        return "list"
    if key in _SINGLE_SCHEMA_KEYWORDS:
        return "schema"
    return "value"


def _pointer_position(pointer: Tuple[str, ...]) -> str:
    """What the node at a JSON pointer is, as `_position_after` reads it."""
    position = "schema"
    for part in pointer:
        position = _position_after(position, part)
    return position


_COMBINERS = frozenset({"allOf", "anyOf", "oneOf"})
# Keywords whose values are instance data, not schemas.
_DATA_KEYWORDS = frozenset({"const", "default", "enum", "examples"})
_NON_VALIDATING_SCHEMA_KEYWORDS = frozenset(
    {
        "const",
        "enum",
        "exclusiveMaximum",
        "exclusiveMinimum",
        "format",
        "maxItems",
        "maximum",
        "maxLength",
        "minItems",
        "minimum",
        "minLength",
        "multipleOf",
        "pattern",
        "uniqueItems",
    }
)
_ANNOTATION_KEYWORDS = frozenset(
    {
        "$comment",
        "$id",
        "$schema",
        "default",
        "deprecated",
        "description",
        "examples",
        "readOnly",
        "title",
        "writeOnly",
        _PRESERVED_EXAMPLES_KEY,
    }
)


class JsonSchemaImporter:
    """Turn a JSON Schema into field definitions for ``StructuredModel``.

    ``json-schema-to-pydantic`` owns JSON Schema parsing, reference resolution,
    combiners, constraints, defaults, aliases, and format types. This adapter
    uses the parsed types to select comparison behavior, then widens validation
    annotations so malformed predictions remain scoreable.
    """

    def __init__(
        self,
        schema: Dict[str, Any],
        field_path: str = "",
        *,
        infer_unspecified: bool = False,
    ):
        self.schema = schema
        self.field_path = field_path
        # The name an error, and a warning, gives the root model: its title when
        # it has no x-aws-stickler-model-name. In the text, because
        # `warnings.warn` shows a message once per text and line, so two named
        # schemas warning about the same property would otherwise show one
        # warning between them. An unnamed one is called an unnamed model, as
        # in the errors. A non-identifier name is refused later, by the caller.
        # See `schema_model_label`.
        self.model_label = schema_model_label(schema)
        # The object-level match threshold, which inference uses as the FIELD
        # threshold for a mapping field (a dict declines to name its keys, so it
        # is judged as an object). Re-read here rather than passed in because
        # `_build_nested_model` swaps it per subtree, exactly like the flag below.
        # Range and type are validated by the caller
        # (`StructuredModel._from_json_schema_internal`, `_validate_model_config`);
        # a value that got here unvalidated must not reach inference, so anything
        # that is not a valid threshold falls back to the default.
        declared_threshold = as_threshold(
            schema.get("x-aws-stickler-match-threshold", 0.7)
        )
        self.match_threshold = 0.7 if declared_threshold is None else declared_threshold
        # Read from the ROOT object and inherited by every nested model, so one
        # flag covers a whole document rather than being repeated at each level.
        # A nested object may override it for its own subtree; see
        # `_build_nested_model`. A per-field `"comparator": "auto"` is the way to
        # be selective about a single scalar property.
        declared = schema.get("x-aws-stickler-infer-unspecified", infer_unspecified)
        if not isinstance(declared, bool):
            raise ValueError(
                "x-aws-stickler-infer-unspecified must be true or false"
                + (f" at '{field_path}'" if field_path else "")
                + f", got: {declared!r}"
            )
        self.infer_unspecified = declared

    def convert_properties_to_fields(
        self, properties: Dict[str, Any], required: List[str]
    ) -> Dict[str, Tuple[Type, Any]]:
        """Return ``create_model`` field tuples for a schema's named properties."""
        schema = deepcopy(self.schema)
        if "properties" in schema or properties:
            schema["properties"] = properties
        if "required" in schema or required:
            schema["required"] = required

        from ..utils.json_schema_validator import validate_json_schema

        try:
            validate_json_schema(schema)
        except Exception as exc:
            raise ValueError(f"Invalid JSON Schema: {exc}") from exc

        self._validate_supported_shapes(schema)
        if (
            not properties
            and "properties" in self.schema
            and not any(keyword in self.schema for keyword in (*_COMBINERS, "$ref"))
        ):
            return {}
        schema = self._prepare_schema(schema)

        try:
            source_model = create_pydantic_model(schema)
        except Exception as exc:
            location = f" at '{self.field_path}'" if self.field_path else ""
            message = self._translate_import_error(str(exc), schema)
            raise ValueError(
                f"Could not import JSON Schema{location}: {message}"
            ) from exc

        # A root typed `["object", "null"]`, or a root `anyOf`/`oneOf`, parses to
        # a union rather than a class, and crashed below with
        # `AttributeError: model_fields`. The root is the document being scored,
        # so it cannot be null or one of several shapes.
        if not (isinstance(source_model, type) and issubclass(source_model, BaseModel)):
            raise ValueError(
                "The root of a JSON Schema must be a single object. A root typed "
                "['object', 'null'], a root anyOf/oneOf, or a root '$ref' to "
                "either, is a union, and the document being scored cannot be null "
                "or one of several shapes. Type the root, or what its '$ref' "
                "names, 'object'."
            )

        if not source_model.model_fields:
            if "patternProperties" in schema:
                raise ValueError(
                    "JSON Schema patternProperties cannot be represented as named "
                    "StructuredModel fields. Define explicit properties instead."
                )
            return {}

        return self._convert_model_fields(
            source_model,
            field_path=self.field_path,
            building=set(),
        )

    def _convert_model_fields(
        self,
        source_model: Type[BaseModel],
        *,
        field_path: str,
        building: set[Type[BaseModel]],
    ) -> Dict[str, Tuple[Type, Any]]:
        if source_model in building:
            location = f" at '{field_path}'" if field_path else ""
            raise ValueError(
                "Recursive JSON Schema models are not supported by the comparison "
                f"engine{location}. Use a bounded, non-recursive schema."
            )

        building.add(source_model)
        try:
            fields: Dict[str, Tuple[Type, Any]] = {}
            for field_name, field_info in source_model.model_fields.items():
                current_path = (
                    f"{field_path}.{field_name}" if field_path else field_name
                )
                fields[field_name] = self._convert_field(
                    field_name,
                    field_info,
                    field_path=current_path,
                    building=building,
                )
            return fields
        finally:
            building.discard(source_model)

    @staticmethod
    def _decision_field(field_info: FieldInfo, field_path: str) -> Optional[Tuple[Type, Any]]:
        """Rebuild a Choice, Score or Noul field from ``x-aws-stickler-decision``.

        Its scoring is fixed (exact match at threshold 1.0) and its type is its
        kind's answer type, so a comparator, threshold or ``type`` beside it that
        says otherwise is rejected, not dropped.
        """
        extra = field_info.json_schema_extra
        if not isinstance(extra, dict) or "x-aws-stickler-decision" not in extra:
            return None
        from stickler.decisions.primitives import _decision_field, spec_from_question

        question = extra["x-aws-stickler-decision"]
        if not isinstance(question, dict) or "type" not in question:
            raise ValueError(
                f"x-aws-stickler-decision on field '{field_path}' must be an object "
                f"with a 'type' (choice, score or noul), got {question!r}"
            )
        comparator = extra.get("x-aws-stickler-comparator", "ExactComparator")
        threshold = extra.get("x-aws-stickler-threshold", 1.0)
        if comparator != "ExactComparator" or threshold != 1.0:
            raise ValueError(
                f"Field '{field_path}' is a {question['type']} decision field, which is "
                "scored by exact match at threshold 1.0; remove its "
                "x-aws-stickler-comparator and x-aws-stickler-threshold"
            )
        try:
            spec = spec_from_question(question["type"], question.get("criteria"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid x-aws-stickler-decision on field '{field_path}': {exc}") from exc
        python_type = {"choice": str, "score": int, "noul": bool}[spec.kind]
        imported_type = unwrap_optional(field_info.annotation)[0]
        if imported_type is not python_type:
            json_type = {"choice": "string", "score": "integer", "noul": "boolean"}[spec.kind]
            imported_name = (
                imported_type.__name__
                if isinstance(imported_type, type)
                else str(imported_type).replace("typing.", "")
            )
            raise ValueError(
                f"Field '{field_path}' is a {spec.kind} decision field, so its type must import as "
                f"'{json_type}' or ['{json_type}', 'null'], but it imports as {imported_name}"
            )
        from .field_converter import _decision_default

        default = None if field_info.is_required() else field_info.default
        kwargs: Dict[str, Any] = {"default": _decision_default(spec, default, field_path)}
        if field_info.description:
            kwargs["description"] = field_info.description
        required_key = "x-aws-stickler-required-match"
        if required_key in extra:
            kwargs["required_match"] = _boolean_extension(
                extra, required_key, field_path
            )
        try:
            field = _decision_field(
                spec, extra.get("x-aws-stickler-weight", 1.0), kwargs, question.get("on_invalid", "raise")
            )
        except ValueError as exc:
            raise ValueError(f"Invalid x-aws-stickler-decision on field '{field_path}': {exc}") from exc
        return Optional[python_type], field

    def _convert_field(
        self,
        field_name: str,
        field_info: FieldInfo,
        *,
        field_path: str,
        building: set[Type[BaseModel]],
    ) -> Tuple[Type, Any]:
        field_info = self._restore_tuple_field(field_info)
        decision = self._decision_field(field_info, field_path)
        if decision is not None:
            return decision

        annotation, annotation_nullable = unwrap_optional(field_info.annotation)
        nullable = annotation_nullable or not field_info.is_required()
        origin = get_origin(annotation)

        if self._is_model(annotation):
            nested = self._build_nested_model(
                annotation,
                field_path=field_path,
                building=building,
            )
            final_type = Optional[nested] if nullable else nested
            extensions = self._extract_extensions(field_info, field_path)
            if extensions.get("infer"):
                raise self._auto_on_container_error(
                    field_path,
                    "an object",
                    "recursive field-by-field comparison",
                    "this object",
                )
            # Comparator keys resolve as they do on the Python path; see
            # `_nested_model_comparator_threshold`. The comparator is never
            # called for scoring, so it is warned about, and installed as on the
            # Python path: dropped in silence, `explain()` reported the
            # placeholder below as the author's explicit choice (#348). A
            # threshold it names, in its config or its constructor, is read.
            ignored = []
            named = extensions.get("comparator")
            config = extensions.get("comparator_config", {})
            if named is not None:
                ignored.append("'x-aws-stickler-comparator'")
            comparator_threshold, ignored_keys, rejected = (
                _nested_model_comparator_threshold(named, config, reads_threshold=True)
            )
            if ignored_keys:
                ignored.append(
                    _config_keys_phrase(
                        "x-aws-stickler-comparator-config", ignored_keys
                    )
                )
            stated = "threshold" in extensions
            if rejected is not None and not stated:
                self._raise_comparator_threshold(
                    rejected, field_info, config, field_path, nested=True
                )
            if ignored:
                # `warnings.warn`, not `warn_once`, for the reason given in
                # `_comparison_from_extensions`.
                warnings.warn(
                    _nested_model_keys_warning(
                        field_path,
                        ignored,
                        shape="an object with properties",
                        is_list=False,
                        members="properties",
                        threshold_key="'x-aws-stickler-threshold'",
                        model=self.model_label,
                        spelling=SCHEMA,
                        adopted=comparator_threshold
                        if named is not None and not stated
                        else None,
                    ),
                    UserWarning,
                    stacklevel=stacklevel_outside(),
                )
            adopted = not stated and comparator_threshold is not None
            if named is not None:
                placeholder = named
            else:
                placeholder = create_comparator(
                    "LevenshteinComparator",
                    {"threshold": comparator_threshold} if adopted else {},
                )
            comparison_field = self._make_comparison_field(
                field_info,
                field_path=field_path,
                # Unused for scoring. Carries an adopted comparator threshold so
                # `ComparableField` resolves it as on the Python path.
                comparator=placeholder,
                # Read the declared threshold, like `weight` and
                # `clip_under_threshold` beside it. The literal used to stand
                # here unconditionally, so `x-aws-stickler-threshold` on an
                # object-typed property was dropped in silence while the other
                # two field-level keys on the SAME node were honoured.
                #
                # Not inert in this position, which is why carrying it is the
                # right fix rather than rejecting it the way #312 rejects a
                # misplaced key. A nested-model field's threshold gates the
                # subtree mean: measured on a two-leaf child scoring 0.5, a
                # threshold of 0.6 with clipping on reports 0.0. Set through a
                # `StructuredModel` class it worked; set in a schema it did not,
                # so the two configuration paths disagreed about what is
                # configurable. See #317.
                threshold=extensions.get("threshold", None if adopted else 0.7),
                weight=extensions.get("weight", 1.0),
                clip_under_threshold=extensions.get("clip_under_threshold"),
                required_match=extensions.get("required_match", False),
            )
            # The 0.7 is this path's default, not the author's (#334).
            _mark_unstated(comparison_field, threshold="threshold" not in extensions)
            return final_type, comparison_field

        if origin in (list, List, set):
            element = get_args(annotation)[0] if get_args(annotation) else Any
            element, element_nullable = unwrap_optional(element)
            if self._is_model(element):
                nested = self._build_nested_model(
                    element,
                    field_path=f"{field_path}[]",
                    building=building,
                )
                final_element = Optional[nested] if element_nullable else nested
                final_list = List[final_element]
                comparison_field = self._comparison_from_extensions(
                    field_info,
                    field_path,
                    comparator_name="LevenshteinComparator",
                    # `None`, not the legacy 0.5. Both resolve to the same
                    # number, but passing a value marks the field as having
                    # named a threshold, and a list-of-model field is not
                    # allowed to: Hungarian matching reads each element class's
                    # `match_threshold` instead.
                    threshold=None,
                    # And a threshold the SCHEMA names here is dropped rather
                    # than forwarded, because forwarding it now raises.
                    #
                    # Every `to_json_schema()` on a released version emitted
                    # `x-aws-stickler-threshold` on an array-of-model property,
                    # so every schema artifact already written to disk carries
                    # it. Import used to pass the value through and the old
                    # `threshold != 0.5` proxy let the placeholder slide; with
                    # the proxy replaced by an explicitness marker, forwarding
                    # it makes `__init_subclass__` refuse the class and no
                    # previously exported schema containing a list of models
                    # can be read back.
                    #
                    # Warned rather than raised: which is a legacy placeholder
                    # and which a human wrote is not decidable from the value,
                    # and refusing would break persisted artifacts to catch a
                    # misconfiguration whose only cost is being ignored.
                    ignore_threshold=True,
                    # And a comparator config, for the same reason. Forwarded, a
                    # threshold in it resolved onto the field and `explain()`
                    # reported it as the author's explicit gate, which it is not.
                    ignore_comparator_config=True,
                )
            else:
                element = self._adapt_union_models(
                    element,
                    field_path=f"{field_path}[]",
                    building=building,
                )
                comparator_name, threshold = self._default_comparison(element)
                evaluation_element = self._evaluation_annotation(element)
                final_list = List[
                    Optional[evaluation_element]
                    if element_nullable
                    else evaluation_element
                ]
                comparison_field = self._comparison_from_extensions(
                    field_info,
                    field_path,
                    comparator_name=comparator_name,
                    threshold=threshold,
                    # The ELEMENT type, because a primitive list is scored per
                    # element. Passing nothing here left `List[number]` on the
                    # shallow default with the flag on, while the config path
                    # inferred the same shape -- one flag, two answers.
                    annotation=element,
                    element_of_list=True,
                )
            return (Optional[final_list] if nullable else final_list), comparison_field

        annotation = self._adapt_union_models(
            annotation,
            field_path=field_path,
            building=building,
        )
        comparator_name, threshold = self._default_comparison(annotation)
        comparison_field = self._comparison_from_extensions(
            field_info,
            field_path,
            comparator_name=comparator_name,
            threshold=threshold,
            annotation=annotation,
        )
        evaluation_annotation = self._evaluation_annotation(annotation)
        final_type = (
            Optional[evaluation_annotation] if nullable else evaluation_annotation
        )
        return final_type, comparison_field

    @staticmethod
    def _tuple_as_object(node: Dict[str, Any]) -> Dict[str, Any]:
        """A `prefixItems` array as an object with one property per position.

        The schema library has no tuple type, but it parses an object's
        properties, with their `$ref`s and combiners, as it parses any other.
        :meth:`_restore_tuples` turns the class it builds into the tuple.
        """
        names = [f"item_{index}" for index in range(len(node["prefixItems"]))]
        array_keywords = {"prefixItems", "items", "minItems", "maxItems", "uniqueItems"}
        return {
            **{key: value for key, value in node.items() if key not in array_keywords},
            "type": "object",
            "properties": dict(zip(names, node["prefixItems"])),
            "required": names,
            _TUPLE_KEY: True,
        }

    @classmethod
    def _restore_tuples(cls, annotation: Any, in_tuple: bool = False) -> Any:
        """Replace every stand-in class in ``annotation`` with its tuple.

        A tuple is compared whole, so an object inside one is read as ``dict``
        rather than as a class whose settings nothing would use.
        """
        if cls._is_model(annotation):
            extra = annotation.model_config.get("json_schema_extra")
            if isinstance(extra, dict) and _TUPLE_KEY in extra:
                return Tuple[
                    tuple(
                        cls._restore_tuples(field.annotation, in_tuple=True)
                        for field in annotation.model_fields.values()
                    )
                ]
            return dict if in_tuple else annotation
        origin, args = get_origin(annotation), get_args(annotation)
        if origin not in (list, set) and not is_union(annotation):
            return annotation
        restored = tuple(cls._restore_tuples(arg, in_tuple) for arg in args)
        if all(new is old for new, old in zip(restored, args)):
            return annotation
        if origin is list:
            return List[restored]
        return Set[restored] if origin is set else Union[restored]

    def _restore_tuple_field(self, field_info: FieldInfo) -> FieldInfo:
        """``field_info`` with the tuples its schema names, or unchanged."""
        annotation = self._restore_tuples(field_info.annotation)
        if annotation is field_info.annotation:
            return field_info
        from .field_converter import _tuple_default

        restored = copy(field_info)
        restored.annotation = annotation
        restored.default = _tuple_default(field_info.default, annotation)
        if isinstance(field_info.json_schema_extra, dict):
            stand_in = {"properties", "required", _TUPLE_KEY}
            restored.json_schema_extra = {
                key: value
                for key, value in field_info.json_schema_extra.items()
                if key not in stand_in
            }
        return restored

    @staticmethod
    def _auto_on_container_error(
        field_path: str, shape: str, how_it_is_scored: str, where_the_flag_goes: str
    ) -> ValueError:
        """The error for ``x-aws-stickler-comparator: "auto"`` on a container.

        Inference chooses a comparator from a scalar's type and name. A container
        has no comparator of its own -- it is scored structurally -- so there is
        nothing to infer, and the key cannot be honoured at this position.

        Raising rather than ignoring, because every other unusable value of this
        key raises here: `"Nonsense"` on the same property is rejected by name.
        Accepting `"auto"` and doing nothing turned that loud error into the silent
        drop #210 and #312 exist to remove, through a value those checks consider
        valid everywhere.
        """
        return ValueError(
            f"x-aws-stickler-comparator '{AUTO_COMPARATOR}' cannot be applied to "
            f"field '{field_path}': it is {shape}, scored by "
            f"{how_it_is_scored}, so there is no comparator to infer. Set "
            f"'x-aws-stickler-infer-unspecified': true on {where_the_flag_goes} to "
            "infer the fields inside it instead."
        )

    def _adapt_union_models(
        self,
        annotation: Any,
        *,
        field_path: str,
        building: set[Type[BaseModel]],
    ) -> Any:
        """Replace Pydantic model arms inside unions with StructuredModels."""
        if not is_union(annotation):
            return annotation
        converted = []
        for arm in get_args(annotation):
            if arm is type(None):
                converted.append(arm)
            elif self._is_model(arm):
                converted.append(
                    self._build_nested_model(
                        arm,
                        field_path=field_path,
                        building=building,
                    )
                )
            else:
                converted.append(arm)
        return Union[tuple(converted)]

    def _build_nested_model(
        self,
        source_model: Type[BaseModel],
        *,
        field_path: str,
        building: set[Type[BaseModel]],
    ):
        from .structured_model import StructuredModel

        model_extra = source_model.model_config.get("json_schema_extra") or {}
        if not isinstance(model_extra, dict):
            model_extra = {}
        # The parser names the class after its title, or the definition it is from.
        model_name = model_extra.get(
            "x-aws-stickler-model-name", _class_name(source_model.__name__)
        )
        match_threshold = model_extra.get("x-aws-stickler-match-threshold", 0.7)
        # A nested object may opt its own subtree in or out. Reading the key only
        # at the root meant writing it on a nested object was accepted and then
        # silently ignored -- the same silent-drop #210 and #312 exist to remove,
        # reintroduced by a key those checks now consider valid everywhere.
        nested_infer = model_extra.get(
            "x-aws-stickler-infer-unspecified", self.infer_unspecified
        )
        if not isinstance(nested_infer, bool):
            raise ValueError(
                "x-aws-stickler-infer-unspecified must be true or false at "
                f"'{field_path}', got: {nested_infer!r}"
            )
        self._validate_model_config(model_name, match_threshold, field_path)
        match_threshold = as_threshold(match_threshold)

        # Restored in `finally`, because nested models are built through this same
        # instance: leaving the nested value in place would leak it onto the
        # OUTER object's remaining fields, so a sibling declared after a nested
        # object would silently inherit that subtree's setting. `match_threshold`
        # is swapped alongside it for the same reason: a mapping field inside this
        # object is judged against THIS object's threshold.
        outer_infer = self.infer_unspecified
        outer_threshold = self.match_threshold
        self.infer_unspecified = nested_infer
        self.match_threshold = match_threshold
        try:
            fields = self._convert_model_fields(
                source_model,
                field_path=field_path,
                building=building,
            )
        finally:
            self.infer_unspecified = outer_infer
            self.match_threshold = outer_threshold
        return ModelFactory.create_model_from_fields(
            model_name=model_name,
            field_definitions=fields,
            match_threshold=match_threshold,
            base_class=StructuredModel,
            _scoreable_numbers=True,
        )

    def _comparison_from_extensions(
        self,
        field_info: FieldInfo,
        field_path: str,
        *,
        comparator_name: str,
        threshold: Optional[float],
        ignore_threshold: bool = False,
        ignore_comparator_config: bool = False,
        annotation: Any = None,
        element_of_list: bool = False,
    ) -> FieldInfo:
        extensions = self._extract_extensions(
            field_info, field_path, list_of_models=ignore_threshold
        )
        if ignore_threshold and "threshold" in extensions:
            declared = extensions.pop("threshold")
            # Ignored either way; warned about only when the author can act on it.
            #
            # Every `to_json_schema()` on a released version wrote `0.5` here and
            # could write nothing else, since `__init_subclass__` refuses a named
            # threshold on this shape. Warning on the key's mere PRESENCE therefore
            # warned on every legacy artifact -- precisely the schemas the
            # ignore-instead-of-raise behaviour exists to rescue -- telling the
            # author to change a key the library itself wrote. A value equal to the
            # export sentinel carries no authorial intent; any other value does.
            #
            # `warnings.warn`, not `warn_once`: the latter memoises on
            # `(id, field_path)` for the life of the process, so a SECOND schema
            # declaring the same property name imported silently and its author
            # never heard about their dead key. A schema import happens once per
            # call, so ordinary dedup by message is correct here.
            #
            # The message names the key to write but not `declared` as its value:
            # the element class's gate is a different number, so echoing it would
            # tell the reader to overwrite a working configuration with the value
            # being discarded.
            #
            # When `items` is a `$ref`, "inside that property's 'items'" read
            # as beside the `$ref`, where the key is not read either and now
            # raises, so the message names the class the `$ref` builds from.
            # Where the property is not found in the raw schema, the advice
            # must hold for either shape.
            if declared != _EXPORTED_ARRAY_THRESHOLD_SENTINEL:
                sources = self._element_class_sources(field_path)
                if sources:
                    where = (
                        f"declared on {' or '.join(sources)}, where its 'items' "
                        "'$ref' leads"
                    )
                elif sources is None:
                    where = (
                        "declared on the class its 'items' builds, which for a "
                        "'$ref' is the definition it leads to"
                    )
                else:
                    where = "declared inside that property's 'items'"
                warnings.warn(
                    f"'x-aws-stickler-threshold': {declared} has no effect on "
                    f"array property '{field_path}' and is ignored. Pairing of "
                    f"array elements is gated by the element class's own "
                    f"'x-aws-stickler-match-threshold', {where}; set it there "
                    "if that is what you meant.",
                    UserWarning,
                )

        # Set when a list of models keeps the comparator built from its full
        # config, so the threshold it carries is kept off the field below.
        comparator_threshold_unread = False
        if ignore_comparator_config and "comparator_config" in extensions:
            # A list of models reads no comparator config, as on the Python path,
            # which warns that a comparator threshold there is not consulted. The
            # comparator is rebuilt without the config's `threshold`, so that
            # does not reach the field either. Its other keys are kept, unread,
            # so a comparator that requires one still builds as it did.
            config = extensions.pop("comparator_config")
            _, ignored_keys, _ = _nested_model_comparator_threshold(
                None, config, reads_threshold=False
            )
            warnings.warn(
                _nested_model_keys_warning(
                    field_path,
                    [
                        _config_keys_phrase(
                            "x-aws-stickler-comparator-config", ignored_keys
                        )
                    ],
                    shape="an array of objects",
                    is_list=True,
                    members="properties",
                    threshold_key="'x-aws-stickler-match-threshold' in its 'items'",
                    model=self.model_label,
                    spelling=SCHEMA,
                ),
                UserWarning,
                stacklevel=stacklevel_outside(),
            )
            kept = {key: value for key, value in config.items() if key != "threshold"}
            if kept:
                extensions["comparator_config"] = kept
            named = "comparator" in extensions
            name = (
                field_info.json_schema_extra["x-aws-stickler-comparator"]
                if named
                else comparator_name
            )
            # A ValueError naming the field, as `_extract_extensions` raises for
            # a comparator that cannot be built from its config.
            what = (
                f"x-aws-stickler-comparator '{name}'"
                if named
                else f"x-aws-stickler-comparator-config for '{name}'"
            )
            # Built by `_extract_extensions` from the full config, if named.
            full = extensions.get("comparator")
            try:
                extensions["comparator"] = create_comparator(name, kept)
            except Exception as exc:
                if "threshold" not in config:
                    raise ValueError(
                        f"Invalid {what} in field '{field_path}': {exc}"
                    ) from exc
                # A comparator whose constructor requires `threshold` cannot be
                # built without it. It loaded before, from the full config, so
                # it is built that way: it is never called, and its threshold
                # is kept off the field below.
                try:
                    if full is None:
                        full = create_comparator(name, config)
                except Exception as full_exc:
                    raise ValueError(
                        f"Invalid {what} in field '{field_path}': {full_exc}"
                    ) from full_exc
                extensions["comparator"] = full
                comparator_threshold_unread = True

        if annotation is None and extensions.get("infer"):
            # A list of objects is matched element-wise by Hungarian matching, so
            # there is no comparator for inference to choose. Raising rather than
            # dropping: every other unusable value of this key already raises, and
            # accepting `auto` here silently would leave the field on the shallow
            # default while the schema says it was inferred.
            raise self._auto_on_container_error(
                field_path,
                "an array of objects",
                "Hungarian matching per element",
                "its 'items' object",
            )

        # Inference fills only the parameters the schema left unnamed, so a
        # property that states a threshold keeps it and still gets a comparator
        # suited to its type. `annotation` is None on the container paths, which
        # are not scalar fields and have nothing to infer from.
        wants_inference = extensions.get("infer") or (
            self.infer_unspecified
            and extensions.get("comparator") is None
            and annotation is not None
        )
        inferred = None
        if wants_inference and annotation is not None:
            from .field_converter import LIST_ELEMENT_PROVENANCE, _infer_spec

            inferred = _infer_spec(
                field_path.rsplit(".", 1)[-1] or "value",
                annotation,
                self.match_threshold,
                # The array branch above already unwrapped one list level, so
                # `_infer_spec` must not unwrap another. A NESTED array otherwise
                # descended to the innermost scalar and handed the field's
                # comparator a `list`, scoring an IDENTICAL
                # `array<array<number>>` pair 0.0 where the flag-off default and
                # `stickler.eval_for` both say 1.0.
                already_element=bool(element_of_list),
            )
            # `_infer_spec` prepends this itself when it is handed a list
            # annotation, but the array branch above passes the ELEMENT type, so it
            # cannot see that this is a list. Without it, `explain()` reported an
            # array field with a scalar-looking trail here while the config path
            # and `stickler.evaluate()` both said "spec applies to each element".
            # Exactly one insert: `already_element` suppresses the one inside, and
            # the duplicated trail was the visible tell for the double unwrap.
            if element_of_list:
                inferred.provenance.insert(0, LIST_ELEMENT_PROVENANCE)

        # MERGED over the inferred config, author's keys winning, matching the
        # config path (`field_converter.convert_field_config`). Reading
        # `x-aws-stickler-comparator-config` only in the branch that also names a
        # comparator dropped it entirely for an inferred field, so
        # `absolute_tolerance: 0.5` beside `"auto"` built rel=0.001/abs=0.0 while
        # the identical Stickler config built abs=0.5.
        author_config = normalize_comparator_config(
            extensions.get("comparator_config"), f"field '{field_path}'"
        )
        comparator = extensions.get("comparator")
        if comparator is None and inferred is not None:
            comparator = create_comparator(
                inferred.comparator_name,
                {**inferred.comparator_config, **author_config},
            )
        if comparator is None:
            # No comparator named and nothing inferred: the config still belongs
            # to the type default, as it does on the config path. Dropping it was
            # the same silent drop one branch over.
            comparator = create_comparator(comparator_name, author_config)

        # Precedence is field, then comparator, then this path's default, as on
        # the Python path. The default (inferred, or the type's row) used to be
        # passed whenever the field stated nothing, which discarded a threshold
        # named in `x-aws-stickler-comparator-config` (#334). `None` lets
        # `ComparableField` adopt it. An unstated clip is likewise left `None`, so
        # an object-grade field gets its unclipped default (#348).
        #
        # A comparator threshold the field adopts is checked as
        # `x-aws-stickler-threshold` is, and raises on load. A declared
        # `x-aws-stickler-threshold` wins, so the comparator's is then not read
        # and not checked.
        declared_threshold = extensions.get("threshold")
        named = _named_comparator_threshold(comparator)
        if comparator_threshold_unread or (
            ignore_comparator_config
            and named is not None
            and not is_valid_threshold(named)
        ):
            # Kept off the field, as the rebuild above does: a list of models
            # pairs on the element class's `match_threshold`, so a comparator
            # threshold is not consulted there. A number, not `None`, or
            # `ComparableField` would adopt it.
            named, threshold = None, _LEGACY_DEFAULT_THRESHOLD
        if (
            declared_threshold is None
            and named is not None
            and not is_valid_threshold(named)
        ):
            self._raise_comparator_threshold(
                named, field_info, author_config, field_path
            )
        adopted = declared_threshold is None and named is not None
        threshold_defaulted = declared_threshold is None and not adopted
        default_threshold = inferred.threshold if inferred else threshold
        clip = extensions.get("clip_under_threshold")
        clip_inferred = clip is None and inferred is not None
        field = self._make_comparison_field(
            field_info,
            field_path=field_path,
            comparator=comparator,
            threshold=default_threshold if threshold_defaulted else declared_threshold,
            weight=extensions.get("weight", inferred.weight if inferred else 1.0),
            clip_under_threshold=(
                inferred.clip_under_threshold if clip_inferred else clip
            ),
            required_match=extensions.get("required_match", False),
        )
        _mark_unstated(field, threshold=threshold_defaulted, clip=clip_inferred)
        if inferred is not None and inferred.provenance:
            # Name what the schema took back from inference, as the config path
            # does, so the trail cannot contradict the row it sits under: a
            # declared or comparator-config threshold was reported while the
            # trail still quoted the inferred `@0.95`.
            overridden = [
                f"x-aws-stickler-{key.replace('_', '-')}={extensions[key]!r}"
                for key in ("threshold", "weight", "clip_under_threshold")
                if key in extensions
            ]
            if (
                declared_threshold is None
                and "threshold" in author_config
                and not threshold_defaulted
            ):
                overridden.append(
                    "x-aws-stickler-comparator-config.threshold="
                    f"{_named_comparator_threshold(comparator)!r}"
                )
            provenance = list(inferred.provenance)
            if overridden:
                provenance.append(f"schema: {', '.join(overridden)} (overrides above)")
            extra_callable = field.json_schema_extra
            if callable(extra_callable):
                extra_callable._inferred_provenance = tuple(provenance)
        return field

    @staticmethod
    def _make_comparison_field(
        source: FieldInfo,
        *,
        field_path: str = "",
        comparator,
        threshold: Optional[float],
        weight: float,
        clip_under_threshold: Optional[bool],
        required_match: bool,
    ) -> FieldInfo:
        default = ... if source.is_required() else source.default
        source_extra = source.json_schema_extra
        examples = source.examples
        if isinstance(source_extra, dict):
            source_extra = dict(source_extra)
            examples = source_extra.pop(_PRESERVED_EXAMPLES_KEY, examples)

        try:
            parsed_schema = TypeAdapter(source.rebuild_annotation()).json_schema()
        except PydanticUserError as exc:
            # The parser leaves a `$ref` back into a type it is still building
            # as a name, the pointer's last segment. Where no model has that
            # name (an array definition, `#/properties/type`), the type stays
            # undefined, or a builtin of that name is read in its place.
            location = f" at '{field_path}'" if field_path else ""
            raise ValueError(
                "Recursive JSON Schema models are not supported by the comparison "
                f"engine{location}. Use a bounded, non-recursive schema."
            ) from exc
        schema_metadata = {
            key: deepcopy(value)
            for key, value in parsed_schema.items()
            if key in _NON_VALIDATING_SCHEMA_KEYWORDS
        }
        if isinstance(source_extra, dict):
            schema_metadata.update(source_extra)
        source_extra = schema_metadata or None

        comparison = ComparableField(
            comparator=comparator,
            threshold=threshold,
            weight=weight,
            clip_under_threshold=clip_under_threshold,
            required_match=required_match,
            default=default,
            json_schema_extra=source_extra,
        )

        # Keep descriptive/default/alias data, but not validation constraints.
        # Stickler scores imperfect predictions; a constraint violation must reach
        # the comparator rather than abort model construction.
        field = copy(source)
        field.metadata = []
        field.default = comparison.default
        field.examples = examples
        field.json_schema_extra = comparison.json_schema_extra
        return field

    @classmethod
    def _prepare_schema(cls, schema: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize library gaps without taking ownership of schema parsing.

        Only schemas are rewritten: a node `_position_after` reads as one, or a
        value a `$ref` names, such as one under `components`. A map of fields is
        not a schema, so a field may be called `properties` or `examples`, and
        neither is any other value, such as a default or a comparator's config.
        """
        targets = {id(_resolve_local_ref(schema, ref)[0]) for ref in _refs(schema)}

        def prepare(node: Any, position: str = "schema") -> Any:
            if isinstance(node, list):
                item = "value" if position == "value" else "schema"
                return [prepare(value, item) for value in node]
            if not isinstance(node, dict):
                return node

            if position == "value" and id(node) in targets:
                position = "schema"
            prepared = {
                key: prepare(value, _position_after(position, key))
                for key, value in node.items()
            }
            if position != "schema":
                return prepared
            if "examples" in prepared:
                prepared[_PRESERVED_EXAMPLES_KEY] = deepcopy(prepared["examples"])

            raw_type = prepared.get("type")
            if (
                "properties" in prepared
                and raw_type is None
                and not any(keyword in prepared for keyword in (*_COMBINERS, "$ref"))
            ):
                prepared["type"] = "object"
                raw_type = "object"

            # The library supports primitive list-form types natively, but routes
            # object/array arms through ``dict``. Express those unions as anyOf so
            # its recursive model builder sees the structural arm.
            if isinstance(raw_type, list) and any(
                value in {"object", "array"}
                for value in raw_type
                if isinstance(value, str)
            ):
                metadata = {
                    key: value
                    for key, value in prepared.items()
                    if key in _ANNOTATION_KEYWORDS
                    or key.startswith("x-aws-stickler-")
                    or key == "x-comparison"
                }
                non_metadata = {
                    key: value
                    for key, value in prepared.items()
                    if key not in metadata and key != "type"
                }
                # The object arm generates the class, and `_build_nested_model`
                # reads the class's own keys off that arm. Leaving them only as
                # siblings of `anyOf` built `DynamicModel` at 0.7 for a node that
                # declared a name and threshold, while its field keys, read off
                # the property, were honoured. See #349.
                model_keys = {
                    key: deepcopy(value)
                    for key, value in metadata.items()
                    if key in _KNOWN_MODEL_EXTENSIONS
                }

                # Beside a `$ref` to a scalar, every arm parses as that scalar,
                # the null arm too, so the node builds what the single type
                # builds: `str`, required where the property is.
                scalar = "$ref" in non_metadata and _is_scalar_schema(
                    _ref_end(schema, non_metadata["$ref"])
                )

                def arm(value: Any) -> Dict[str, Any]:
                    # The null arm takes no structural keywords: a `$ref` copied
                    # onto it parsed as a second object arm, so the node became
                    # a union of two classes scored with ExactComparator.
                    if value == "null" and not scalar:
                        return {"type": "null"}
                    if value != "object":
                        typed = {**deepcopy(non_metadata), "type": value}
                        if value == "array" and _is_tuple_schema(typed):
                            return cls._tuple_as_object(typed)
                        return typed
                    # An arm `type` beside a `$ref` makes the parser merge the
                    # two into a new class. A property typed `"object"` builds
                    # the referenced class, so the arm keeps only the `$ref`.
                    typed = {} if "$ref" in non_metadata else {"type": value}
                    return {**deepcopy(non_metadata), **model_keys, **typed}

                metadata["anyOf"] = [arm(value) for value in raw_type]
                prepared = metadata
            elif raw_type in ("array", None) and _is_tuple_schema(prepared):
                prepared = cls._tuple_as_object(prepared)

            return prepared

        return prepare(schema)

    @classmethod
    def _validate_supported_shapes(cls, schema: Dict[str, Any]) -> None:
        """Reject shapes the comparison model cannot represent faithfully.

        Also where extension keys are checked, because this walk sees every node
        of the RAW schema before `_prepare_schema` rewrites list-form types into
        `anyOf`. Checking per-field at extraction time reached only the positions
        that produce a field, so a typo on the root object, on `items`, or on a
        `["object", "null"]` node was silently dropped while the same typo one
        level down raised.

        A `$defs`/`definitions` entry is checked as a definition once a `$ref`
        reaches it. A dereferenced schema keeps the originals beside their
        inlined copies, and an entry nothing references builds nothing, so
        checking its own keys raised for keys that were read on the copies. Such
        an entry is walked as before, for its contents only, and so are the
        targets of its `$ref`s. Data keywords and `x-*` payloads are values, not
        schemas, and are not walked, except where a `$ref` points into one. Only
        a `$defs` or `definitions` keyword of a schema holds entries (see
        `_position_after`); one named so anywhere else is not a set of them.

        Every `$ref` target is walked from the reference as well, so a class
        built inside it reads model keys wherever it sits: under `not` or an
        `x-*` key inside a definition, or outside `$defs` (`#/components/...`).
        A target that is a map of schemas by name, such as
        `#/$defs/W/properties`, is walked one member at a time, so a property
        named like a keyword is a name there too. Only a whole definition
        entry is checked as a definition. Any other target has its own keys,
        model keys beside its `$ref` included, checked only where the walk
        around it checks them: on a property or `items`
        node anywhere in a definition entry, under `not` or `then` too. Under
        an `x-*` key, which the walk does not enter, such a node has its own
        keys checked from the reference, but not model keys beside its `$ref`.
        A target that is no property or `items` node (`#/$defs/W/not`,
        `#/x-models/T`) has only its contents checked. A field key on a
        property node is valid there, but only the object holding the node
        reads it: another property that `$ref`s the node does not. The rest of
        the entry around a target builds nothing, as an unused entry does.

        Model keys no class reads raise, wherever they sit: on `items`, a
        combiner arm, or an object-typed property, beside its `$ref` or
        reached only through the root `$ref` or an `allOf` arm (#609).
        """
        # Nodes whose model keys some class reads, by identity: every position
        # except an `allOf` arm and the root's own `$ref` target. Over-counting
        # here can only skip an error, never raise one.
        read: set = set()
        # `allOf` arms at positions that build a class, checked once every
        # reader is known.
        merged: List[Tuple[Any, str, str]] = []
        # `$ref` targets, by JSON pointer, and whether a position that builds a
        # class reached them. A target inside a definition entry is queued
        # itself, and the entry that holds it is queued as built nothing, so the
        # entry is checked as a definition but its other contents read nothing.
        walked: Dict[Tuple[str, ...], bool] = {}
        pending: List[Tuple[Tuple[str, ...], Any, bool, bool]] = []
        # Model keys beside a `$ref` at a position that reads them but where
        # nothing is built, by identity; the nodes inside a definition entry
        # that a `$ref` targets; and every hop after the first of a `$ref`
        # chain from a position that builds a class. A target is walked with
        # no scope, so a node in all three is reported once the walk is done.
        unbuilt: Dict[int, Tuple[Any, ...]] = {}
        inner: set = set()
        passed: List[int] = []
        # Definition entries a `$ref` reached, and later every body walked as
        # building nothing, by identity; and every set of definitions passed,
        # so the rest can be walked last.
        entries: set = set()
        mappings: List[Tuple[str, Dict[str, Any]]] = []

        def resolve(
            ref: Any,
        ) -> Tuple[Any, Tuple[str, ...], Optional[Tuple[str, ...]], Any]:
            return _resolve_local_ref(schema, ref)

        label = _ref_label

        def chain(node: Any, where: str, pointer: Optional[Tuple[str, ...]] = None):
            return _ref_chain(schema, node, where, pointer)

        def unread(
            declared: List[str],
            subject: str,
            reason: str,
            advice: str,
        ) -> None:
            """Raise for model keys no class reads."""
            raise ValueError(
                f"Stickler extension '{declared[0]}' {subject} is not "
                f"read{reason}. {advice} Left in place it would be dropped "
                "silently."
            )

        def walk(
            node: Any,
            path: str,
            scope: Optional[str] = "model",
            built: bool = True,
            reads: bool = True,
            position: str = "schema",
            shapes: bool = True,
            in_tuple: bool = False,
        ) -> None:
            # `position` is what the node is, as `_position_after` reads it,
            # whatever scope the walk reads it with. With `shapes` False the
            # node's own shape (`patternProperties`, a keyword beside a
            # combiner) is not checked, only its keys and contents. `in_tuple`
            # marks a tuple element and all it holds: the tuple is compared
            # whole, so no key is read there.
            if isinstance(node, list):
                item = "value" if position == "value" else "schema"
                for index, value in enumerate(node):
                    walk(
                        value,
                        f"{path}[{index}]",
                        scope,
                        built,
                        reads,
                        item,
                        in_tuple=in_tuple,
                    )
                return
            if not isinstance(node, dict):
                return

            if in_tuple and scope is not None:
                scope = "tuple_element"
            if scope is not None:
                # The root always builds a class. An `allOf` arm (`reads` False)
                # has a check of its own, after the walk.
                classless = (
                    scope == "model"
                    and reads
                    and position == "schema"
                    and _builds_no_class(node)
                )
                _reject_unknown_extensions(
                    node, path or "(root)", scope="value" if classless else scope
                )

            ref = node.get("$ref")
            target, target_parts, entry, entry_body = resolve(ref)
            if entry is not None and target_parts == entry:
                pending.append((entry, entry_body, built, True))
            elif entry is not None:
                # The reference builds the target, not the entry around it. The
                # entry is still checked, but its other contents build nothing
                # here, and the target may sit where the entry's walk does not
                # build it (`not`, `x-*`), so it is walked from here as well.
                pending.append((entry, entry_body, False, True))
                pending.append((target_parts, target, built, False))
                inner.add(id(target))
            elif target is not None and target_parts:
                # Outside `$defs` the target may sit where the walk does not
                # build it (`components`) or does not go (`x-*`), so classes
                # built inside it would not count as readers.
                pending.append((target_parts, target, built, False))
            # Only a position that builds a class reads the model keys it
            # reaches: a `$ref` under `not` or `additionalProperties` builds
            # nothing, so it must not excuse an `allOf` that drops them.
            if reads and built:
                hops = list(chain(node, ""))
                read.update(id(hop) for hop, _, _ in hops)
                passed.extend(id(hop) for hop, _, _ in hops[1:])
            # The class is built from the `$ref` target, which reads its own
            # model keys. Only the root reads the ones beside its `$ref`.
            if reads and isinstance(ref, str) and scope in ("model", "field_or_model"):
                declared = sorted(k for k in node if k in _KNOWN_MODEL_EXTENSIONS)
                if declared:
                    hops = list(chain(node, ""))
                    # Through an alias, the class is the end of the chain.
                    source = hops[-1][1] if len(hops) > 1 else f"'{ref}'"
                    found = (
                        declared,
                        f"beside the '$ref' at '{path}'",
                        f": the class is built from {source}, which reads only "
                        "its own keys",
                        "Put it there.",
                    )
                    if built:
                        unread(*found)
                    else:
                        # Nothing is built here, but a `$ref` from a position
                        # that builds a class may point at this node. Such a
                        # reference walks it with no scope, so it is checked
                        # once the walk is done.
                        unbuilt.setdefault(id(node), found)

            if shapes and "patternProperties" in node:
                location = f" at '{path}'" if path else ""
                raise ValueError(
                    "JSON Schema patternProperties cannot be represented as named "
                    f"StructuredModel fields{location}. Define explicit properties instead."
                )

            if shapes and _is_tuple_schema(node):
                _check_tuple_schema(node, path)

            combiners = [keyword for keyword in _COMBINERS if keyword in node]
            if shapes and combiners:
                allowed = set(_ANNOTATION_KEYWORDS)
                allowed.update({"$defs", "definitions"})
                # Written by `to_json_schema()` beside any type, `anyOf` too.
                allowed.add("alias")
                allowed.update(combiners)
                allowed.update(
                    key
                    for key in node
                    if key.startswith("x-aws-stickler-") or key == "x-comparison"
                )
                unsupported = sorted(key for key in node if key not in allowed)
                if len(combiners) > 1:
                    unsupported.extend(sorted(combiners[1:]))
                if unsupported:
                    location = f" for field '{path}'" if path else ""
                    raise ValueError(
                        f"Unsupported {combiners[0]}{location}: sibling schema "
                        f"keywords are not supported: {sorted(set(unsupported))}."
                    )

            for key, value in node.items():
                if key in _DATA_KEYWORDS or (
                    isinstance(key, str) and key.startswith("x-")
                ):
                    continue  # a value, not a schema
                inside = _position_after(position, key)
                if key in ("$defs", "definitions") and isinstance(value, dict):
                    at = f"{path}.{key}" if path else key
                    if inside == "definitions":
                        mappings.append((at, value))
                    else:
                        # Named like the keyword, but no schema holds it, so it
                        # is walked as before and builds nothing.
                        walk(value, at, "model", False, position=inside)
                    continue
                if key == "properties" and isinstance(value, dict):
                    for name, child in value.items():
                        # A property is scored as a field of this object, and if
                        # it is itself an object it also configures its own
                        # generated class, so both key sets are honoured there.
                        walk(
                            child,
                            f"{path}.{name}" if path else name,
                            _property_scope(child),
                            built,
                            position=_position_after(inside, name),
                            in_tuple=in_tuple,
                        )
                    continue
                if key == "allOf" and isinstance(value, list):
                    # The arms are merged into one `AllOfModel`, so no arm, and
                    # nothing an arm `$ref`s, has its model keys read here.
                    for index, arm in enumerate(value):
                        # The arms are merged as objects, so the field would be
                        # an object that rejects every array.
                        if (
                            (built or in_tuple)
                            and isinstance(arm, dict)
                            and _names_a_tuple(schema, arm)
                        ):
                            raise ValueError(
                                f"Unsupported allOf for field '{path or '(root)'}': "
                                f"arm {index} is a fixed-length tuple, which cannot "
                                "be merged. Write the tuple, or a '$ref' to it, in "
                                "place of the 'allOf'."
                            )
                        if built:
                            merged.append(
                                (
                                    arm,
                                    f"{path}.allOf[{index}]"
                                    if path
                                    else f"allOf[{index}]",
                                    path or "(root)",
                                )
                            )
                        walk(
                            arm,
                            f"{path}[{index}]",
                            "model",
                            built,
                            reads=False,
                            position=_position_after(inside, index),
                            in_tuple=in_tuple,
                        )
                    continue
                # Named in the path, so an error under `not` or `then` points
                # at a node that exists (`$defs.W.not[]`, not `$defs.W[]`).
                child_path = f"{path}.{key}" if path else key
                child_scope: Optional[str] = None
                # Only these positions build part of the model. Anything else,
                # such as `not` or `if`, is walked for its shape but builds no
                # class whose keys could be dropped.
                child_built = False
                if key == "items":
                    child_path = f"{path}[]" if path else "[]"
                    # Field keys are NOT read on `items`: weight, threshold and
                    # comparator there are all dropped, since the field they would
                    # configure is the array itself, one level up. Only the element
                    # class's own settings are read.
                    child_scope, child_built = "model", built
                elif key == "prefixItems" and _is_tuple_schema(node):
                    child_scope = "tuple_element"
                elif key in _COMBINERS or key in ("$defs", "definitions"):
                    # A `$defs` that is not a mapping is not a set of definitions;
                    # it is still walked, as before, rather than skipped.
                    child_path = path
                    child_scope, child_built = "model", built
                walk(
                    value,
                    child_path,
                    child_scope,
                    child_built,
                    position=inside,
                    in_tuple=in_tuple or child_scope == "tuple_element",
                )

        def own_keys(pointer: Tuple[str, ...], body: Any) -> None:
            """Check a property or `items` target under an `x-*` key, which the
            walk does not enter, with the path and scope it would have there."""
            at, kind, under_x = _walk_position(pointer)
            if not under_x or not isinstance(body, dict):
                return
            if kind == "property":
                scope = _property_scope(body)
            elif kind == "items":
                scope = "value" if _builds_no_class(body) else "model"
            else:
                return
            _reject_unknown_extensions(body, at, scope=scope)

        def walk_target(pointer: Tuple[str, ...], body: Any, built: bool) -> None:
            """Walk a `$ref` target for its contents. A map of schemas by name,
            such as `#/$defs/W/properties`, is no schema, so it is walked one
            member at a time, as the walk around it reads it: a property named
            like a keyword (`oneOf`, `items`) is a name."""
            at = ".".join(pointer)
            if not (_is_named_map(pointer) and isinstance(body, dict)):
                shapes = not _is_entry_named_properties(pointer)
                position = _pointer_position(pointer)
                walk(body, at, None, built, False, position, shapes)
                return
            for name, member in body.items():
                position = _pointer_position((*pointer, name))
                walk(member, f"{at}.{name}", None, built, False, position)

        read.add(id(schema))
        walk(schema, "", "model", reads=False)
        while pending:
            pointer, body, built, definition = pending.pop()
            if pointer in walked and (walked[pointer] or not built):
                continue
            walked[pointer] = built
            at = ".".join(pointer)
            if definition and isinstance(body, dict):
                entries.add(id(body))
                # Checked like any other node. Walking a definition with no scope
                # let a typo there import silently while the same typo inline
                # raised. See #340. Only a body with `properties` generates a
                # class: a `type: "object"` mapping becomes a `dict` field, judged
                # against its parent's threshold, so it reads no model keys.
                hops = [hop for hop, _, _ in chain(body, "")]
                scope = "value_definition"
                if "properties" in body:
                    scope = "definition"
                elif "$ref" in body and hops[-1] is not body:
                    # An alias reads no keys either, but where it ends at an
                    # object it can be used as one, so its advice says so.
                    if "properties" in hops[-1]:
                        scope = "alias_definition"
                # A one-arm `allOf` builds the object only if no hop is typed
                # otherwise: `["object", "null"]` fails to import there.
                merges = all(hop.get("type", "object") == "object" for hop in hops)
                _reject_unknown_extensions(body, at, scope=scope, merges=merges)
            if not definition:
                own_keys(pointer, body)
            walk_target(pointer, body, built)

        # A node inside an entry, such as `#/$defs/List/items`, is built from
        # where it is referenced, but the entry's walk built nothing there, so
        # model keys beside the node's own `$ref` passed unread.
        for hop in passed:
            if hop in inner and hop in unbuilt:
                unread(*unbuilt[hop])

        # An entry no `$ref` reaches is walked as it was before definitions were
        # checked: its own keys are left alone, and its contents are checked
        # like any other node, so a typo in one of its properties still raises.
        # It builds nothing, but the `$ref`s it holds were followed before, so
        # their targets are walked for their contents too: a typo in an `x-*`
        # payload that only an unused entry references still raises.
        while mappings or pending:
            if mappings:
                at, mapping = mappings.pop()
                for name, body in mapping.items():
                    if id(body) not in entries:
                        entries.add(id(body))
                        walk(
                            body,
                            f"{at}.{name}",
                            None,
                            False,
                            reads=False,
                            shapes=name != "properties",
                        )
                continue
            pointer, body, _, _ = pending.pop()
            if pointer in walked or id(body) in entries:
                continue
            walked[pointer] = False
            entries.add(id(body))
            own_keys(pointer, body)
            walk_target(pointer, body, False)

        # An object's model keys are read only where its class is built. An
        # `allOf` arm is merged into `AllOfModel`, and a root `$ref` builds the
        # root class from the root's own keys, so keys there are dropped unless
        # another position builds the same object. See #340 and #609.
        def check(
            node: Any,
            where: str,
            pointer: Optional[Tuple[str, ...]],
            reached: str,
            advice: str,
        ) -> None:
            for hop, hop_where, _ in chain(node, where, pointer):
                declared = sorted(key for key in hop if key in _KNOWN_MODEL_EXTENSIONS)
                if declared and id(hop) not in read:
                    unread(
                        declared,
                        f"on {hop_where}",
                        f" when it is reached through {reached}",
                        advice,
                    )

        for arm, arm_path, at in merged:
            check(
                arm,
                f"object '{arm_path}'",
                None,
                f"'allOf' at '{at}'",
                "The arms are merged into one class with the default name and "
                "match threshold, and no position sets them. Reference the object "
                "directly, without 'allOf', to configure it.",
            )
        root_target, root_target_parts, root_entry, _ = resolve(schema.get("$ref"))
        if isinstance(root_target, dict):
            check(
                root_target,
                label(root_target_parts, root_entry),
                root_target_parts,
                "the root '$ref'",
                "The root class reads the root's own keys: put it on the root, "
                "beside the '$ref'.",
            )

    @staticmethod
    def _translate_import_error(message: str, schema: Dict[str, Any]) -> str:
        if message.startswith("Only local references"):
            return (
                "Unsupported $ref format. Only '#/definitions/' and '#/$defs/' "
                "references are supported"
            )
        match = re.search(r"Invalid reference path: (\S+)", message)
        if match:
            ref = match.group(1)
            namespace = "$defs" if ref.startswith("#/$defs/") else "definitions"
            available = sorted((schema.get(namespace) or {}).keys())
            return f"Reference '{ref}' not found. Available: {available}"
        if "Circular reference" in message or "recursion" in message.lower():
            return (
                "Recursive JSON Schema models are not supported by the comparison "
                "engine. Use a bounded, non-recursive schema."
            )
        return message

    @staticmethod
    def _default_comparison(annotation: Any) -> Tuple[str, float]:
        annotation, _ = unwrap_optional(annotation)
        if get_origin(annotation) is Annotated:
            annotation = get_args(annotation)[0]
        if annotation in (date, datetime):
            return "DateComparator", 1.0
        if annotation is Decimal:
            return "NumericComparator", 0.5
        if get_origin(annotation) is Literal:
            return "ExactComparator", 1.0
        if isinstance(annotation, type) and issubclass(annotation, Enum):
            return "ExactComparator", 1.0
        return _JSON_DEFAULTS.get(annotation, ("ExactComparator", 1.0))

    @classmethod
    def _evaluation_annotation(cls, annotation: Any) -> Any:
        """Return a scoreable annotation while retaining parsed type semantics.

        The schema library deliberately produces strict Pydantic annotations for
        formats, enums, literals, and constrained collection elements. Those are
        useful for comparator selection but wrong for an evaluation model: an
        invalid extraction is an ordinary zero-score candidate, not a model
        construction error. Widen only to the corresponding JSON value type and
        keep primitive type boundaries that the previous importer enforced.
        """
        if get_origin(annotation) is Annotated:
            return cls._evaluation_annotation(get_args(annotation)[0])

        if is_union(annotation):
            widened = []
            for arm in get_args(annotation):
                value = cls._evaluation_annotation(arm)
                if value not in widened:
                    widened.append(value)
            if len(widened) == 1:
                return widened[0]
            return Union[tuple(widened)]

        origin = get_origin(annotation)
        if origin is Literal:
            value_types = []
            for value in get_args(annotation):
                if isinstance(value, Enum):
                    value = value.value
                value_type = type(value)
                if value_type not in value_types:
                    value_types.append(value_type)
            if len(value_types) == 1:
                return value_types[0]
            return Union[tuple(value_types)]

        if origin in (list, List, set):
            args = get_args(annotation)
            element = cls._evaluation_annotation(args[0] if args else Any)
            return List[element]

        if origin is tuple:
            return Tuple[
                tuple(cls._evaluation_annotation(arg) for arg in get_args(annotation))
            ]

        if isinstance(annotation, type) and issubclass(annotation, Enum):
            return cls._evaluation_annotation(
                Literal[tuple(item.value for item in annotation)]
            )

        if annotation in (date, datetime, time, UUID, AnyUrl):
            return str
        if annotation is Decimal:
            return float
        return annotation

    def _as_object(self, node: Any) -> Any:
        """The object a raw node describes: through its `$ref` chain, and into
        the one arm of an `anyOf`/`oneOf` that is not `null`."""
        seen: set = set()
        while isinstance(node, dict) and id(node) not in seen:
            seen.add(id(node))
            if "$ref" in node:
                node = _resolve_local_ref(self.schema, node["$ref"])[0]
                continue
            arms = node.get("anyOf", node.get("oneOf"))
            if "properties" in node or not isinstance(arms, list):
                return node
            arms = [arm for arm in arms if arm != {"type": "null"}]
            if len(arms) != 1:
                return node
            node = arms[0]
        return node if isinstance(node, dict) else None

    def _object_properties(self, node: Any) -> List[Dict[str, Any]]:
        """The `properties` of the object a raw node describes, its own and
        those of its `allOf` arms, which the merged class holds as well."""
        found: List[Dict[str, Any]] = []
        stack, seen = [node], set()
        while stack:
            current = self._as_object(stack.pop())
            if not isinstance(current, dict) or id(current) in seen:
                continue
            seen.add(id(current))
            if isinstance(current.get("properties"), dict):
                found.append(current["properties"])
            if isinstance(current.get("allOf"), list):
                stack.extend(reversed(current["allOf"]))
        return found

    def _properties_at(self, node: Any, path: str):
        """The raw schema of each property at `path` below `node`.

        `path` joins property names with '.' and marks an array's `items` with
        '[]', so each name is matched whole: a name holding '.' is found, not
        split into two. A path can then name more than one property (`a.b` as
        the property `a.b`, or as `b` inside `a`), so every match is given."""
        for properties in self._object_properties(node):
            for name, child in properties.items():
                if not isinstance(name, str) or not path.startswith(name):
                    continue
                rest = path[len(name) :]
                while True:
                    if not rest:
                        yield child
                        break
                    if rest.startswith("."):
                        yield from self._properties_at(child, rest[1:])
                    if not rest.startswith("[]"):
                        break
                    child = (self._as_object(child) or {}).get("items")
                    rest = rest[2:]

    def _element_class_sources(self, field_path: str) -> Optional[List[str]]:
        """Where the element class of the array property at `field_path` reads
        its own keys, when its `items`, or an arm of them, is a `$ref`: the end
        of each `$ref` chain. Empty when `items` is inline, and None when no
        single array property is found at that path in the raw schema."""
        path = field_path
        if self.field_path:
            if not path.startswith(self.field_path):
                return None
            path = path[len(self.field_path) :].lstrip(".")
        arrays = {
            id(array): array
            for array in (
                self._as_object(node) for node in self._properties_at(self.schema, path)
            )
            if isinstance(array, dict) and "items" in array
        }
        if len(arrays) != 1:
            return None
        items = next(iter(arrays.values()))["items"]
        if not isinstance(items, dict):
            return []
        arms = items.get("anyOf", items.get("oneOf"))
        refs = [items] if "$ref" in items else arms if isinstance(arms, list) else []
        sources: List[str] = []
        for ref in refs:
            if not isinstance(ref, dict) or "$ref" not in ref:
                continue
            hops = list(_ref_chain(self.schema, ref, ""))
            if len(hops) > 1 and hops[-1][1] not in sources:
                sources.append(hops[-1][1])
        return sources

    @staticmethod
    def _is_model(annotation: Any) -> bool:
        return isinstance(annotation, type) and issubclass(annotation, BaseModel)

    def _extract_extensions(
        self, field_info: FieldInfo, field_path: str, *, list_of_models: bool = False
    ) -> Dict[str, Any]:
        """Read and check a property's field-level extensions.

        ``list_of_models`` says the property is an array of objects, whose
        threshold error then points at ``x-aws-stickler-match-threshold``.
        """
        extra = field_info.json_schema_extra
        if not isinstance(extra, dict):
            return {}
        # Backstop for entry points that do not walk a raw schema, such as an
        # already-parsed pydantic model. `_validate_supported_shapes` is the
        # precise gate: it sees each node's position, so it is what distinguishes
        # a model key on a scalar field from the same key on an object. Here the
        # position is no longer visible, so both sets are accepted rather than
        # re-deciding it from an annotation and disagreeing with the walker.
        _reject_unknown_extensions(extra, field_path, scope="field_or_model")
        extensions: Dict[str, Any] = {}

        # Kept whether or not a comparator is named beside it. Reading it only in
        # the branch that resolves a named comparator meant an inferred field's
        # config was read into a local and thrown away, so the schema path and the
        # Stickler-config path built different comparators from the same input.
        # Normalised as it is read, so a non-mapping is named for what it is.
        # Deferring the check to the merge below meant a bad CONFIG was reported as
        # `Invalid x-aws-stickler-comparator 'NumericComparator'` -- blaming a
        # perfectly valid comparator name, and telling the author to look at the
        # wrong key.
        comparator_config = normalize_comparator_config(
            extra.get("x-aws-stickler-comparator-config"),
            f"field '{field_path}' (as 'x-aws-stickler-comparator-config')",
        )
        if comparator_config:
            extensions["comparator_config"] = comparator_config

        if "x-aws-stickler-comparator" in extra:
            comparator_name = extra["x-aws-stickler-comparator"]
            if comparator_name == AUTO_COMPARATOR:
                # A request to infer this field, not a comparator name. Resolving
                # it through the registry reported it as an unknown comparator and
                # listed the built-ins.
                extensions["infer"] = True
            else:
                try:
                    extensions["comparator"] = create_comparator(
                        comparator_name, comparator_config
                    )
                except Exception as exc:
                    raise ValueError(
                        f"Invalid x-aws-stickler-comparator '{comparator_name}' "
                        f"in field '{field_path}': {exc}"
                    ) from exc

        if "x-aws-stickler-threshold" in extra:
            threshold = extra["x-aws-stickler-threshold"]
            if not is_valid_threshold(threshold):
                raise threshold_error(
                    threshold,
                    spelling=SCHEMA,
                    field=field_path,
                    model=self.model_label,
                    list_element="" if list_of_models else None,
                    defined_at=self._defined_at(field_path),
                )
            extensions["threshold"] = threshold

        if "x-aws-stickler-weight" in extra:
            weight = extra["x-aws-stickler-weight"]
            if not isinstance(weight, (int, float)) or weight <= 0:
                raise ValueError(
                    "x-aws-stickler-weight must be a positive number for field "
                    f"'{field_path}', got: {weight}"
                )
            extensions["weight"] = weight

        clip_key = "x-aws-stickler-clip-under-threshold"
        if clip_key in extra:
            extensions["clip_under_threshold"] = _boolean_extension(
                extra, clip_key, field_path
            )

        required_key = "x-aws-stickler-required-match"
        if required_key in extra:
            extensions["required_match"] = _boolean_extension(
                extra, required_key, field_path
            )

        # ``x-aws-stickler-aggregate`` was removed in #226. Accept and ignore
        # it here so schemas exported by older Stickler versions still import.

        return extensions

    def _validate_model_config(
        self, model_name: Any, match_threshold: Any, field_path: str
    ) -> None:
        if not isinstance(model_name, str) or not model_name.isidentifier():
            raise ValueError(
                "x-aws-stickler-model-name must be a valid Python identifier "
                f"at '{field_path}', got: {model_name}"
            )
        if not is_valid_threshold(match_threshold):
            raise match_threshold_error(
                match_threshold,
                spelling=SCHEMA,
                model=self.model_label,
                field=field_path or None,
            )

    def _raise_comparator_threshold(
        self,
        value: Any,
        field_info: FieldInfo,
        config: Dict[str, Any],
        field_path: str,
        *,
        nested: bool = False,
    ) -> None:
        """Raise for an adopted comparator threshold that breaks the rule."""
        extra = field_info.json_schema_extra
        name = extra.get("x-aws-stickler-comparator") if isinstance(extra, dict) else None
        _raise_comparator_threshold(
            value,
            config,
            spelling=SCHEMA,
            comparator_name=name or "LevenshteinComparator",
            comparator_key="x-aws-stickler-comparator",
            config_key="x-aws-stickler-comparator-config",
            named=name is not None,
            field=field_path,
            model=self.model_label,
            nested=nested,
            defined_at=self._defined_at(field_path),
        )

    def _defined_at(self, field_path: str) -> Optional[str]:
        """``#/$defs/Address/properties/city`` if ``field_path`` is reached through a ``$ref``.

        The path names the first place the property is used, while the author
        edits its definition, which other properties may share. ``None`` when no
        ``$ref`` is crossed, or the path cannot be followed in the raw schema.
        """
        node, pointer, via_ref = self.schema, "#", False
        for part in field_path.split("."):
            name, is_list = (part[:-2], True) if part.endswith("[]") else (part, False)
            node, pointer, crossed = self._follow_ref(node, pointer)
            via_ref = via_ref or crossed
            properties = node.get("properties") if isinstance(node, dict) else None
            if not isinstance(properties, dict) or name not in properties:
                return None
            node, pointer = properties[name], f"{pointer}/properties/{name}"
            if is_list:
                node, pointer, crossed = self._follow_ref(node, pointer)
                via_ref = via_ref or crossed
                if not isinstance(node, dict) or "items" not in node:
                    return None
                node, pointer = node["items"], f"{pointer}/items"
        return pointer if via_ref else None

    def _follow_ref(self, node: Any, pointer: str) -> Tuple[Any, str, bool]:
        """Resolve a local ``$ref`` chain on ``node``; report whether one was followed."""
        crossed = False
        for _ in range(32):
            ref = node.get("$ref") if isinstance(node, dict) else None
            if not isinstance(ref, str) or not ref.startswith("#/"):
                break
            target: Any = self.schema
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                if not isinstance(target, dict) or token not in target:
                    return node, pointer, crossed
                target = target[token]
            node, pointer, crossed = target, ref, True
        return node, pointer, crossed
