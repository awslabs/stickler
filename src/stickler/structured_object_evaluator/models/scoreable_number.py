"""Keep a non-numeric string in a numeric field scoreable.

A prediction that writes ``"N/A"``, ``""`` or ``"see attached"`` into a field
typed as a number is an ordinary miss: the field should score 0.0, not abort
the run at model construction. ``from_json_schema()`` and ``model_from_json()``
build their numeric fields as ``float`` or ``int``, so pydantic used to reject
those strings with a ``ValidationError``.

The annotation is left as it is, because readers across the package choose a
comparator, decide nullability and export the field from it. Instead the
generated class gets a wrap validator on its numeric fields: a value pydantic
accepts is stored exactly as before (``"1234.50"`` still becomes ``1234.5``),
and a string it rejects is stored as written, so ``NumericComparator`` reads it.
That is how ``"١٢٥٠"`` reaches the comparator, which reads it as 1250.

Such a field serializes a number with its own numeric serializer and a kept
string as a string, both in pydantic-core, so ``model_dump()`` returns a kept
string without warning that it expected a number. ``FieldInfo.annotation`` is
unchanged; the serializer is ``Annotated`` metadata in ``FieldInfo.metadata``.
A JSON Schema generator reads that serializer as no serializer at all, so
``model_json_schema()`` describes the field as before in both modes.

Only strings fall back. A list or a dict in a numeric field still raises, as
does a non-numeric string in a numeric field of a class written by hand, built
by ``from_pydantic()``, or built with ``ModelFactory.create_model_from_fields()``
on a base that is not itself schema- or config-built: those classes are the
caller's own, and their validation is the caller's to choose. A decision field, such as a ``Score`` typed ``Optional[int]``, keeps its
own validation too, and so does a field a subclass redeclares as anything other
than a number.
"""

import itertools
import operator
from typing import Annotated, Any, Dict, List

from pydantic import ValidationError, field_validator
from pydantic_core import PydanticSerializationUnexpectedValue, core_schema

from .optional_annotation import is_optional_union, unwrap_annotated, unwrap_optional

__all__ = [
    "numeric_field_names",
    "scoreable_number_validators",
    "serialize_by_value",
]

_NUMERIC_TYPES = (int, float)


def _numeric_type(annotation: Any) -> Any:
    """``int`` or ``float`` when ``annotation`` is one, optionally ``Optional``."""
    annotation = unwrap_annotated(annotation)
    if is_optional_union(annotation):
        annotation, _ = unwrap_optional(annotation)
        annotation = unwrap_annotated(annotation)
    return next((numeric for numeric in _NUMERIC_TYPES if annotation is numeric), None)


def _is_numeric_annotation(annotation: Any) -> bool:
    """Whether ``annotation`` is ``int`` or ``float``, optionally ``Optional``."""
    return _numeric_type(annotation) is not None


def numeric_field_names(field_definitions: Dict[str, tuple]) -> List[str]:
    """The fields of a ``create_model`` definition typed as a number.

    A decision field is left out: a ``Score`` field is typed ``Optional[int]``,
    but only one of its question's level numbers is a valid answer, and its own
    validator rejects anything else, ``"N/A"`` included. Keeping a string there
    would let a rebuilt class accept an answer the original rejects.
    """
    # Imported here: stickler.decisions imports this package.
    from stickler.decisions.primitives import field_decision_spec

    return [
        name
        for name, definition in field_definitions.items()
        # Every builder passes ``(annotation, FieldInfo)``; anything else is
        # left to pydantic.
        if isinstance(definition, tuple)
        and definition
        and _is_numeric_annotation(definition[0])
        and (len(definition) < 2 or field_decision_spec(definition[1]) is None)
    ]


def _keep_unparseable_string(cls, value: Any, handler: Any, info: Any) -> Any:
    try:
        return handler(value)
    except ValidationError:
        if isinstance(value, str) and _still_scoreable(cls, info.field_name):
            return value
        raise


def _still_scoreable(cls: Any, name: Any) -> bool:
    """Whether ``cls`` still declares ``name`` as a plain number.

    Checked when a value is validated as well as when the class is built: the
    validator is inherited by name, so a subclass that redeclares an inherited
    numeric field as a ``Score``, a list or any other non-numeric type would
    otherwise keep a string there too.
    """
    from stickler.decisions.primitives import field_decision_spec

    field_info = (getattr(cls, "model_fields", None) or {}).get(name)
    return (
        field_info is not None
        and _is_numeric_annotation(field_info.annotation)
        and field_decision_spec(field_info) is None
    )


class _SerializeByValue:
    """``Annotated`` metadata: serialize a number as before, a kept string as one.

    The serializer is a union of the field's own schema and ``str``, so a
    validated number is serialized by the field's numeric serializer (``inf``
    and ``nan`` included, in every mode), and a kept string by pydantic-core's
    string serializer. A by-value serializer is not enough:
    ``model_dump(mode="json")`` would turn ``inf`` into ``None``, which the
    numeric serializer keeps.

    A third arm, last, takes in JSON modes a number the first two do not
    serialize: in practice one that reached the field without validation,
    through attribute assignment, ``model_copy(update=)`` or
    ``model_construct()``, such as an ``int`` in a ``float`` field or a
    ``numpy.int64``. Without it the union would fall back to type inference,
    which writes ``100`` where the ``float`` serializer writes ``100.0``, and
    cannot write a numpy scalar to JSON at all. The arm converts such a value as
    the field's own serializer does and declines anything else, a string
    included, by raising ``PydanticSerializationUnexpectedValue``, so every
    other value falls back, and warns, as before.
    """

    def __repr__(self) -> str:
        # Shown in FieldInfo.metadata and rebuild_annotation().
        return "_SerializeByValue()"

    def __get_pydantic_core_schema__(self, source: Any, handler: Any) -> Any:
        schema = handler(source)
        convert = _as_float if _numeric_type(source) is float else _as_int
        fallback = core_schema.any_schema(
            serialization=core_schema.plain_serializer_function_ser_schema(
                convert, info_arg=True
            )
        )
        serialization = core_schema.union_schema(
            [dict(schema), core_schema.str_schema(), fallback]
        )
        return {**schema, "serialization": serialization}


def _as_float(value: Any, info: Any) -> Any:
    """A number as the ``float`` serializer writes it, which converts only in JSON.

    In Python mode that serializer passes an ``int``, a ``bool`` or a ``float``
    subclass through unchanged and warns for anything else. ``model_dump_json()``
    writes any value ``float()`` accepts as a float, and so does this arm in
    ``model_dump(mode="json")``, where the plain serializer raises or warns for a
    numpy scalar, a ``Fraction`` or a ``Decimal``.
    """
    if info.mode_is_json():
        # A string declines here and falls back as before; bytes too, since
        # ``float(b"5")`` would read them as a number.
        if not isinstance(value, (str, bytes, bytearray)):
            try:
                return float(value)
            except (TypeError, ValueError, OverflowError):
                pass
    elif isinstance(value, (int, float)):
        return value
    raise PydanticSerializationUnexpectedValue()


def _as_int(value: Any, info: Any) -> Any:
    """In JSON modes, an integer-like value, such as ``numpy.int64``, as an ``int``.

    "Integer-like" is what the ``int`` serializer reads in ``model_dump_json()``:
    a value with ``__index__``. A bool is written as an int, as that serializer
    writes it.
    """
    # operator.index() refuses a string or bytes, which then fall back as before.
    if info.mode_is_json():
        try:
            return operator.index(value)
        except TypeError:
            pass
    raise PydanticSerializationUnexpectedValue()


_SERIALIZE_BY_VALUE = _SerializeByValue()


def serialize_by_value(annotation: Any) -> Any:
    """``annotation`` with the metadata above, which pydantic stores beside it.

    ``create_model`` strips an outer ``Annotated`` into the field's metadata, so
    ``FieldInfo.annotation`` is ``annotation`` itself, unchanged.
    """
    return Annotated[annotation, _SERIALIZE_BY_VALUE]


# One name per generated class: pydantic keys inherited validators by name, so a
# shared name would let a class built on a generated class replace the
# validator that covers the fields it inherits.
_VALIDATOR_IDS = itertools.count()


def scoreable_number_validators(names: List[str]) -> Dict[str, Any]:
    """The ``__validators__`` that keep a non-numeric string in ``names``."""
    name = f"_keep_unparseable_numeric_string_{next(_VALIDATOR_IDS)}"
    return {name: field_validator(*names, mode="wrap")(_keep_unparseable_string)}
