"""Recognising an optional annotation, in every spelling Python allows.

Re-exports the shared implementation from
:mod:`stickler.utils.optional_annotation` for callers inside
``stickler.structured_object_evaluator``.
"""

from ...utils.optional_annotation import (
    annotation_is_nullable,
    is_optional_union,
    is_union,
    union_args,
    unwrap_aliases_and_annotated,
    unwrap_annotated,
    unwrap_optional,
)

__all__ = [
    "annotation_is_nullable",
    "is_union",
    "union_args",
    "is_optional_union",
    "unwrap_optional",
    "unwrap_annotated",
    "unwrap_aliases_and_annotated",
]
