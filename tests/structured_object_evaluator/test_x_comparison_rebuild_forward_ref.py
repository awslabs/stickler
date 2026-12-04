"""A forward-referenced list of plain models gets ANLS* back after the rebuild.

Kept in its own module because the annotation must name a class defined
*after* the model, at module level, so the object-grade substitution that
`StructuredModel` performs at class definition cannot see it and the read-time
one in `ConfigurationHelper.get_comparison_info` has to act instead (#432).

Only the comparator is restored. `x-comparison` does not record whether clip
was declared, so the rebuilt field keeps the exported `clip_under_threshold`
and may clip a partial score the original keeps.
"""

from typing import List

import pytest
from pydantic import BaseModel, Field

from stickler import ComparableField, StructuredModel


class Invoice(StructuredModel):
    items: List["Line"] = ComparableField(default_factory=list)


class Line(BaseModel):
    sku: str
    qty: int


Invoice.model_rebuild()

_exported = {}
Invoice.model_fields["items"].json_schema_extra(_exported)


class RebuiltInvoice(StructuredModel):
    items: List["Line"] = Field(
        default_factory=list,
        json_schema_extra={"x-comparison": _exported["x-comparison"]},
    )


RebuiltInvoice.model_rebuild()

GT = [Line(sku="A-1", qty=2), Line(sku="B-7", qty=1)]


def test_identical_lists_score_one_after_the_rebuild():
    """Before the fix the rebuilt field kept Levenshtein and scored 0.0."""
    original = Invoice(items=GT).compare_with(Invoice(items=GT))["overall_score"]
    rebuilt = RebuiltInvoice(items=GT).compare_with(RebuiltInvoice(items=GT))[
        "overall_score"
    ]
    assert original == pytest.approx(1.0)
    assert rebuilt == pytest.approx(1.0)


def test_rebuilt_comparator_matches_the_original():
    original = Invoice._get_comparison_info("items")
    rebuilt = RebuiltInvoice._get_comparison_info("items")
    assert type(original.comparator).__name__ == "ANLSStarComparator"
    assert type(rebuilt.comparator) is type(original.comparator)
