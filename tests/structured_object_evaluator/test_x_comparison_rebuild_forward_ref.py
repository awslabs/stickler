"""A forward-referenced list of plain models scores the same after the rebuild.

Kept in its own module because the annotation must name a class defined
*after* the model, at module level, so the object-grade substitution that
`StructuredModel` performs at class definition cannot see it and the read-time
one in `ConfigurationHelper.get_comparison_info` has to act instead (#432).
"""

from typing import List

import pytest
from pydantic import BaseModel, Field

from stickler import ComparableField, StructuredModel


class Invoice(StructuredModel):
    items: List["Line"] = ComparableField(default_factory=list)


class ClippedInvoice(StructuredModel):
    items: List["Line"] = ComparableField(
        default_factory=list, clip_under_threshold=True
    )


class Line(BaseModel):
    sku: str
    qty: int


Invoice.model_rebuild()
ClippedInvoice.model_rebuild()

_exported = {}
Invoice.model_fields["items"].json_schema_extra(_exported)


class RebuiltInvoice(StructuredModel):
    items: List["Line"] = Field(
        default_factory=list,
        json_schema_extra={"x-comparison": _exported["x-comparison"]},
    )


RebuiltInvoice.model_rebuild()

GT = [Line(sku="A-1", qty=2), Line(sku="B-7", qty=1)]


@pytest.mark.parametrize(
    "pred",
    [
        pytest.param(GT, id="identical"),
        pytest.param([Line(sku="A-1", qty=2), Line(sku="C-9", qty=5)], id="partial"),
    ],
)
def test_rebuilt_forward_referenced_list_scores_as_the_original(pred):
    original = Invoice(items=GT).compare_with(Invoice(items=pred))["overall_score"]
    rebuilt = RebuiltInvoice(items=GT).compare_with(RebuiltInvoice(items=pred))[
        "overall_score"
    ]
    assert rebuilt == pytest.approx(original)


def test_identical_lists_score_one_after_the_rebuild():
    """Before the fix the rebuilt field kept Levenshtein and scored 0.0."""
    assert RebuiltInvoice(items=GT).compare_with(RebuiltInvoice(items=GT))[
        "overall_score"
    ] == pytest.approx(1.0)


def test_rebuilt_comparator_and_clip_match_the_original():
    original = Invoice._get_comparison_info("items")
    rebuilt = RebuiltInvoice._get_comparison_info("items")
    assert type(rebuilt.comparator) is type(original.comparator)
    assert rebuilt.clip_under_threshold == original.clip_under_threshold


_clipped = {}
ClippedInvoice.model_fields["items"].json_schema_extra(_clipped)


class RebuiltClippedInvoice(StructuredModel):
    items: List["Line"] = Field(
        default_factory=list,
        json_schema_extra={"x-comparison": _clipped["x-comparison"]},
    )


RebuiltClippedInvoice.model_rebuild()


def test_a_declared_clip_survives_the_rebuild():
    """ANLS* turns clipping off by default, never over a declared True."""
    assert ClippedInvoice._get_comparison_info("items").clip_under_threshold is True
    rebuilt = RebuiltClippedInvoice._get_comparison_info("items")
    assert type(rebuilt.comparator).__name__ == "ANLSStarComparator"
    assert rebuilt.clip_under_threshold is True
