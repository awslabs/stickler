"""``failures`` reads an empty string or dict as absent, as the counts do.

The counts treated ``""`` against ``None`` as a true negative, but the rows
behind ``failures`` called it a false negative, so a document that matched
listed a mistake. Confidence metrics read the same rows and took a correctly
empty field for an error.
"""

from typing import Any, Dict, List, Optional

import pytest
from pydantic import BaseModel

import stickler
from stickler import StructuredModel
from stickler.structured_object_evaluator.models.confidence.calculator import (
    ConfidenceCalculator,
)

FN = "false negative (unmatched ground truth)"
FA = "false alarm (unmatched prediction)"


class Row(BaseModel):
    sku: str = "A1"
    qty: int = 2
    price: float = 3.5
    note: Optional[str] = None


class Doc(BaseModel):
    doc_id: str = "D1"
    note: Optional[str] = None
    extra: Optional[Dict[str, Any]] = None
    rows: List[Row] = []


@pytest.mark.parametrize("in_a_row", [False, True])
@pytest.mark.parametrize(
    "gt, pred, count, reason",
    [
        ("", None, "tn", None),
        (None, "", "tn", None),
        ("", "", "tn", None),
        ("late", "", "fn", FN),
        ("late", None, "fn", FN),
        ("", "late", "fa", FA),
        (None, "late", "fa", FA),
        ("late", "late", "tp", None),
    ],
)
def test_failures_agree_with_the_counts(in_a_row, gt, pred, count, reason):
    if in_a_row:
        result = stickler.evaluate(Doc(rows=[Row(note=gt)]), Doc(rows=[Row(note=pred)]))
        path, key = "rows.note", "rows[0].note"
    else:
        result = stickler.evaluate(Doc(note=gt), Doc(note=pred))
        path = key = "note"

    assert getattr(result.fields[path].overall, count) == 1
    listed = [(row.expected_key, row.reason) for row in result.failures]
    assert listed == ([(key, reason)] if reason else [])


@pytest.mark.parametrize(
    "gt, pred, reason",
    [
        ({}, None, None),
        (None, {}, None),
        ({"a": 1}, {}, FN),
        ({}, {"a": 1}, FA),
    ],
)
def test_an_empty_dict_is_absent(gt, pred, reason):
    result = stickler.evaluate(Doc(extra=gt), Doc(extra=pred))
    assert [row.reason for row in result.failures] == ([reason] if reason else [])


def test_the_printed_report_lists_no_failure_for_an_empty_field():
    report = str(stickler.evaluate(Doc(note=""), Doc(note=None)))
    assert "false negative" not in report


@pytest.mark.parametrize("empty", ["", None])
def test_confidence_counts_a_correctly_empty_field_as_right(empty):
    class Invoice(StructuredModel):
        total: str
        po_number: Optional[str] = None

    gt = Invoice(total="10", po_number=None if empty == "" else "")
    pred = Invoice.from_json(
        {
            "total": {"_value": "99", "_confidence": 0.2},
            "po_number": {"_value": empty, "_confidence": 0.9},
        }
    )
    result = gt.compare_with(pred, document_field_comparisons=True)
    pairs = ConfidenceCalculator().extract_keyed_pairs(result, pred)
    assert [pair.is_match for pair in pairs["po_number"]] == [True]
    assert [pair.is_match for pair in pairs["total"]] == [False]
