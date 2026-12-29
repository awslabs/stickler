"""The per-field rows ``print_confusion_matrix`` prints for a single document."""

from typing import Any, Dict, List

import pytest

from stickler import ComparableField, StructuredModel
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
    BulkStructuredModelEvaluator,
)
from stickler.structured_object_evaluator.utils.pretty_print import (
    print_confusion_matrix,
    print_confusion_matrix_html,
)


class _Item(StructuredModel):
    sku: str = ComparableField(threshold=0.9)


class _Order(StructuredModel):
    age: int = ComparableField(threshold=0.9)
    items: List[_Item]
    name: str = ComparableField(threshold=0.9)
    tags: List[str]


GT = _Order(age=1, items=[_Item(sku="aaaa")], name="alice", tags=["a", "b"])
PRED = _Order(age=1, items=[_Item(sku="zzzz")], name="bob", tags=["a", "c"])

# name -> [TP, FP, TN, FN, FD]
EXPECTED = {
    "age": ["1", "0", "0", "0", "0"],
    "items": ["0", "1", "0", "0", "1"],
    "name": ["0", "1", "0", "0", "1"],
    "tags": ["1", "1", "0", "0", "1"],
}


def _rows(printed: str) -> Dict[str, List[str]]:
    """The count columns of each top-level field row, in print order."""
    table = printed.split("FIELD-LEVEL METRICS")[1].split("VISUALIZATION")[0]
    rows = {}
    for line in table.splitlines():
        cells = line.replace("{obj}", "").split()
        if cells and cells[0] in EXPECTED:
            rows[cells[0]] = cells[1:6]
    return rows


def _compare(**kwargs: Any) -> Dict[str, Any]:
    return GT.compare_with(PRED, include_confusion_matrix=True, **kwargs)


@pytest.mark.parametrize("evaluator_format", [False, True])
def test_field_rows_show_each_fields_counts(evaluator_format, capsys):
    print_confusion_matrix(_compare(evaluator_format=evaluator_format))
    assert _rows(capsys.readouterr().out) == EXPECTED


def test_single_document_rows_match_the_bulk_rows(capsys):
    evaluator = BulkStructuredModelEvaluator(_Order)
    evaluator.update(GT, PRED)
    print_confusion_matrix(evaluator.compute())
    assert _rows(capsys.readouterr().out) == EXPECTED


def test_a_standard_result_sorts_by_a_metric(capsys):
    print_confusion_matrix(_compare(), sort_by="f1")
    assert list(_rows(capsys.readouterr().out)) == ["age", "tags", "items", "name"]


def test_the_html_variant_shows_the_same_counts():
    assert _rows(print_confusion_matrix_html(_compare())) == EXPECTED
