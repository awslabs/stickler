"""The bulk evaluator scores plain pydantic objects as evaluate() does."""

import datetime
from typing import List, Optional

import pytest
from pydantic import BaseModel

import stickler
from stickler import StructuredModel
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
    BulkStructuredModelEvaluator,
)


class Item(BaseModel):
    sku: str
    quantity: int


class Invoice(BaseModel):
    invoice_id: str
    vendor_name: str
    issued: datetime.date
    total: float
    notes: Optional[str] = None
    items: List[Item] = []


def _invoice(**changes):
    values = {
        "invoice_id": "INV-1",
        "vendor_name": "Acme Corporation",
        "issued": datetime.date(2024, 3, 15),
        "total": 10.0,
        "items": [Item(sku="A", quantity=1), Item(sku="B", quantity=2)],
    }
    return Invoice(**{**values, **changes})


PAIRS = [
    (_invoice(), _invoice()),
    (_invoice(), _invoice(vendor_name="Acme Corp", total=99.0)),
    (_invoice(notes="Net 30"), _invoice(items=[Item(sku="B", quantity=2)])),
]


@pytest.mark.parametrize(
    "schema", [Invoice, StructuredModel.from_pydantic(Invoice)], ids=["plain", "derived"]
)
def test_scores_equal_evaluate(schema):
    bulk = BulkStructuredModelEvaluator(target_schema=schema)
    bulk.update_batch([(gt, pred, str(i)) for i, (gt, pred) in enumerate(PAIRS)])
    result = bulk.compute()
    singles = [stickler.evaluate(gt, pred) for gt, pred in PAIRS]

    assert result.errors == []
    assert result.document_count == len(PAIRS)
    assert result.metrics["weighted_overall_score"] == pytest.approx(
        sum(r.overall_score for r in singles) / len(singles)
    )
    for count in ("tp", "fd", "fa", "fn", "tn"):
        assert result.metrics[count] == sum(getattr(r.overall, count) for r in singles)


def test_state_keeps_the_plain_class_name():
    state = BulkStructuredModelEvaluator(target_schema=Invoice).get_state()
    assert state["target_schema"] == "Invoice"


@pytest.mark.parametrize("bad", [{"invoice_id": "INV-1"}, "{}", [1]])
def test_an_input_that_is_not_a_model_raises(bad):
    bulk = BulkStructuredModelEvaluator(target_schema=Invoice)
    with pytest.raises(TypeError, match=r"pred_model .*Invoice\.model_validate"):
        bulk.update(_invoice(), bad)
    with pytest.raises(TypeError, match="gt_model"):
        bulk.update(bad, _invoice())
    assert bulk.compute().document_count == 0


def test_a_plain_model_without_a_schema_raises():
    with pytest.raises(TypeError, match="target_schema=Invoice"):
        BulkStructuredModelEvaluator().update(_invoice(), _invoice())


def test_a_missing_prediction_is_still_scored():
    bulk = BulkStructuredModelEvaluator(target_schema=Invoice)
    bulk.update(_invoice(), None)
    result = bulk.compute()
    assert result.errors == []
    assert result.metrics["cm_recall"] == 0.0
    assert result.metrics["fn"] > 0
