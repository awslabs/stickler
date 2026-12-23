"""The bulk evaluator scores plain pydantic objects as evaluate() does."""

import datetime
import json
from typing import List, Optional

import pytest
from pydantic import BaseModel, ConfigDict, Field, field_validator

import stickler
from stickler import ComparableField, StructuredModel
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


class Reply(BaseModel):
    output: Invoice


@pytest.mark.parametrize(
    "schema", [Invoice, StructuredModel.from_pydantic(Invoice)], ids=["plain", "derived"]
)
def test_an_unrelated_class_raises(schema):
    bulk = BulkStructuredModelEvaluator(target_schema=schema)
    with pytest.raises(TypeError, match="Reply.*Invoice"):
        bulk.update(_invoice(), Reply(output=_invoice()))
    assert bulk.compute().document_count == 0


def test_a_related_class_is_scored():
    class DetailedInvoice(Invoice):
        source: str = "scan"

    for schema in (Invoice, DetailedInvoice):
        bulk = BulkStructuredModelEvaluator(target_schema=schema)
        bulk.update(_invoice(), DetailedInvoice(**_invoice().model_dump()))
        result = bulk.compute()
        assert result.errors == []
        assert result.document_count == 1


def test_dataframe_rows_follow_the_plain_class():
    pd = pytest.importorskip("pandas")

    class Aliased(BaseModel):
        vendor: Optional[str] = Field(default=None, alias="vendorName")
        total: float

        @field_validator("total", mode="before")
        @classmethod
        def _parse(cls, value):
            return value.strip("$").replace(",", "") if isinstance(value, str) else value

    def row(vendor):
        return json.dumps({"vendorName": vendor, "total": "$1,234.00"})

    frame = pd.DataFrame(
        [
            {"doc_id": "1", "expected": row("Acme"), "predicted": row("Acme")},
            {"doc_id": "2", "expected": row("Acme"), "predicted": row("Globex")},
        ]
    )
    result = BulkStructuredModelEvaluator(target_schema=Aliased).evaluate_dataframe(frame)
    assert result.errors == []
    assert result.document_count == 2
    assert (result.metrics["tp"], result.metrics["fd"]) == (3, 1)


@pytest.mark.parametrize("derived", [False, True])
def test_a_serialization_alias_does_not_blank_a_field(derived):
    class Doc(BaseModel):
        model_config = ConfigDict(serialize_by_alias=True)
        vendor: Optional[str] = Field(default=None, alias="vendorName")

    schema = StructuredModel.from_pydantic(Doc) if derived else Doc
    bulk = BulkStructuredModelEvaluator(target_schema=schema)
    bulk.update(Doc(vendorName="Acme"), Doc(vendorName="Zzzz"))
    assert (bulk.compute().metrics["fd"], bulk.compute().metrics["tn"]) == (1, 0)


def test_an_excluded_field_is_left_out():
    class Doc(BaseModel):
        value: str
        reasoning: str = Field(exclude=True)

    bulk = BulkStructuredModelEvaluator(target_schema=Doc)
    bulk.update(Doc(value="a", reasoning="x"), Doc(value="a", reasoning="y"))
    result = bulk.compute()
    assert result.errors == []
    assert result.metrics["cm_f1"] == 1.0
    assert "reasoning" not in result.field_metrics


def test_a_nested_structured_model_scores_as_in_evaluate():
    class Party(StructuredModel):
        name: str = ComparableField()
        token: Optional[str] = ComparableField(default=None, exclude=True)

    class Doc(BaseModel):
        party: Party

    gt, pred = (Doc(party=Party(name="a", token=t)) for t in ("abc", "xyz"))
    bulk = BulkStructuredModelEvaluator(target_schema=Doc)
    bulk.update(gt, pred)
    expected = stickler.evaluate(gt, pred).confusion_matrix["overall"]
    metrics = bulk.compute().metrics
    assert {k: metrics[k] for k in ("tp", "fd")} == {k: expected[k] for k in ("tp", "fd")}
    assert metrics["fd"] == 1
