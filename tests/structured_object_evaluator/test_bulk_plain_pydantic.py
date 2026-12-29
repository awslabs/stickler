"""The bulk evaluator scores plain pydantic objects as evaluate() does."""

import datetime
import gc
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
    "schema",
    [Invoice, StructuredModel.from_pydantic(Invoice)],
    ids=["plain", "derived"],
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
    "schema",
    [Invoice, StructuredModel.from_pydantic(Invoice)],
    ids=["plain", "derived"],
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
            return (
                value.strip("$").replace(",", "") if isinstance(value, str) else value
            )

    def row(vendor):
        return json.dumps({"vendorName": vendor, "total": "$1,234.00"})

    frame = pd.DataFrame(
        [
            {"doc_id": "1", "expected": row("Acme"), "predicted": row("Acme")},
            {"doc_id": "2", "expected": row("Acme"), "predicted": row("Globex")},
        ]
    )
    result = BulkStructuredModelEvaluator(target_schema=Aliased).evaluate_dataframe(
        frame
    )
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
    assert {k: metrics[k] for k in ("tp", "fd")} == {
        k: expected[k] for k in ("tp", "fd")
    }
    assert metrics["fd"] == 1


@pytest.mark.parametrize("serialize_by_alias", [False, True])
def test_an_alias_on_the_structured_schema_does_not_blank_a_field(serialize_by_alias):
    class Doc(BaseModel):
        model_config = ConfigDict(serialize_by_alias=serialize_by_alias)
        vendor: str = Field(alias="vendorName")

    class DocEval(StructuredModel):
        vendor: str = ComparableField(alias="vendorName")

    for vendor, tp, fd in (("Acme", 1, 0), ("Zzzz", 0, 1)):
        bulk = BulkStructuredModelEvaluator(target_schema=DocEval)
        bulk.update(Doc(vendorName="Acme"), Doc(vendorName=vendor))
        result = bulk.compute()
        assert result.errors == []
        assert {k: result.metrics[k] for k in ("tp", "fd", "fa", "tn")} == {
            "tp": tp,
            "fd": fd,
            "fa": 0,
            "tn": 0,
        }


def test_a_nested_structured_model_keeps_its_aliased_and_excluded_fields():
    class Party(StructuredModel):
        name: str = ComparableField(alias="partyName")
        token: Optional[str] = ComparableField(default=None, exclude=True)

    class Doc(BaseModel):
        party: Party

    def doc(name, token):
        return Doc(party=Party(partyName=name, token=token))

    for pred in (doc("a", "t"), doc("a", "zzz"), doc("zzz", "t")):
        bulk = BulkStructuredModelEvaluator(
            target_schema=StructuredModel.from_pydantic(Doc)
        )
        result = bulk.update(doc("a", "t"), pred)
        expected = stickler.evaluate(doc("a", "t"), pred)
        assert result.confusion_matrix == expected.confusion_matrix
        assert result.field_scores == expected.field_scores


class HandWritten(StructuredModel):
    invoice_id: Optional[str] = ComparableField(default=None)


class ExtendedInvoiceEval(StructuredModel.from_pydantic(Invoice)):
    pass


@pytest.mark.parametrize(
    "schema",
    [Invoice, StructuredModel.from_pydantic(Invoice), ExtendedInvoiceEval, HandWritten],
    ids=["plain", "derived", "derived-subclass", "hand-written"],
)
@pytest.mark.parametrize("sides", ["both", "prediction", "ground-truth", "missing"])
def test_an_unrelated_class_raises_against_every_schema(schema, sides):
    bulk = BulkStructuredModelEvaluator(target_schema=schema)
    reply = Reply(output=_invoice())
    scored = _invoice() if schema is Invoice else schema(**_invoice().model_dump())
    gt, pred = {
        "both": (reply, reply),
        "prediction": (scored, reply),
        "ground-truth": (reply, scored),
        "missing": (None, reply),
    }[sides]
    with pytest.raises(TypeError, match="Reply.*(Invoice|HandWritten)"):
        bulk.update(gt, pred)
    assert bulk.compute().document_count == 0


def test_a_class_that_shares_only_some_fields_with_a_derived_schema_raises():
    class Envelope(BaseModel):
        invoice_id: str
        payload: Invoice

    envelope = Envelope(invoice_id="INV-1", payload=_invoice())
    bulk = BulkStructuredModelEvaluator(
        target_schema=StructuredModel.from_pydantic(Invoice)
    )
    with pytest.raises(TypeError, match="Envelope.*Invoice"):
        bulk.update(envelope, envelope)


def test_update_returns_what_evaluate_returns():
    gt, pred = _invoice(), _invoice()
    pred.vendor_name = "Globex"
    result = BulkStructuredModelEvaluator(target_schema=Invoice).update(gt, pred)
    expected = stickler.evaluate(gt, pred)
    assert result.failures == expected.failures != []
    assert result.non_matches == expected.non_matches


@pytest.mark.parametrize("alias", [None, "vendorName"])
def test_a_value_with_a_confidence_is_unwrapped(alias):
    class Answer(BaseModel):
        value: str
        confidence: float

    class Doc(BaseModel):
        vendor: Answer

    class DocEval(StructuredModel):
        vendor: str = ComparableField(alias=alias)

    def doc(value, confidence):
        return Doc(vendor=Answer(value=value, confidence=confidence))

    bulk = BulkStructuredModelEvaluator(target_schema=DocEval)
    bulk.update(doc("Acme", 1.0), doc("Acme", 0.9))
    bulk.update(doc("Acme", 1.0), doc("Zzzz", 0.2))
    result = bulk.compute()
    assert result.errors == []
    assert (result.metrics["tp"], result.metrics["fd"]) == (1, 1)
    assert result.confidence_metrics["overall"]["auroc"]["value"] == 1.0


@pytest.mark.parametrize("derived", [False, True], ids=["schema", "subclass"])
def test_a_derived_schema_can_be_sent_to_a_worker(derived):
    """cloudpickle copies a generated class, and a bare weakref does not pickle."""
    cloudpickle = pytest.importorskip("joblib.externals.cloudpickle")

    class Local(BaseModel):
        invoice_id: Optional[str] = None

    schema = StructuredModel.from_pydantic(Local)
    if derived:
        schema = type("Sub", (schema,), {})
    copy, source = cloudpickle.loads(cloudpickle.dumps((schema, Local)))
    row = {"invoice_id": "INV-1"}
    assert copy.from_json(row).compare_with(copy.from_json(row))["overall_score"] == 1.0

    # The copy still knows its source, so an unrelated class is still refused.
    evaluator = BulkStructuredModelEvaluator(target_schema=copy)
    evaluator.update(source(**row), source(**row), "d")
    with pytest.raises(TypeError, match="not related to Local"):
        item = Item(sku="a", quantity=1)
        evaluator.update(item, item, "e")


def test_a_derived_schema_outlives_its_source_in_a_worker():
    cloudpickle = pytest.importorskip("joblib.externals.cloudpickle")

    class Local(BaseModel):
        invoice_id: Optional[str] = None

    copy = cloudpickle.loads(cloudpickle.dumps(StructuredModel.from_pydantic(Local)))
    gc.collect()
    evaluator = BulkStructuredModelEvaluator(target_schema=copy)
    evaluator.update(Local(invoice_id="INV-1"), Local(invoice_id="INV-1"), "d")
    assert evaluator.compute().metrics["cm_f1"] == 1.0


def test_extra_keys_count_as_fields_of_a_hand_written_schema():
    class Loose(BaseModel):
        model_config = ConfigDict(extra="allow")

    evaluator = BulkStructuredModelEvaluator(target_schema=HandWritten)
    evaluator.update(Loose(invoice_id="INV-1"), Loose(invoice_id="INV-1"), "d")
    assert evaluator.compute().metrics["cm_f1"] == 1.0
    with pytest.raises(TypeError, match="no field in common"):
        evaluator.update(Loose(other="x"), Loose(other="x"), "e")
