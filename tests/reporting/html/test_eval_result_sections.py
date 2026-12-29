"""The summary and field sections of a report built from one `EvalResult` (#884)."""

from typing import List, Optional

import pytest

from stickler import StructuredModel, evaluate
from stickler.reporting.html.html_reporter import EvaluationHTMLReporter
from stickler.reporting.html.report_config import ReportConfig
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
    BulkStructuredModelEvaluator,
)


class _Address(StructuredModel):
    city: str
    zip_code: str


class _Line(StructuredModel):
    sku: str
    quantity: int


class _Order(StructuredModel):
    order_id: str
    address: Optional[_Address] = None
    lines: List[_Line] = []
    tags: List[str] = []


def _order(city="Rome", quantity=1, tag="b"):
    return _Order(
        order_id="A1",
        address=_Address(city=city, zip_code="00100"),
        lines=[_Line(sku="x", quantity=quantity), _Line(sku="y", quantity=2)],
        tags=["a", tag],
    )


def _sections(results, tmp_path, name):
    """The report's executive summary and field analysis, as HTML."""
    output = tmp_path / f"{name}.html"
    config = ReportConfig(include_non_matches=False)
    report = EvaluationHTMLReporter().generate_report(results, str(output), config=config)
    assert report.success, report.errors
    page = output.read_text(encoding="utf-8")

    def section(title):
        return page.split(f"<h2>{title}</h2>")[1].split('<div class="section">')[0]

    return section("Executive Summary"), section("Field Performance Analysis")


@pytest.mark.parametrize(
    "truth, prediction",
    [
        (_order(), _order()),
        (_order(), _order(city="Oslo", quantity=9, tag="z")),
        # `address.city` and `lines.sku` are never compared, so they get no row
        (_Order(order_id="A1"), _Order(order_id="A1")),
        (_order(), _Order(order_id="B2")),
    ],
    ids=["all match", "nested, list and scalar misses", "empty", "missing"],
)
def test_one_eval_result_shows_what_a_bulk_report_of_it_shows(
    tmp_path, truth, prediction
):
    evaluator = BulkStructuredModelEvaluator(_Order)
    evaluator.update(truth, prediction, "doc")

    single = _sections(evaluate(truth, prediction), tmp_path, "single")
    bulk = _sections(evaluator.compute(), tmp_path, "bulk")

    assert single == bulk


def test_the_sections_hold_the_scores_and_every_field(tmp_path):
    result = evaluate(_order(), _order(city="Oslo"))

    summary, fields = _sections(result, tmp_path, "report")

    assert f"{result.overall.f1:.3f}" in summary
    assert "No field data available" not in fields
    for path in ("order_id", "address", "address.city", "lines.sku", "tags"):
        assert path in fields
