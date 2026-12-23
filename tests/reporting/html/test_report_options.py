"""``ReportConfig.image_thumbnail_size`` and ``generate_report(model_schema=)``.

Built from real evaluations: the point is that the threshold on the page is the
one the comparison applied, which a patched extractor could not show.
"""

import re
from typing import ClassVar, List, Optional

import pytest
from bs4 import BeautifulSoup

from stickler import ComparableField, StructuredModel
from stickler.comparators.base import BaseComparator
from stickler.reporting.html.html_reporter import EvaluationHTMLReporter
from stickler.reporting.html.report_config import ReportConfig
from stickler.reporting.html.utils import DataExtractor
from stickler.reporting.html.visualization_engine import VisualizationEngine
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
    BulkStructuredModelEvaluator,
)


class _PredictionIsTheScore(BaseComparator):
    def _compare(self, a, b):
        return float(b)


class _Item(StructuredModel):
    match_threshold: ClassVar[float] = 0.8
    score: float = ComparableField(
        comparator=_PredictionIsTheScore(), threshold=0.1, clip_under_threshold=False
    )


class _Order(StructuredModel):
    match_threshold: ClassVar[float] = 0.35
    explicit: float = ComparableField(comparator=_PredictionIsTheScore(), threshold=0.625)
    bare: str
    nested: _Item = ComparableField(threshold=0.6)
    bare_nested: _Item
    items: List[_Item]
    weighted_items: List[_Item] = ComparableField(weight=2.0)
    optional_items: Optional[List[Optional[_Item]]] = None
    values: List[float] = ComparableField(comparator=_PredictionIsTheScore(), threshold=0.45)


def _order(score):
    item = _Item(score=score)
    return _Order(
        explicit=score,
        bare="a",
        nested=item,
        bare_nested=item,
        items=[item],
        weighted_items=[item],
        optional_items=[item],
        values=[score],
    )


def _bulk(jsonl=None):
    evaluator = BulkStructuredModelEvaluator(
        _Order, individual_results_jsonl=str(jsonl) if jsonl else None
    )
    evaluator.update(_order(1.0), _order(1.0), doc_id="d1")
    return evaluator.compute()


def _page(tmp_path, results, config=None, **kwargs):
    out = tmp_path / "report.html"
    result = EvaluationHTMLReporter().generate_report(results, str(out), config=config, **kwargs)
    assert result.success, result.errors
    return re.sub(r"Generated on [^<]*", "", out.read_text(encoding="utf-8"))


def _thresholds(page):
    """Field name -> the text of its chart row, after the label."""
    return {
        bar.select_one(".field-label").text: " ".join(
            s.text for s in bar.select(".bar-value, .field-threshold")
        )
        for bar in BeautifulSoup(page, "html.parser").select(".field-bar")
    }


EXPECTED = {
    "explicit": 0.625,
    "bare": 0.35,
    "nested": 0.6,
    "nested.score": 0.1,
    "bare_nested.score": 0.1,
    "items": 0.8,
    "items.score": 0.1,
    "weighted_items": 0.8,
    "optional_items": 0.8,
    "optional_items.score": 0.1,
    "values": 0.45,
}


@pytest.mark.parametrize("with_jsonl", [False, True])
def test_each_field_shows_its_threshold_beside_its_score(tmp_path, with_jsonl):
    jsonl = tmp_path / "results.jsonl" if with_jsonl else None
    page = _page(
        tmp_path,
        _bulk(jsonl),
        model_schema=_Order,
        individual_results_jsonl_path=str(jsonl) if jsonl else None,
    )
    shown = _thresholds(page)
    assert shown["explicit"] == "1.000 (threshold 0.625)"
    assert shown["nested"] == "1.000 (threshold 0.60)"
    for name, threshold in EXPECTED.items():
        assert float(shown[name].split("threshold ")[1].rstrip(")")) == threshold, name


@pytest.mark.parametrize(
    "field",
    ["explicit", "nested", "bare_nested", "items", "weighted_items", "optional_items", "values"],
)
def test_the_threshold_shown_is_the_one_the_comparison_applies(field):
    """A value at the threshold matches, and one just below it does not."""
    threshold = DataExtractor.extract_applied_threshold(_Order, field)

    def is_match(score):
        result = _order(1.0).compare_with(_order(score), include_confusion_matrix=True)
        return result["confusion_matrix"]["fields"][field]["overall"]["tp"] == 1

    assert is_match(threshold)
    assert not is_match(threshold - 0.01)


def test_the_threshold_survives_selecting_a_document(tmp_path):
    """``main.js`` replaces the text of ``.bar-value``, so it cannot be in there."""
    soup = BeautifulSoup(_page(tmp_path, _bulk(), model_schema=_Order), "html.parser")
    assert soup.select(".field-threshold")
    assert not soup.select(".bar-value .field-threshold")


def test_a_report_without_model_schema_has_no_thresholds(tmp_path):
    assert "field-threshold" not in _page(tmp_path, _bulk())


@pytest.mark.parametrize("path", ["missing", "explicit.x", "items.missing", "", 3])
def test_a_field_that_is_not_in_the_schema_has_no_threshold(path):
    assert DataExtractor.extract_applied_threshold(_Order, path) is None


def test_a_field_without_a_threshold_leaves_its_cell_blank():
    chart = VisualizationEngine().generate_field_performance_chart(
        {"a": {"f1": 1.0}, "<b>": {"f1": 1.0}}, ReportConfig(), {"a": 0.9, "<b>": None}
    )
    assert _thresholds(chart) == {"a": "1.000 (threshold 0.90)", "<b>": "1.000 "}


def test_the_thumbnail_size_limits_gallery_images(tmp_path):
    image = tmp_path / "scan.png"
    image.write_bytes(b"image")

    def page(size):
        config = ReportConfig(image_thumbnail_size=size)
        return _page(tmp_path, {"overall": {}}, config, document_files={"d1": str(image)})

    small, large, full = page(10), page(900), page(None)
    assert ".image-item img { max-width: min(100%, 10px); }" in small
    assert ".image-item img { max-width: min(100%, 900px); }" in large
    assert "min(100%" not in full
