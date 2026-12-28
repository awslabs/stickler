"""The HTML report must not announce success over a document it has no records for.

Every other test in this directory mocks `DataExtractor.extract_non_matches`, so none of
them can see the defect in #411: the conflation happened at the boundary between a real
`compare_with()` dict and the extractor, and a mocked return value replaces exactly that
boundary. These tests drive the real objects end to end.
"""

from typing import Optional

import pytest

from stickler import EvalResult, evaluate
from stickler.reporting.html.html_reporter import EvaluationHTMLReporter
from stickler.reporting.html.report_config import ReportConfig
from stickler.reporting.html.section_generator import SectionGenerator
from stickler.reporting.html.utils.data_extractors import DataExtractor
from stickler.reporting.html.visualization_engine import VisualizationEngine
from stickler.structured_object_evaluator import StructuredModel
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
    BulkStructuredModelEvaluator,
)
from stickler.structured_object_evaluator.models.comparable_field import ComparableField


class _Person(StructuredModel):
    name: Optional[str] = ComparableField(default=None)
    city: Optional[str] = ComparableField(default=None)


def _section(results) -> str:
    return SectionGenerator(results, VisualizationEngine()).generate_non_matches(
        ReportConfig()
    )


def _wrong_pair():
    """Ground truth and a prediction whose `name` scores 0.0."""
    return _Person(name="Ada", city="London"), _Person(name="Grace", city="London")


def test_a_default_comparison_dict_is_not_reported_as_clean():
    """The #411 reproduction: no `non_matches` key, one field at 0.0."""
    gt, pred = _wrong_pair()
    results = gt.compare_with(pred, include_confusion_matrix=True)

    assert "non_matches" not in results
    assert results["field_scores"]["name"] == 0.0

    html = _section(results)

    assert "No non-matches found" not in html
    assert "document_non_matches=True" in html
    assert "load_state()" not in html  # a single comparison has no state


def test_a_comparison_dict_with_records_lists_them():
    """The records path still works when they were requested."""
    gt, pred = _wrong_pair()
    results = gt.compare_with(
        pred, include_confusion_matrix=True, document_non_matches=True
    )

    assert len(results["non_matches"]) == 1

    html = _section(results)

    assert "Found 1 non-matches." in html
    assert "name" in html


def test_a_clean_document_with_records_requested_is_a_success():
    """An empty record list is the one case that may claim success."""
    same = _Person(name="Ada", city="London")
    results = same.compare_with(
        same, include_confusion_matrix=True, document_non_matches=True
    )

    assert results["non_matches"] == []

    assert "<p>No non-matches found.</p>" in _section(results)


def test_a_bulk_result_without_records_is_not_reported_as_clean():
    """`ProcessEvaluation.non_matches` is None when the evaluator skipped records."""
    gt, pred = _wrong_pair()
    evaluator = BulkStructuredModelEvaluator(
        target_schema=_Person, document_non_matches=False
    )
    evaluator.update(gt, pred)
    results = evaluator.compute()

    assert results.non_matches is None
    assert DataExtractor.extract_non_matches(results) is None

    html = _section(results)

    assert "No non-matches found" not in html
    assert "document_non_matches=True" in html
    assert "load_state()" in html


def test_a_bulk_result_with_records_lists_them():
    """The bulk counterpart of the records path."""
    gt, pred = _wrong_pair()
    evaluator = BulkStructuredModelEvaluator(target_schema=_Person)
    evaluator.update(gt, pred)
    results = evaluator.compute()

    assert results.non_matches

    assert "No non-matches found" not in _section(results)
    assert "document_non_matches=True" not in _section(results)


def test_an_evaluator_format_dict_without_records_says_so():
    """Its `non_matches` key is absent, so the report says "not collected" (#608).

    Through 1.0.x it carried a `[]` placeholder that read as "No non-matches
    found" over a document with a wrong field (#413).
    """
    gt, pred = _wrong_pair()
    results = gt.compare_with(pred, evaluator_format=True)

    assert "non_matches" not in results
    assert DataExtractor.extract_non_matches(results) is None

    section = _section(results)
    assert "No non-matches found" not in section
    assert "document_non_matches=True" in section


def test_an_evaluator_format_dict_with_empty_records_is_a_success():
    """Requested and none produced: the evaluator-format `[]` still means clean."""
    same = _Person(name="Ada", city="London")
    results = same.compare_with(same, evaluator_format=True, document_non_matches=True)

    assert DataExtractor.extract_non_matches(results) == []

    assert "<p>No non-matches found.</p>" in _section(results)


def _report_page(results, tmp_path) -> str:
    from stickler.reporting.html.html_reporter import EvaluationHTMLReporter

    path = tmp_path / "report.html"
    EvaluationHTMLReporter().generate_report(results, str(path))
    return path.read_text(encoding="utf-8")


def test_the_full_report_says_a_default_dict_without_records_was_not_collected(
    tmp_path,
):
    """The #411 rule still holds for the default `compare_with()` dict."""
    same = _Person(name="Ada", city="London")
    page = _report_page(
        same.compare_with(same, include_confusion_matrix=True), tmp_path
    )

    assert "No non-matches found" not in page
    assert "No non-match records in these results." in page


def test_the_full_report_says_a_collected_empty_list_is_clean(tmp_path):
    same = _Person(name="Ada", city="London")
    results = same.compare_with(same, evaluator_format=True, document_non_matches=True)

    page = _report_page(results, tmp_path)

    assert "<p>No non-matches found.</p>" in page
    assert "No non-match records in these results." not in page


def test_an_eval_result_reports_its_non_matches(tmp_path):
    """An `EvalResult` was refused, and its `raw` alone would omit the records (#425)."""
    output = tmp_path / "report.html"

    report = EvaluationHTMLReporter().generate_report(
        evaluate(*_wrong_pair()), str(output)
    )

    assert report.success, report.errors
    html = output.read_text(encoding="utf-8")
    assert "Found 1 non-matches." in html
    assert "Ada" in html
    assert "Grace" in html


@pytest.mark.parametrize("doc_id", ["inv-7", 0])
def test_an_eval_result_names_its_document_on_each_non_match(tmp_path, doc_id):
    """The Document column said "N/A" for a result that has a `doc_id`."""
    result = evaluate(*_wrong_pair(), doc_id=doc_id)
    output = tmp_path / "report.html"

    report = EvaluationHTMLReporter().generate_report(result, str(output))

    assert report.success, report.errors
    html = output.read_text(encoding="utf-8")
    assert f"<td>{doc_id}</td>" in html
    assert "<td>N/A</td>" not in html
    assert "doc_id" not in result.non_matches[0]  # the result is left alone


def test_a_clean_eval_result_is_a_success(tmp_path):
    same = _Person(name="Ada", city="London")
    output = tmp_path / "report.html"

    report = EvaluationHTMLReporter().generate_report(evaluate(same, same), str(output))

    assert report.success, report.errors
    assert "No non-matches found" in output.read_text(encoding="utf-8")


def test_an_eval_result_loaded_from_json_says_why_it_cannot_be_reported(tmp_path):
    """A saved result has no comparison, so the report fails with that reason."""
    saved = evaluate(*_wrong_pair()).model_dump_json()
    output = tmp_path / "report.html"

    report = EvaluationHTMLReporter().generate_report(
        EvalResult.model_validate_json(saved), str(output)
    )

    assert not report.success
    assert "loaded from JSON" in report.errors[0]
    assert not output.exists()
