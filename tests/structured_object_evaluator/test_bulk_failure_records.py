"""Pin the bulk evaluator's document and accumulator failure output."""

import json
from unittest.mock import Mock

import pandas as pd
import pytest

from stickler.comparators.exact import ExactComparator
from stickler.reporting.html.html_reporter import EvaluationHTMLReporter
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
    BulkStructuredModelEvaluator,
)
from stickler.structured_object_evaluator.models.comparable_field import ComparableField
from stickler.structured_object_evaluator.models.structured_model import StructuredModel
from stickler.structured_object_evaluator.utils.pretty_print import print_non_matches


class RowItem(StructuredModel):
    """Minimal schema for DataFrame row failure tests."""

    name: str = ComparableField(comparator=ExactComparator(), threshold=1.0, weight=1.0)


@pytest.mark.parametrize("entry_point", ["update", "update_from_comparison_result"])
@pytest.mark.parametrize("elide_errors", [False, True])
def test_verbose_document_failure(entry_point, elide_errors, capsys, monkeypatch):
    evaluator = BulkStructuredModelEvaluator(
        verbose=True, elide_errors=elide_errors, accumulators=[]
    )
    capsys.readouterr()  # Discard initialization messages.
    failure = ValueError("document comparison failed")

    if entry_point == "update":
        gt_model = Mock(spec=StructuredModel)
        gt_model.compare_with.side_effect = failure
        evaluator.update(gt_model, Mock(spec=StructuredModel), doc_id="doc-1")
    else:
        monkeypatch.setattr(
            evaluator, "_accumulate_confusion_matrix", Mock(side_effect=failure)
        )
        evaluator.update_from_comparison_result({"confusion_matrix": {}}, "doc-1")

    captured = capsys.readouterr()
    assert (
        captured.out == "Error processing document doc-1: document comparison failed\n"
    )
    assert captured.err == ""
    assert evaluator._processed_count == 0
    assert evaluator._confusion_matrix["overall"]["fn"] == (0 if elide_errors else 1)
    if elide_errors:
        assert evaluator._errors == []
    else:
        assert evaluator._errors == [
            {
                "doc_id": "doc-1",
                "error": "document comparison failed",
                "error_type": "ValueError",
            }
        ]
        assert list(evaluator._errors[0]) == ["doc_id", "error", "error_type"]


@pytest.mark.parametrize("elide_errors", [False, True])
def test_evaluate_dataframe_records_failed_rows(elide_errors):
    df = pd.DataFrame(
        [
            {
                "doc_id": "good",
                "expected": '{"name": "a"}',
                "predicted": '{"name": "a"}',
            },
            {
                "doc_id": "bad-json",
                "expected": "{not json",
                "predicted": '{"name": "a"}',
            },
            {
                "doc_id": "bad-schema",
                "expected": '{"name": ["not a string"]}',
                "predicted": '{"name": "a"}',
            },
        ]
    )
    evaluator = BulkStructuredModelEvaluator(
        RowItem, elide_errors=elide_errors, accumulators=[]
    )

    result = evaluator.evaluate_dataframe(df)

    assert evaluator._processed_count == 1
    assert result.document_count == 1
    assert result.overall.tp == 1
    if elide_errors:
        assert result.errors == []
        assert result.overall.fn == 0
    else:
        assert [error["doc_id"] for error in result.errors] == [
            "bad-json",
            "bad-schema",
        ]
        assert [error["error_type"] for error in result.errors] == [
            "JSONDecodeError",
            "ValidationError",
        ]
        assert list(result.errors[0]) == ["doc_id", "error", "error_type"]
        assert result.overall.fn == 2


@pytest.mark.parametrize("elide_errors", [False, True])
def test_verbose_accumulator_failure(elide_errors, capsys):
    accumulator = Mock()
    accumulator.name = "broken"
    accumulator.accumulate.side_effect = RuntimeError("accumulator failed")
    evaluator = BulkStructuredModelEvaluator(
        verbose=True, elide_errors=elide_errors, accumulators=[accumulator]
    )
    capsys.readouterr()

    evaluator.update_from_comparison_result(
        {"confusion_matrix": {"overall": {"tp": 1}, "fields": {}}}, "doc-1"
    )

    captured = capsys.readouterr()
    assert captured.out == "Accumulator 'broken' failed on doc-1: accumulator failed\n"
    assert captured.err == ""
    assert evaluator._processed_count == 1
    assert evaluator._accumulator_errors == {"broken": 1}
    assert evaluator._confusion_matrix["overall"]["tp"] == 1
    assert evaluator._confusion_matrix["overall"]["fn"] == 0
    if elide_errors:
        assert evaluator._errors == []
    else:
        assert evaluator._errors == [
            {
                "doc_id": "doc-1",
                "error": "accumulator failed",
                "error_type": "RuntimeError",
                "accumulator": "broken",
            }
        ]
        assert list(evaluator._errors[0]) == [
            "doc_id",
            "error",
            "error_type",
            "accumulator",
        ]


@pytest.mark.parametrize("elide_errors", [False, True])
def test_a_failed_jsonl_write_counts_the_document_once(tmp_path, elide_errors):
    """It was counted as a match and then again as a false negative (#507)."""
    path = str(tmp_path / "missing" / "rows.jsonl")
    evaluator = BulkStructuredModelEvaluator(
        RowItem, elide_errors=elide_errors, individual_results_jsonl=path
    )

    returned = evaluator.update(RowItem(name="a"), RowItem(name="a"), "doc-1")
    result = evaluator.compute()

    assert returned is not None and returned.matched
    assert result.document_count == 1
    assert (result.overall.tp, result.overall.fn) == (1, 0)
    if elide_errors:
        assert result.errors == []
    else:
        (error,) = result.errors
        assert error["doc_id"] == "doc-1"
        assert error["error_type"] == "FileNotFoundError"
        assert error["jsonl"] == path


def test_reports_do_not_call_a_document_with_no_jsonl_row_uncompared(tmp_path, capsys):
    evaluator = BulkStructuredModelEvaluator(
        RowItem, individual_results_jsonl=str(tmp_path / "missing" / "rows.jsonl")
    )
    evaluator.update(RowItem(name="a"), RowItem(name="a"), "doc-1")
    result = evaluator.compute()
    page = tmp_path / "report.html"

    print_non_matches(result, use_color=False)
    EvaluationHTMLReporter().generate_report(result, str(page))

    assert "could not be compared" not in capsys.readouterr().out
    assert "<p>No non-matches found.</p>" in page.read_text(encoding="utf-8")


GOOD = {
    "confusion_matrix": {
        "overall": {"tp": 1, "fd": 1, "fp": 1},
        "fields": {"name": {"overall": {"tp": 1}, "threshold_applied_score": 1.0}},
    },
    "overall_score": 0.5,
    "non_matches": [{"field_path": "name"}],
}


@pytest.mark.parametrize(
    "broken",
    [
        {"confusion_matrix": None},
        {"confusion_matrix": {"overall": {"tp": 3}, "fields": ["not", "a", "dict"]}},
        {"confusion_matrix": {"overall": {"tp": float("nan")}}},
        {"non_matches": [{"field_path": "name"}, None]},
    ],
)
def test_a_malformed_result_adds_nothing_but_its_error(broken):
    """Its counts and rows stayed in the totals beside the error (#507)."""
    accumulator = Mock()
    accumulator.name = "probe"
    accumulator.get_state.return_value = {}
    evaluator = BulkStructuredModelEvaluator(
        RowItem,
        accumulators=[accumulator],
        document_non_matches=True,
        keep_documents=True,
    )
    evaluator.update_from_comparison_result(GOOD, "good")
    before = json.loads(json.dumps(evaluator.get_state()))
    rows = list(evaluator._non_matches)

    evaluator.update_from_comparison_result({**GOOD, **broken}, "broken")

    after = json.loads(json.dumps(evaluator.get_state()))
    assert [error["doc_id"] for error in after.pop("errors")] == ["broken"]
    before.pop("errors")
    before["confusion_matrix"]["overall"]["fn"] = 1
    assert after == before
    assert evaluator._non_matches == rows
    assert accumulator.accumulate.call_count == 1


def test_a_document_that_fails_while_counting_writes_no_jsonl_row(tmp_path, monkeypatch):
    path = tmp_path / "rows.jsonl"
    evaluator = BulkStructuredModelEvaluator(RowItem, individual_results_jsonl=str(path))
    monkeypatch.setattr(
        evaluator, "_accumulate_confusion_matrix", Mock(side_effect=ValueError("bad"))
    )

    assert evaluator.update(RowItem(name="a"), RowItem(name="a"), "doc-1") is None
    assert not path.exists()
