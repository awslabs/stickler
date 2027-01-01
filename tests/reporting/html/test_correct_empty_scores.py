"""A field that is correctly empty has no precision, recall or F1 to show (#915)."""

import json
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import pytest

from stickler import StructuredModel, evaluate
from stickler.reporting.html.html_reporter import EvaluationHTMLReporter
from stickler.reporting.html.report_config import ReportConfig
from stickler.reporting.html.visualization_engine import VisualizationEngine
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
    BulkStructuredModelEvaluator,
)

NODE = shutil.which("node")
ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "src/stickler/reporting/html/interactive/main.js"
HARNESS = Path(__file__).with_name("correct_empty_scores.cjs")


class _Person(StructuredModel):
    name: Optional[str] = None
    nick: Optional[str] = None


def _single(truth, prediction):
    return evaluate(truth, prediction)


def _bulk(truth, prediction):
    evaluator = BulkStructuredModelEvaluator(_Person)
    evaluator.update(truth, prediction, "doc")
    return evaluator.compute()


def _page(results, tmp_path):
    output = tmp_path / "report.html"
    report = EvaluationHTMLReporter().generate_report(results, str(output))
    assert report.success, report.errors
    return output.read_text(encoding="utf-8")


def _row(page, field):
    """The scores and counts of ``field``, without spaces between the tags."""
    page = page.split("<h2>Field Performance Analysis</h2>")[1]
    start = page.index(f"<td>{field}</td>")
    return "".join(line.strip() for line in page[start : page.index("</tr>", start)].splitlines())


@pytest.mark.parametrize("score", [_single, _bulk])
def test_a_correctly_empty_field_shows_a_dash_and_no_bar(score, tmp_path):
    page = _page(score(_Person(name="Ada"), _Person(name="Ada")), tmp_path)

    assert _row(page, "nick").startswith("<td>nick</td><td>-</td><td>-</td><td>-</td><td>0</td>")
    assert ">1.000</td>" in _row(page, "name")
    assert page.count('class="field-bar"') == 1


@pytest.mark.parametrize("score", [_single, _bulk])
def test_a_wrong_field_still_shows_zero(score, tmp_path):
    page = _page(score(_Person(name="Ada"), _Person(nick="Bo")), tmp_path)

    for field in ("name", "nick"):
        assert ">0.000</td>" in _row(page, field)
    assert page.count('class="field-bar"') == 2


@pytest.mark.parametrize("score", [_single, _bulk])
def test_the_summary_of_an_empty_document_shows_dashes(score, tmp_path):
    summary = _page(score(_Person(), _Person()), tmp_path)
    summary = summary.split("<h2>Executive Summary</h2>")[1].split('<div class="section">')[0]

    assert summary.count(">-</div>") == 3
    assert ">1.000</div>" in summary  # accuracy
    assert ">0.000</div>" not in summary


def test_scores_without_counts_are_shown_as_they_are():
    html = VisualizationEngine().generate_field_performance_table(
        {"name": {"cm_precision": 0.0, "cm_recall": 0.0, "cm_f1": 0.0}}, ReportConfig()
    )
    assert ">0.000</td>" in html


@pytest.mark.skipif(NODE is None, reason="main.js tests require Node.js")
@pytest.mark.parametrize(
    "prediction, shown",
    [
        (_Person(), ["-", "-", "-", "-", "-", "-", "1.000"]),
        (_Person(name="Ada"), ["0.000"] * 6 + ["0.500"]),
    ],
    ids=["correctly empty", "invented"],
)
def test_filtering_to_a_document_shows_the_same(prediction, shown):
    compared = _Person().compare_with(prediction, include_confusion_matrix=True, add_derived_metrics=True)
    data = json.dumps({"confusion_matrix": compared["confusion_matrix"]}, default=str)
    result = subprocess.run(
        [NODE, str(HARNESS), str(SCRIPT), data, json.dumps(shown)],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
