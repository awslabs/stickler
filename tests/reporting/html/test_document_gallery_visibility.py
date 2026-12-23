"""The document gallery must be reachable in every report that contains it.

``style.css`` hides ``.document-gallery`` unless it also has the ``visible``
class, and ``main.js``, which adds that class for a selected document, is only
embedded when there are per-document results.
"""

import json

import pytest
from bs4 import BeautifulSoup

from stickler.reporting.html.html_reporter import EvaluationHTMLReporter
from stickler.reporting.html.report_config import ReportConfig
from stickler.reporting.html.section_generator import SectionGenerator

RESULTS = {"overall": {"cm_f1": 0.5}}


def _report(tmp_path, file_type="image", jsonl=None, filename="page 1#a.png"):
    source = tmp_path / "source"
    source.mkdir()
    (source / filename).write_bytes(b"document")
    kwargs = {}
    if jsonl is not None:
        (tmp_path / "results.jsonl").write_text(jsonl)
        kwargs["individual_results_jsonl_path"] = str(tmp_path / "results.jsonl")
    out = tmp_path / "report.html"
    result = EvaluationHTMLReporter().generate_report(
        RESULTS,
        str(out),
        config=ReportConfig(document_file_type=file_type),
        document_files={"d<1>": str(source / filename)},
        **kwargs,
    )
    assert result.success, result.errors
    return BeautifulSoup(out.read_text(encoding="utf-8"), "html.parser")


@pytest.mark.parametrize("file_type", ["image", "pdf"])
@pytest.mark.parametrize("jsonl", [None, ""], ids=["no_jsonl", "empty_jsonl"])
def test_the_gallery_is_visible_when_the_page_has_no_script(tmp_path, file_type, jsonl):
    page = _report(tmp_path, file_type, jsonl)
    assert "visible" in page.select_one(".document-gallery")["class"]
    assert "d<1>" in page.select_one(".document-gallery").text


@pytest.mark.parametrize("file_type", ["image", "pdf"])
def test_the_script_controls_the_gallery_when_there_are_documents(tmp_path, file_type):
    page = _report(tmp_path, file_type, json.dumps({"doc_id": "d<1>"}) + "\n")
    assert page.select_one(".document-gallery")["class"] == ["document-gallery"]
    assert page.select_one(".document-gallery a") is None


def test_a_pdf_is_a_link_when_the_viewer_is_absent(tmp_path):
    """Nothing would draw the canvas, which would read "Loading PDF..." for good."""
    page = _report(tmp_path, "pdf", filename="page 1#a.pdf")
    assert page.select_one(".document-gallery a")["href"] == "images/page%201%23a.pdf"
    assert page.select_one("canvas") is None
    assert "Loading PDF" not in page.select_one(".document-gallery").text


@pytest.mark.parametrize(
    "path, href",
    [
        ("https://example.com/a.pdf?x=1&y=2", "https://example.com/a.pdf?x=1&y=2"),
        ('https://example.com/"><script>', 'https://example.com/"><script>'),
        ("javascript:alert(1)", None),
        (" javascript:alert(1)", None),
        ("/missing/a.pdf", None),
    ],
)
def test_only_a_copied_file_or_a_web_url_becomes_a_link(path, href):
    section = SectionGenerator.generate_document_gallery(
        {"d1": path}, ReportConfig(document_file_type="pdf"), interactive=False
    )
    soup = BeautifulSoup(section, "html.parser")
    link = soup.find("a")
    assert (link and link["href"]) == href
    assert soup.find("script") is None
    assert "d1" in soup.text
