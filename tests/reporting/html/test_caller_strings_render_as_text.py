"""Every caller string the report prints reaches the page as text, not markup.

Field names, field values, document ids, the title, and gallery keys and paths
all carry the same marker: a quote of each kind, a closing tag, ``</script>``
and a made-up element with a made-up attribute. A browser-grade parser then
reads the page. Any ``<marker-tag>`` element or ``data-marker`` attribute it
finds was written by a caller string, whatever code path built that HTML:
an f-string, ``str.format``, ``%``, concatenation or a helper. A gallery path
with a ``javascript:`` scheme must also never become a link or image source.

The page's script renders the same data again in the browser. That code is
covered by its own escaping (``escapeHtml``, ``textContent``) and is not run
here.

See https://github.com/awslabs/stickler/issues/449
"""

from html.parser import HTMLParser

import pytest

from stickler import StructuredModel
from stickler.reporting.html.html_reporter import EvaluationHTMLReporter
from stickler.reporting.html.report_config import ReportConfig
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
    BulkStructuredModelEvaluator,
)

MARKER = "x\"'></td></script><marker-tag data-marker=1>&"


class _InjectedMarkup(HTMLParser):
    """Collect marker elements, marker attributes and ``javascript:`` URLs."""

    def __init__(self):
        super().__init__()
        self.found = []

    def handle_starttag(self, tag, attrs):
        if tag == "marker-tag":
            self.found.append(("element", tag, self.getpos()))
        for name, value in attrs:
            if name == "data-marker":
                self.found.append(("attribute", tag, self.getpos()))
            if name in ("href", "src") and (value or "").strip().lower().startswith(
                "javascript:"
            ):
                self.found.append(("javascript url", tag, self.getpos()))


@pytest.mark.parametrize("with_document_data", [True, False], ids=["jsonl", "no_jsonl"])
@pytest.mark.parametrize(
    "document_file_type, path_kind",
    [("image", "copied"), ("image", "marker"), ("pdf", "javascript"), ("pdf", "url")],
)
def test_caller_strings_render_as_text(
    tmp_path, with_document_data, document_file_type, path_kind
):
    model = StructuredModel.model_from_json(
        {
            "fields": {
                "vendor": {"type": "str", "comparator": "auto"},
                MARKER: {"type": "str", "comparator": "auto"},
            }
        }
    )
    image = tmp_path / "page.png"
    image.write_bytes(b"\x89PNG")
    document_path = {
        "copied": str(image),
        "marker": MARKER,
        "javascript": "javascript:void(0)",
        "url": "https://example.com/" + MARKER,
    }[path_kind]

    jsonl = tmp_path / "results.jsonl"
    jsonl.touch()
    evaluator = BulkStructuredModelEvaluator(
        target_schema=model, individual_results_jsonl=str(jsonl)
    )
    evaluator.update(
        model(**{"vendor": MARKER, MARKER: MARKER}),
        model(**{"vendor": "-", MARKER: "-"}),
        doc_id=MARKER,
    )
    out = tmp_path / "report.html"
    result = EvaluationHTMLReporter().generate_report(
        evaluator.compute(),
        str(out),
        config=ReportConfig(document_file_type=document_file_type),
        document_files={MARKER: document_path},
        title=MARKER,
        model_schema=model,
        individual_results_jsonl_path=str(jsonl) if with_document_data else None,
    )
    assert result.success
    page = out.read_text(encoding="utf-8")

    parser = _InjectedMarkup()
    parser.feed(page)

    assert 'id="non-matches-table"' in page
    assert parser.found == []
    assert "&lt;marker-tag data-marker=1&gt;" in page
