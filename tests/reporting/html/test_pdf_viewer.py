"""The report's PDF viewer must not run a crafted PDF's script.

The report loads pdf.js 3.11.174 from a CDN, which is affected by CVE-2024-4367: with
``isEvalSupported`` at its default of ``true``, a crafted font in an attached PDF runs script in the
page's origin. ``loadPDF`` passes ``isEvalSupported: false`` so that route is closed without
changing the rendered output.

``test_the_pdf_viewer_disables_eval`` in ``test_html_reporter.py`` asserts the option is present.
The tests here add that it is on the page's only loader call, when the viewer is reachable at
all, and which pdf.js the page loads.

**What these tests prove and what they do not.** None of them proves the payload fails to
execute -- that needs a browser, and there is none here and none in CI. That measurement is the reviewer's, in headless Chrome, on PR #452: with only this
change the same PDF still rendered and the payload did not run. Do not read a green here as the
browser-level result.

Upgrading pdf.js to 4.2.67 or later is the complete fix for CVE-2024-4367 and is not part of this
change. These tests must keep passing until that lands, and the version assertion below is what
tells you it has not. Both ``pdf.min.js`` and ``pdf.worker.min.js`` are pinned with Subresource
Integrity hashes so a change to the CDN files fails closed.
"""

import json
import re

from stickler.reporting.html.html_reporter import EvaluationHTMLReporter
from stickler.reporting.html.report_config import ReportConfig

RESULTS = {
    "fields": {
        "vendor": {
            "cm_precision": 0.5,
            "cm_recall": 0.5,
            "cm_f1": 0.5,
            "tp": 1,
            "fd": 0,
            "fa": 0,
            "fn": 0,
        }
    },
    "overall_score": 0.5,
}


def _pdf_report(tmp_path, with_jsonl):
    """Generate a PDF-gallery report, optionally on the path that embeds the viewer."""
    pdf = tmp_path / "scan.pdf"
    pdf.write_bytes(b"%PDF-1.4 not a real pdf")
    kwargs = {}
    if with_jsonl:
        jsonl = tmp_path / "results.jsonl"
        jsonl.write_text(json.dumps({"doc_id": "d1", "field_results": []}) + "\n")
        kwargs["individual_results_jsonl_path"] = str(jsonl)

    out = tmp_path / "report.html"
    report = EvaluationHTMLReporter().generate_report(
        RESULTS,
        str(out),
        config=ReportConfig(document_file_type="pdf"),
        document_files={"d1": str(pdf)},
        **kwargs,
    )
    assert report.success, report.errors
    return out.read_text(encoding="utf-8")


def test_the_page_has_one_pdf_loader_call_and_it_disables_eval(tmp_path):
    """Every ``pdfjsLib.getDocument`` call in the page must carry the option.

    Counted, not only searched for: a check for the safe form alone still passes
    when a second loader is added without it. The count matches a
    ``pdfjsLib.getDocument(...)`` call with an argument, not any ``getDocument(``,
    so a prose mention such as ``pdfjsLib.getDocument()`` in a comment, or a pdf.js
    vendored into the page later, does not trip it.
    """
    page = _pdf_report(tmp_path, with_jsonl=True)
    calls = re.findall(r"pdfjsLib\s*\.\s*getDocument\s*\(\s*[^\s)]", page)
    assert len(calls) == 1, (
        f"expected one pdfjsLib.getDocument call in the page, found {len(calls)}; "
        "every call must pass isEvalSupported: false (CVE-2024-4367)"
    )
    assert "pdfjsLib.getDocument({ url, isEvalSupported: false })" in page


def test_the_viewer_is_not_embedded_without_individual_results(tmp_path):
    """Reachability, pinned because it narrows who was ever exposed.

    ``main.js`` is only embedded when individual results are loaded, so without
    ``individual_results_jsonl_path`` the gallery links to each PDF and no
    code ever calls ``getDocument``. That means not passing the JSONL path closed
    the PDF route too, not only the ``<script>`` blob route.
    """
    page = _pdf_report(tmp_path, with_jsonl=False)
    assert '<a href="images/scan.pdf">' in page, "the gallery should still render"
    assert "getDocument" not in page


def test_the_pinned_pdfjs_version_has_not_moved(tmp_path):
    """Fails when pdf.js is upgraded or loses its SRI pin.

    The pdf.js ``<script>`` tag loads 3.11.174 from a CDN and carries an
    ``integrity`` hash and ``crossorigin="anonymous"``. Both facts are asserted
    on that tag alone, so a change to either is a decision rather than a drift.
    """
    page = _pdf_report(tmp_path, with_jsonl=False)
    tag = re.search(r"<script[^>]*pdf\.js/[^>]*>", page)
    assert tag, "the pdf.js <script> tag is missing from the page"
    assert "pdf.js/3.11.174/pdf.min.js" in tag.group(0), (
        "pdf.js moved off 3.11.174. If this is the upgrade, revisit the CVE-2024-4367 note "
        "above, update the version here, and update the SRI hash below"
    )
    assert (
        'integrity="sha512-q+4liFwdPC/bNdhUpZx6aXDx/h77yEQtn4I1slHydcbZK34nLaR3cAeYSJshoxIOq3mjEf7xJE8YWIUHMn+oCQ=="'  # pragma: allowlist secret
        in tag.group(0)
    ), "the pdf.js <script> tag must pin pdf.min.js with its sha512 SRI hash"
    assert 'crossorigin="anonymous"' in tag.group(0), (
        'the pdf.js <script> tag must set crossorigin="anonymous" for SRI'
    )


def test_the_pdfjs_worker_is_verified_with_sri(tmp_path):
    """The pdf.js worker must be fetched with SRI rather than loaded unverified from the CDN."""
    page = _pdf_report(tmp_path, with_jsonl=True)
    assert (
        "GlobalWorkerOptions.workerSrc = 'https://cdnjs.cloudflare.com" not in page
    ), "workerSrc must not point directly at an unverified CDN URL"
    assert (
        "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js"
        in page
    )
    assert (
        "sha512-BbrZ76UNZq5BhH7LL7pn9A4TKQpQeNCHOo65/akfelcIBbcVvYWOFQKPXIrykE3qZxYjmDX573oa4Ywsc7rpTw=="  # pragma: allowlist secret
        in page
    ), "the pdf.js worker fetch must pin pdf.worker.min.js with its sha512 SRI hash"
    assert "URL.createObjectURL(" in page
    assert "window.__sticklerPdfWorkerReady" in page
