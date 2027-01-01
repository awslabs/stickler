"""
Simple HTML reporter for evaluation results - v0.
"""

import html
import json
import logging
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from stickler.auto.facade import EvalResult
from stickler.reporting.html.report_config import ReportConfig, ReportResult
from stickler.reporting.html.section_generator import SectionGenerator
from stickler.reporting.html.utils.data_extractors import DataExtractor
from stickler.reporting.html.visualization_engine import VisualizationEngine
from stickler.structured_object_evaluator.models.structured_model import StructuredModel
from stickler.utils.process_evaluation import ProcessEvaluation

logger = logging.getLogger(__name__)

# Pinned pdf.js 3.11.174 assets loaded from cdnjs with Subresource Integrity.
PDFJS_VERSION = "3.11.174"
PDFJS_CDN_BASE = f"https://cdnjs.cloudflare.com/ajax/libs/pdf.js/{PDFJS_VERSION}"
PDFJS_SCRIPT_URL = f"{PDFJS_CDN_BASE}/pdf.min.js"
PDFJS_SCRIPT_INTEGRITY = "sha512-q+4liFwdPC/bNdhUpZx6aXDx/h77yEQtn4I1slHydcbZK34nLaR3cAeYSJshoxIOq3mjEf7xJE8YWIUHMn+oCQ=="  # pragma: allowlist secret
PDFJS_WORKER_URL = f"{PDFJS_CDN_BASE}/pdf.worker.min.js"
PDFJS_WORKER_INTEGRITY = "sha512-BbrZ76UNZq5BhH7LL7pn9A4TKQpQeNCHOo65/akfelcIBbcVvYWOFQKPXIrykE3qZxYjmDX573oa4Ywsc7rpTw=="  # pragma: allowlist secret

# A browser ends a <script> block at the first `</script`, even inside a JSON
# string, and `json.dumps` leaves `<` as is. Escaping these as `\uXXXX` keeps
# the JSON identical to the page's JavaScript while no document value can end
# the block early (#431). `json.dumps` already escapes U+2028/U+2029 under its
# default `ensure_ascii=True`, so those two entries do not change today's
# output; they are kept so the escapes stay correct if that ever changes, since
# both are line terminators outside a JS string literal. The escapes are
# applied with `str.replace`, not `str.translate`: `translate` with
# multi-character replacements leaves CPython's ASCII fast path at the first
# `<`, `>` or `&`, which made large reports about ten times slower to write
# (#457).
_SCRIPT_SAFE_ESCAPES = (
    ("<", "\\u003c"),
    (">", "\\u003e"),
    ("&", "\\u0026"),
    ("\u2028", "\\u2028"),
    ("\u2029", "\\u2029"),
)


def _null_constant(_constant: str) -> None:
    """``parse_constant`` hook: read ``NaN``, ``Infinity`` and ``-Infinity`` as ``None``."""
    return None


def _finite_float_or_null(text: str) -> Optional[float]:
    """``parse_float`` hook: an overflowing literal such as ``1e999`` reads as ``None``, not inf."""
    value = float(text)
    return value if math.isfinite(value) else None


def _json_for_script(value: Any) -> str:
    """Serialize ``value`` as JSON that is safe to place inside ``<script>``.

    ``allow_nan=False`` because ``NaN``/``Infinity`` tokens are not JSON: the
    page would still run, but anything that extracts the payload and parses it
    fails (#450). Non-finite numbers are turned into ``None`` where the data
    enters the report, so one reaching here is a bug and raises ``ValueError``.
    """
    script_safe_json = json.dumps(value, allow_nan=False)
    for unsafe_char, json_escape in _SCRIPT_SAFE_ESCAPES:
        script_safe_json = script_safe_json.replace(unsafe_char, json_escape)
    return script_safe_json


class EvaluationHTMLReporter:
    """
    Simple HTML report generator for evaluation results.
    Supports both individual and bulk evaluation formats.
    """

    def generate_report(
        self,
        evaluation_results: Union[Dict[str, Any], EvalResult, ProcessEvaluation],
        output_path: str,
        config: Optional[ReportConfig] = None,
        document_files: Optional[Dict[str, str]] = None,
        title: Optional[str] = None,
        model_schema: Optional[StructuredModel] = None,
        individual_results_jsonl_path: Optional[str] = None
    ) -> ReportResult:
        """
        Generate HTML report from evaluation results.
        
        Args:
            evaluation_results: An ``EvalResult`` from ``evaluate()``, a
                ``compare_with()`` dict, or a bulk ``ProcessEvaluation``
            output_path: Path where HTML report will be saved
            config: Report configuration options
            document_files: Dictionary mapping document IDs to file paths
            title: Custom report title
            model_schema: StructuredModel class to show each field's threshold from
            
        Returns:
            ReportResult with generation metadata
        """
        start_time = time.time()
        config = config or ReportConfig()
        
        try:
            if isinstance(evaluation_results, EvalResult):
                # `raw` has no non-match records; `EvalResult` computes them on
                # request, so `raw` alone would leave out the failed fields (#425).
                # That request is a second comparison, so skip it when unused.
                results = dict(evaluation_results.raw)
                # `raw` nests its counts under `confusion_matrix`. The summary and
                # field sections read them from the top level, so put them there as
                # a bulk result has them: `overall` counts, and no row for a field
                # that was never compared, which would read as a 0.000 (#884).
                overall = evaluation_results.overall
                results["overall"] = {
                    f"cm_{rate}": getattr(overall, rate)
                    for rate in ("precision", "recall", "f1", "accuracy")
                }
                results["fields"] = {
                    path: field.overall.model_dump()
                    for path, field in evaluation_results.fields.items()
                    if any(field.overall.model_dump().values())
                }
                if config.include_non_matches:
                    non_matches = evaluation_results.non_matches
                    doc_id = evaluation_results.doc_id
                    if doc_id is not None:
                        non_matches = [{**row, "doc_id": doc_id} for row in non_matches]
                    results["non_matches"] = non_matches
                evaluation_results = results

            # Determine if this is bulk or individual results
            is_bulk = isinstance(evaluation_results, ProcessEvaluation)
            
            
            copied_document_files = None
            if document_files:
                copied_document_files = self._copy_files_to_report_dir(document_files, output_path)
            
            # Generate HTML content
            html_content = self._generate_html_content(
                results=evaluation_results, 
                config=config, 
                title=title, 
                model_schema=model_schema, 
                individual_results_jsonl_path=individual_results_jsonl_path, 
                document_files=copied_document_files
            )
            
            # Write to file
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            
            # Calculate file size and timing
            generation_time = time.time() - start_time
            
            return ReportResult(
                output_path=output_path,
                success=True,
                generation_time_seconds=generation_time,
                sections_included=self._get_sections_included(
                    config, evaluation_results, has_document_files=bool(copied_document_files)
                ),
                metadata={
                    "is_bulk": is_bulk,
                    "document_count": self._get_document_count(evaluation_results),
                }
            )
            
        except Exception as e:
            generation_time = time.time() - start_time
            return ReportResult(
                output_path=output_path,
                success=False,
                generation_time_seconds=generation_time,
                sections_included=[],
                errors=[str(e)],
            )
    
    def _generate_html_content(
        self,
        results: Union[Dict[str, Any], ProcessEvaluation],
        config: ReportConfig,
        title: Optional[str],
        model_schema: Optional[type] = None,
        individual_results_jsonl_path: Optional[str] = None,
        document_files: Optional[Dict[str, str]] = None
    ) -> str:
        """Generate the complete HTML content."""
        
        # Initialize content analyzer and visualization engine
        viz_engine = VisualizationEngine()
        
        # Per-document results, if a JSONL path was provided. The page's script is
        # embedded only when there are some.
        individual_docs = None
        if individual_results_jsonl_path and os.path.exists(individual_results_jsonl_path):
            individual_docs = self._load_individual_results(individual_results_jsonl_path)

        # Generate sections
        sections = []
        section_generator = SectionGenerator(results, viz_engine)

        is_bulk = isinstance(results, ProcessEvaluation)
        
        if config.include_executive_summary:
            sections.append(section_generator.generate_executive_summary(config))
        
        if config.include_non_matches:
            sections.append(section_generator.generate_non_matches(config))
        
        if document_files:
            sections.append(section_generator.generate_document_gallery(
                document_files, config, interactive=bool(individual_docs)
            ))
        
        if config.include_field_analysis:
            sections.append(section_generator.generate_field_analysis(config, model_schema))

        # Present only when the results carry decision metrics (#469); a report
        # without them is byte-for-byte what it was before this section existed.
        if config.include_decision_metrics and DataExtractor.extract_decision_metrics(results) is not None:
            sections.append(section_generator.generate_decision_metrics())
        
        if config.include_confusion_matrix:
            sections.append(section_generator.generate_confusion_matrix())
        
        # Build complete HTML
        html_content = self._build_html_document(
            sections=sections,
            title=title or self._generate_title(results, is_bulk),
            individual_docs=individual_docs,
            model_schema=model_schema,
            image_thumbnail_size=config.image_thumbnail_size
        )
        
        return html_content
    
    def _load_individual_results(self, jsonl_path: str) -> List[Dict[str, Any]]:
        """Load individual document results from JSONL file."""
        individual_docs = []
        try:
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        # The writer has written null since #450, but files
                        # from older runs or other tools can hold bare NaN,
                        # or a literal like 1e999 that overflows to inf.
                        doc_data = json.loads(
                            line,
                            parse_constant=_null_constant,
                            parse_float=_finite_float_or_null,
                        )
                        # The page finds the selected document by comparing ids
                        # as strings, and the tables write str(doc_id), so a
                        # numeric id (ordinary from a DataFrame) is embedded as
                        # one. Left as a number, selecting it matched nothing and
                        # the page kept showing aggregate numbers.
                        doc_id = doc_data.get("doc_id") if isinstance(doc_data, dict) else None
                        if doc_id is None and isinstance(doc_data, dict) and "doc_id" in doc_data:
                            # A bare NaN or Infinity id from an older file
                            # read as None above. Re-read the line (rare) to
                            # keep the "nan"/"inf"/"-inf" the tables show.
                            doc_id = json.loads(line).get("doc_id")
                        if doc_id is not None and not isinstance(doc_id, str):
                            doc_data["doc_id"] = str(doc_id)
                        individual_docs.append(doc_data)
        except Exception as e:
            logger.warning(f"Failed to load individual results from {jsonl_path}: {e}")
        return individual_docs
    
    def _copy_files_to_report_dir(self, document_files: Dict[str, str], output_path: str) -> Dict[str, str]:
        """
        Copy image files to the report directory and return updated paths.
        
        Args:
            document_files: Dictionary mapping document IDs to image paths
            output_path: Path where HTML report will be saved
            
        Returns:
            Dictionary with updated image paths relative to the report
        """
        copied_images = {}
        
        # Get the directory where the report will be saved
        report_dir = os.path.dirname(os.path.abspath(output_path))
        images_dir = os.path.join(report_dir, "images")
        
        # Create images directory if it doesn't exist
        os.makedirs(images_dir, exist_ok=True)
        
        # Files from different folders can share a basename; give each distinct
        # source its own name so one does not overwrite the other.
        used_names = {}
        
        for doc_id, image_path in document_files.items():
            try:
                if os.path.exists(image_path):
                    source = os.path.abspath(image_path)
                    filename = os.path.basename(image_path)
                    stem, ext = os.path.splitext(filename)
                    counter = 1
                    while used_names.get(filename, source) != source:
                        counter += 1
                        filename = f"{stem}-{counter}{ext}"
                    used_names[filename] = source
                    dest_path = os.path.join(images_dir, filename)
                    shutil.copy2(image_path, dest_path)
                    
                    copied_images[doc_id] = f"images/{filename}"
                    
                    logger.info(f"Copied image: {image_path} -> {dest_path}")
                else:
                    logger.warning(f"Image file not found: {image_path}")
                    copied_images[doc_id] = image_path
                    
            except Exception as e:
                logger.warning(f"Failed to copy image {image_path}: {e}")
                # Keep the original path as fallback
                copied_images[doc_id] = image_path
        
        return copied_images


    def _build_html_document(self, sections: List[str], title: str, individual_docs: Optional[List[Dict]] = None, model_schema: StructuredModel = None, image_thumbnail_size: Optional[int] = None) -> str:
        """Build the complete HTML document."""
        css = self._get_basic_css()
        if image_thumbnail_size is not None:
            # A rule rather than an attribute on each image, because the page's
            # script rebuilds the gallery when a document is selected.
            css += f"\n.image-item img {{ max-width: min(100%, {int(image_thumbnail_size)}px); }}\n"
        javascript = self._get_javascript(individual_docs, model_schema) if individual_docs else ""
        
        html_string = f'''<!DOCTYPE html>
            <html lang="en">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>{html.escape(title)}</title>
                <style>{css}</style>
                <!-- PDF.js CDN -->
                <script src="{PDFJS_SCRIPT_URL}" integrity="{PDFJS_SCRIPT_INTEGRITY}" crossorigin="anonymous" referrerpolicy="no-referrer"></script>
                <script>
                    // Configure PDF.js worker with Subresource Integrity verification
                    window.__sticklerPdfWorkerReady = fetch('{PDFJS_WORKER_URL}', {{
                        integrity: '{PDFJS_WORKER_INTEGRITY}',
                        mode: 'cors',
                        credentials: 'omit',
                    }}).then(function(response) {{
                        if (!response.ok) {{
                            throw new Error('Failed to load PDF.js worker: ' + response.status);
                        }}
                        return response.text();
                    }}).then(function(source) {{
                        var blob = new Blob([source], {{ type: 'application/javascript' }});
                        pdfjsLib.GlobalWorkerOptions.workerSrc = URL.createObjectURL(blob);
                    }});
                </script>
            </head>
            <body>
                <div class="container">
                    <header>
                        <h1>{html.escape(title)}</h1>
                    </header>
                    
                    <main>
                        {"".join(sections)}
                    </main>
                    
                    <footer>
                        <p>Evaluation Report - Generated by Stickler</p>
                        <p>Generated on {time.strftime('%Y-%m-%d %H:%M:%S')}</p>
                    </footer>
                </div>
                {javascript}
            </body>
            </html>'''
                    
        return html_string
    
    def _get_basic_css(self) -> str:
        """Load CSS from external file."""
        
        module_dir = Path(__file__).parent
        css_dir = module_dir / "styling"
        
        css_path = css_dir / 'style.css'
        
        try:
            with open(css_path, 'r', encoding='utf-8') as f:
                css_content = f.read()
            return css_content
            
        except FileNotFoundError:
            logger.warning(f"CSS file {css_path} not found.")
        
    
    def _get_sections_included(
        self, config: ReportConfig, results: Any = None, *, has_document_files: bool = False
    ) -> List[str]:
        """Get list of sections included in the report."""
        sections = []
        if config.include_executive_summary:
            sections.append("executive_summary")
        if config.include_field_analysis:
            sections.append("field_analysis")
        if config.include_decision_metrics and DataExtractor.extract_decision_metrics(results) is not None:
            sections.append("decision_metrics")
        if config.include_confusion_matrix:
            sections.append("confusion_matrix")
        if config.include_non_matches:
            sections.append("non_matches")
        if has_document_files and config.document_file_type in ("image", "pdf"):
            sections.append("document_gallery")
        return sections
    
    def _get_document_count(self, results: Union[Dict, ProcessEvaluation]) -> int:
        """Get document count from the results."""
        return DataExtractor.get_document_count(results)
        
    def _generate_title(self, results: Union[Dict, ProcessEvaluation], is_bulk: bool) -> str:
        """Generate report title."""
        if is_bulk:
            doc_count = self._get_document_count(results)
            return f"Evaluation Report - {doc_count} Documents"
        return "Evaluation Report"
    
    def _get_javascript(self, individual_docs: List[Dict], model_schema: StructuredModel) -> str:
        """Generate JavaScript section with external file reference and data initialization."""
        field_thresholds = DataExtractor.extract_all_field_thresholds(model_schema) if model_schema else None
        if field_thresholds:
            # A flat {field path: float} map. ComparableField refuses a NaN or
            # infinite threshold at class definition, but a field the check
            # cannot read yet (a string `Annotated` annotation naming a type
            # defined further down) still loads one. It is no usable
            # threshold, so drop it as if unset rather than fail the report.
            field_thresholds = {
                path: threshold
                for path, threshold in field_thresholds.items()
                if not isinstance(threshold, float) or math.isfinite(threshold)
            }
        
        # Convert documents and analysis to JSON for JavaScript
        docs_json = _json_for_script(individual_docs)
        thresholds_json = _json_for_script(field_thresholds)
        
        # Load external JavaScript file
        js_file_content = self._load_javascript_file()
        
        return f'''
            <script>
            {js_file_content}
            </script>
            <script>
            // Initialize document data
            initializeDocumentData({docs_json}, {thresholds_json});
            </script>
        '''
    
    def _load_javascript_file(self) -> str:
        """Load JavaScript from external file."""
        module_dir = Path(__file__).parent
        js_dir = module_dir / "interactive"
        js_path = js_dir / 'main.js'
        
        try:
            with open(js_path, 'r', encoding='utf-8') as f:
                return f.read()
        except FileNotFoundError:
            logger.warning(f"JavaScript file {js_path} not found.")
            return "// JavaScript file not found"
