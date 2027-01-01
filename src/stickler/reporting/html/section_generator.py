import html
import json
import math
from typing import Any, Dict, Optional, Union
from urllib.parse import quote

from stickler.reporting.html.report_config import ReportConfig
from stickler.reporting.html.utils import ColorUtils, DataExtractor
from stickler.reporting.html.visualization_engine import (
    VisualizationEngine,
    _esc,
    _finite,
    _fmt,
    _nothing_to_score,
)
from stickler.utils.process_evaluation import ProcessEvaluation

# Values longer than this are cut in the static non-matches table.
_MAX_CELL_VALUE_LENGTH = 100


def _non_match_cell_value(value: Any) -> str:
    """Render a non-match value for the static non-matches table.

    A missing value, None, NaN and infinity render as an empty cell, as the
    per-document view does: its payload carries non-finite numbers as null,
    and the browser renders null as an empty cell (#578). The text is cut at
    ``_MAX_CELL_VALUE_LENGTH`` characters, then escaped.
    """
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return ""
    return html.escape(str(value)[:_MAX_CELL_VALUE_LENGTH])


def _pdf_link_item(doc_id: str, pdf_path: str) -> str:
    """A gallery entry that links to a PDF, for a page without the PDF viewer.

    Only a file copied beside the report or an http(s) URL becomes a link. Any
    other path is a file that could not be copied, or a scheme such as ``javascript:``
    that must not be clickable, so the entry shows the document id alone.
    """
    label = f"<strong>{html.escape(doc_id)}</strong>"
    if pdf_path.startswith(("http://", "https://")):
        href = pdf_path
    elif pdf_path.startswith("images/"):
        href = quote(pdf_path)
    else:
        return f'<div class="pdf-item"><p>{label} (file not available)</p></div>'
    return f'<div class="pdf-item"><p><a href="{html.escape(href)}">{label}</a></p></div>'


class SectionGenerator:
    def __init__(self, results, viz_engine):
        self.results: Union[Dict, ProcessEvaluation] = results
        self.viz_engine: VisualizationEngine = viz_engine

    def generate_executive_summary(self, config: ReportConfig) -> str:
        """Generate executive summary section."""
        metrics = DataExtractor.extract_overall_metrics(self.results)
        doc_count = DataExtractor.get_document_count(self.results)

        html_string = """
        <div class="section">
            <h2>Executive Summary</h2>
        """
        
        # Add performance gauge for overall F1 score
        f1_score = metrics.get('cm_f1', metrics.get('f1', 0))
        if (_finite(f1_score) or 0) > 0:
            html_string += f'<div class="performance-section">{self.viz_engine.generate_performance_gauge(f1_score, config)}</div>'
        
        html_string += f"""
            <div class="summary-grid">
                <div class="metric-card">
                    <div class="metric-value">{html.escape(str(doc_count))}</div>
                    <div class="metric-label">Documents</div>
                </div>
        """
        
        # Add key metrics with color coding
        key_metrics = ['cm_precision', 'cm_recall', 'cm_f1', 'cm_accuracy', 'f1', 'precision', 'recall', 'accuracy']
        for metric in key_metrics:
            if metric in metrics:
                value = metrics[metric]
                if 'accuracy' not in metric and _nothing_to_score(metrics):
                    value = "-"
                # JSON and caller-provided results may represent an exact score
                # as an int (for example, ``1``). Treat every real built-in
                # numeric score consistently with the gauge and field views.
                # Bool is an int subclass but is not a performance score.
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    display_value = f"{value:.3f}"
                    color = ColorUtils.get_performance_color(value, config.color_thresholds)
                else:
                    display_value = str(value)
                    color = "#010101"
                    
                html_string += f"""
                <div class="metric-card">
                    <div class="metric-value" style="color: {color};">{html.escape(display_value)}</div>
                    <div class="metric-label">{metric.replace('cm_', '').replace('_', ' ').title()}</div>
                </div>
                """
        
        html_string += "</div></div>"
        return html_string
    
    def generate_field_analysis(self, config: ReportConfig, model_schema: Optional[type] = None) -> str:
        """Generate field analysis section, with thresholds when ``model_schema`` is given."""
        html_string = '<div class="section"><h2>Field Performance Analysis</h2>'
        
        field_metrics = DataExtractor.extract_field_metrics(self.results)
        
        if not field_metrics:
            html_string += "<p>No field data available.</p></div>"
            return html_string
        
    
        # Add color-coded field performance chart with thresholds
        field_thresholds = {
            field_name: DataExtractor.extract_applied_threshold(model_schema, field_name)
            for field_name in field_metrics
        } if model_schema else {}
        html_string += self.viz_engine.generate_field_performance_chart(
            field_metrics, config, field_thresholds
        )
        
        # Add color coded performance chart.
        html_string += self.viz_engine.generate_field_performance_table(field_metrics, config)

        return html_string
    
    def generate_confusion_matrix(self) -> str:
        html_string = '<div class="section"><h2>Confusion Matrix</h2>'
        
        cm_data = DataExtractor.extract_confusion_matrix(self.results)
        
        if not cm_data:
            html_string += "<p>No confusion matrix data available.</p></div>"
            return html_string
        
        # Add color-coded confusion matrix heatmap
        html_string += self.viz_engine.generate_confusion_matrix_heatmap(cm_data, {})
        
        html_string += '</div>'
        return html_string
    
    def generate_non_matches(self, config: ReportConfig) -> str:
        """Generate non-matches section."""
        html_string = '<div class="section"><h2>Non-Matches Analysis</h2>'
        
        non_matches = DataExtractor.extract_non_matches(self.results)

        if non_matches is None:
            # No records were collected, which says nothing about whether the
            # fields matched. Reporting success here is how a document with a
            # wrong field was rendered as clean (#411).
            html_string += (
                "<p>No non-match records in these results. Call "
                "<code>compare_with()</code> or the bulk evaluator with "
                "<code>document_non_matches=True</code> to collect them."
            )
            # Only the bulk result can have lost its rows to a load or merge.
            if isinstance(self.results, ProcessEvaluation):
                html_string += (
                    " <code>load_state()</code> and <code>merge_state()</code> "
                    "do not carry them."
                )
            html_string += "</p></div>"
            return html_string

        if not non_matches:
            # A document that raised was never compared, so it has no records
            # and is not clean (#425). A failed accumulator is not counted: its
            # document was compared.
            failed = sum(
                1
                for error in getattr(self.results, "errors", None) or []
                if "accumulator" not in error and "jsonl" not in error
            )
            if failed:
                html_string += (
                    "<p>No non-matches in the documents that were compared. "
                    f"{failed} could not be compared; see <code>errors</code> on "
                    "the results.</p></div>"
                )
                return html_string

            html_string += "<p>No non-matches found.</p></div>"
            return html_string
        
        # Summary
        total_non_matches = len(non_matches)
        html_string += f'<p>Found {total_non_matches} non-matches.</p>'
        
        # Limit displayed non-matches
        displayed = non_matches[:config.max_non_matches_displayed]
        
        # Non-matches table
        html_string += '<table class="data-table" id="non-matches-table">'
        html_string += '''
        <thead>
            <tr>
                <th>Document</th>
                <th>Field</th>
                <th>Type</th>
                <th>Ground Truth</th>
                <th>Prediction</th>
            </tr>
        </thead>
        <tbody>
        '''
        
        for nm in displayed:
            doc_id = html.escape(str(nm.get('doc_id', 'N/A')))
            field_path = html.escape(str(nm.get('field_path', 'N/A')))
            raw_non_match_type = str(nm.get('non_match_type', 'N/A')).replace('NonMatchType.','')
            non_match_type = html.escape(raw_non_match_type)
            required_failed = nm.get('required_match_failed')
            if required_failed:
                failed_list = [str(f) for f in required_failed]
                fields_text = html.escape(', '.join(failed_list))
                non_match_type = (
                    f'<span data-non-match-type="{html.escape(raw_non_match_type, quote=True)}"'
                    f' data-required-match-failed="{html.escape(json.dumps(failed_list), quote=True)}">'
                    f'{non_match_type}</span>'
                    f'<br><small>required_match failed: {fields_text}</small>'
                )
            ground_truth_value = _non_match_cell_value(nm.get('ground_truth_value'))
            prediction_value = _non_match_cell_value(nm.get('prediction_value'))
            
            html_string += f'''
            <tr>
                <td>{doc_id}</td>
                <td>{field_path}</td>
                <td>{non_match_type}</td>
                <td>{ground_truth_value}</td>
                <td>{prediction_value}</td>
            </tr>
            '''
        
        html_string += '</tbody></table>'
        
        if total_non_matches > config.max_non_matches_displayed:
            html_string += f'<p><em>Showing {config.max_non_matches_displayed} of {total_non_matches} non-matches.</em></p>'
        
        html_string += '</div>'
        return html_string
    
    @staticmethod
    def generate_document_gallery(
        document_images: Dict[str, str], config: ReportConfig, interactive: bool = True
    ) -> str:
        """Generate document gallery section.

        The stylesheet hides the gallery until the page's script reveals it for
        a selected document. Pass ``interactive=False`` when the page has no
        script: the gallery is then visible from the start, and PDFs are links
        because the script is also what draws them.
        """
        document_file_type = config.document_file_type
        gallery_class = "document-gallery" if interactive else "document-gallery visible"
        html_string = ''

        if document_file_type == 'image':
            html_string += '<div class="section"><h2>Document Gallery</h2>'
            html_string += f'<div class="{gallery_class}">'
            
            for doc_id, image_path in document_images.items():
                # Coerce before escape: html.escape requires str; int keys/paths
                # (same shape as JSONL doc_id after 1.0.1) must not crash the gallery.
                # Conversion can make distinct input keys render identically; preserve
                # every ordered mapping entry rather than silently dropping one.
                doc_id = str(doc_id)
                image_path = str(image_path)
                html_string += f'''
                    <div class="image-item">
                        <img src="{html.escape(image_path)}" alt="{html.escape(doc_id)}">
                        <p><strong>{html.escape(doc_id)}</strong></p>
                    </div>
                    '''
            
            html_string += '</div></div>'
        elif document_file_type == 'pdf':
            html_string = '<div class="section"><h2>PDF Gallery</h2>'
            html_string += f'<div class="{gallery_class}">'

            for doc_id, pdf_path in document_images.items():
                # Same coercion as the image branch above: escape needs str, and
                # colliding converted keys render once per ordered input entry.
                doc_id = str(doc_id)
                pdf_path = str(pdf_path)
                if not interactive:
                    html_string += _pdf_link_item(doc_id, pdf_path)
                    continue
                html_string += f'''
                    <div class="pdf-item" data-doc-id="{html.escape(doc_id)}" data-pdf-path="{html.escape(pdf_path)}">
                        <div class="pdf-container">
                            <canvas id="pdf-canvas-{html.escape(doc_id)}" class="pdf-canvas"></canvas>
                            <div class="pdf-loading" id="pdf-loading-{html.escape(doc_id)}">Loading PDF...</div>
                            <div class="pdf-error" id="pdf-error-{html.escape(doc_id)}" style="display: none;">Error loading PDF</div>
                        </div>
                        <p><strong>{html.escape(doc_id)}</strong></p>
                    </div>
                    '''

            html_string += '</div></div>'
        return html_string

    def generate_decision_metrics(self) -> str:
        """Decision metrics section (#469): a headline table, then per field a
        reliability diagram and a risk-coverage plot.

        Returns "" when the results carry no decision metrics, so a report
        without them is unchanged. Field names, labels and kinds are
        user-controlled and every one is escaped.
        """
        dm = DataExtractor.extract_decision_metrics(self.results)
        if dm is None:
            return ""
        fields = dm["fields"]
        try:
            curves = DataExtractor.extract_risk_coverage(dm)
        except (KeyError, TypeError, ValueError, IndexError):
            # No usable per-decision records (e.g. hand-built metrics): the
            # table and reliability diagrams still render.
            curves = {}

        out = '<div class="section" id="decision-metrics"><h2>Decision Metrics</h2>'
        out += (
            "<p>Choice, Score and Noul fields. Confidence is the probability of the "
            "predicted answer. Accuracy counts missing answers as wrong; calibration "
            "uses answered decisions only.</p>"
        )
        out += '<table class="data-table" id="decision-metrics-table"><thead><tr>'
        for head in ("Field", "Type", "Options", "Coverage", "Accuracy", "F1 / QWK", "AUROC", "ECE (mass)", "AURC"):
            out += f"<th>{head}</th>"
        out += "</tr></thead><tbody>"
        for name, f in fields.items():
            f = f if isinstance(f, dict) else {}
            corr = f.get("correctness") if isinstance(f.get("correctness"), dict) else {}
            cal = f.get("calibration") if isinstance(f.get("calibration"), dict) else {}
            cov = corr.get("coverage") if isinstance(corr.get("coverage"), dict) else {}
            kind = str(f.get("kind", ""))
            metric_key, metric_name = _HEADLINE.get(kind, (None, ""))
            headline = _fmt(corr.get(metric_key)) if metric_key else "-"
            if metric_name and headline != "-":
                headline += f" ({metric_name})"
            ok, missing = _finite(cov.get("ok")), _finite(cov.get("missing"))
            rejected = _finite(cov.get("rejected")) or 0
            coverage = _fmt(cov.get("ratio"))
            if ok is not None and missing is not None:
                coverage += f" ({int(ok)} of {int(ok + missing + rejected)}"
                coverage += f", {int(rejected)} rejected)" if rejected else ")"
            aurc = (curves.get(name) or {}).get("aurc")
            out += (
                "<tr>"
                f"<td>{_esc(name)}</td>"
                f"<td>{_esc(kind)}</td>"
                f"<td>{_labels(f.get('labels'))}</td>"
                f"<td>{_esc(coverage)}</td>"
                f"<td>{_esc(_fmt(corr.get('accuracy')))}</td>"
                f"<td>{_esc(headline)}</td>"
                f"<td>{_esc(_fmt(cal.get('auroc')))}</td>"
                f"<td>{_esc(_fmt(cal.get('ece_mass')))}</td>"
                f"<td>{_esc(_fmt(aurc))}</td>"
                "</tr>"
            )
        out += "</tbody></table>"

        for name, f in fields.items():
            f = f if isinstance(f, dict) else {}
            cal = f.get("calibration") if isinstance(f.get("calibration"), dict) else {}
            out += (
                '<div class="decision-field" style="margin-top: 24px;">'
                f'<h3>{_esc(name)} <span style="color: #6c757d; font-weight: normal;">({_esc(f.get("kind", ""))})</span></h3>'
                '<div style="display: flex; flex-wrap: wrap; gap: 24px;">'
                f'{self.viz_engine.generate_reliability_diagram(str(name), cal.get("ece_mass_bins"))}'
                f'{self.viz_engine.generate_risk_coverage_plot(str(name), curves.get(name))}'
                "</div></div>"
            )
        out += "</div>"
        return out


# kind -> (correctness key, display name) for the table's F1 / QWK column.
_HEADLINE = {"choice": ("macro_f1", "macro-F1"), "noul": ("f1", "F1"), "score": ("qwk", "QWK")}
_MAX_LABELS = 8


def _labels(labels) -> str:
    """Escaped, comma-separated option labels, truncated after ``_MAX_LABELS``."""
    if not isinstance(labels, (list, tuple)):
        return "-"
    shown = ", ".join(_esc(lab) for lab in labels[:_MAX_LABELS])
    if len(labels) > _MAX_LABELS:
        shown += f" (+{len(labels) - _MAX_LABELS} more)"
    return shown
