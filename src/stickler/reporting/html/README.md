# HTML Reporting Module

The HTML reporting module generates comprehensive, interactive HTML reports from evaluation results. It creates visual dashboards with performance metrics, field analysis, confusion matrices, and detailed breakdowns of evaluation outcomes.

## Features

- **Executive Summary** - Overall performance metrics with visual gauges
- **Field Analysis** - Per-field performance breakdown with color-coded charts
- **Confusion Matrix** - Visual representation of classification results
- **Non-Matches Analysis** - Detailed view of misclassified items
- **Decision Metrics** - For Choice, Score and Noul fields (#469): a headline table, a reliability diagram and a risk-coverage plot per field
- **Interactive Elements** - Expandable sections and detailed document views

## Quick Start

```python
from stickler.reporting.html import EvaluationHTMLReporter
from stickler.reporting.html import ReportConfig

# Initialize the reporter
reporter = EvaluationHTMLReporter()

# Configure report options (optional)
config = ReportConfig(
    include_executive_summary=True,
    include_field_analysis=True,
    include_confusion_matrix=True,
    include_non_matches=True,
    max_non_matches_displayed=100
)

# Generate the report
result = reporter.generate_report(
    evaluation_results=your_evaluation_data,
    output_path="evaluation_report.html",
    config=config,
    title="My Evaluation Report"
)

# Check result
if result.success:
    print(f"Report generated successfully: {result.output_path}")
    print(f"Generation time: {result.generation_time_seconds:.2f}s")
else:
    print(f"Report generation failed: {result.errors}")
```

## Configuration Options

The `ReportConfig` class allows you to customize report generation:

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `include_executive_summary` | bool | True | Include overall performance summary |
| `include_field_analysis` | bool | True | Include per-field performance breakdown |
| `include_confusion_matrix` | bool | True | Include confusion matrix visualization |
| `include_non_matches` | bool | True | Include detailed non-matches analysis |
| `include_decision_metrics` | bool | True | Include the decision metrics section; rendered only when results carry `decision_metrics` |
| `max_non_matches_displayed` | int | 1000 | Maximum number of non-matches to show |
| `document_file_type` | str | "image" | Document display format: "image" or "pdf" |
| `image_thumbnail_size` | Optional[int] | None | Maximum width of document images (pixels); `None` lets them fill the column |
| `color_thresholds` | Dict[str, float] | {"EXCELLENT": 0.8, "GOOD": 0.6, "FAIR": 0.4} | Performance score thresholds for color coding |

## Report Result

The `generate_report()` method returns a `ReportResult` object with:

```python
class ReportResult:
    output_path: str                    # Path to generated HTML file
    success: bool                       # Whether generation succeeded
    generation_time_seconds: float     # Time taken to generate report
    sections_included: List[str]        # List of sections included
    errors: List[str]                   # Any errors encountered
    metadata: Dict[str, Any]           # Additional metadata
```

## Input Data Formats

The reporter accepts two types of evaluation results:

1. **Individual Results**: an `EvalResult` from `stickler.evaluate()`, or a `compare_with()` dictionary, for a single document. An `EvalResult` loaded from JSON has no comparison to report, so the report fails and `errors` says why
2. **Bulk Results**: `ProcessEvaluation` object containing aggregated metrics across multiple documents

Pass `model_schema` (your `StructuredModel` class) to show each field's threshold beside its F1 score, with or without per-document results. The threshold is the similarity one value needs to count as a match, not a target for F1. For a `List[StructuredModel]` field it is the element class's `match_threshold`.

## Generated Report Sections

- **Executive Summary**: Key performance indicators with visual gauges
- **Field Analysis**: Performance breakdown by field with charts and tables
- **Confusion Matrix**: Visual breakdown of true positives, false positives, etc.
- **Non-Matches**: Detailed table of classification errors with context
- **Decision Metrics**: Present only when `ProcessEvaluation.decision_metrics` exists; otherwise the page is byte-for-byte unchanged. Per field: coverage, accuracy, macro-F1 / F1 / QWK, AUROC, `ece_mass`, AURC; a reliability diagram from `ece_mass_bins`; a risk-coverage curve rebuilt from the per-decision `records`. Charts are inline SVG (no script, no CDN), with `<title>` tooltips. Field names and labels are user-controlled and pass through `html.escape`; numbers are cast to plain `float` before formatting.

## Advanced Usage

### Document File Configuration

Configure how document files are displayed using the `document_file_type` parameter:

```python
# For image files (default)
config = ReportConfig(document_file_type="image")

# For PDF files with interactive viewer
config = ReportConfig(document_file_type="pdf")

# Include document files in the report
document_files = {
    "doc_1": "/path/to/document1.pdf",  # or .jpg, .png, etc.
    "doc_2": "/path/to/document2.pdf"
}

result = reporter.generate_report(
    evaluation_results=bulk_results,
    output_path="detailed_report.html",
    config=config,
    document_files=document_files,
    individual_results_jsonl_path="individual_results.jsonl",
    model_schema=MyStructuredModel
)
```

**Image mode** displays documents as static thumbnails, while **PDF mode** provides an interactive viewer with page navigation controls using PDF.js.

With `individual_results_jsonl_path`, documents appear beside the metrics when you select a document and choose **Show Documents**. Without it, there is no document to select, so the gallery shows every image, or a link to every PDF.

### Viewing Reports with PDF Support

For reports with PDF documents, it's recommended to serve the HTML file through a local web server to ensure proper PDF rendering:

```bash
# Navigate to the directory containing your HTML report
cd /path/to/your/report/directory

# Start a local web server
python -m http.server 8080

# Open your browser and navigate to:
# http://localhost:8080/your_report.html
```

This is especially important for PDF mode, as browsers may block PDF.js functionality when opening HTML files directly from the file system due to CORS restrictions.

The generated HTML report is self-contained and can be opened directly in any web browser for interactive viewing (though PDF features work only when served via HTTP).
