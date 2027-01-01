"""
Tests for EvaluationHTMLReporter class with comprehensive error handling.
"""

import os
import shutil
import tempfile
from unittest.mock import Mock, mock_open, patch

import numpy as np
import pytest

from stickler.reporting.html.html_reporter import EvaluationHTMLReporter
from stickler.reporting.html.report_config import ReportConfig
from stickler.utils.process_evaluation import ProcessEvaluation


class TestEvaluationHTMLReporter:
    """Test cases for EvaluationHTMLReporter class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.reporter = EvaluationHTMLReporter()
        self.temp_dir = tempfile.mkdtemp()
        self.output_path = os.path.join(self.temp_dir, "test_report.html")
    
    def teardown_method(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_initialization(self):
        """Test EvaluationHTMLReporter initialization."""
        reporter = EvaluationHTMLReporter()
        assert reporter is not None
    
    @patch('builtins.open', new_callable=mock_open)
    @patch('os.makedirs')
    def test_generate_report_success_individual_results(self, mock_makedirs, mock_file):
        """Test successful report generation with individual results."""
  
        individual_results = {
            'overall': {'cm_f1': 0.85, 'cm_precision': 0.90, 'cm_recall': 0.80},
            'fields': {'name': {'cm_f1': 0.90}},
            'non_matches': []
        }
        
        config = ReportConfig()
        
        with patch.object(self.reporter, '_generate_html_content') as mock_generate_html:
            mock_generate_html.return_value = '<html>Test Report</html>'
            
            result = self.reporter.generate_report(
                evaluation_results=individual_results,
                output_path=self.output_path,
                config=config,
                title="Test Report"
            )
        
        assert result.success is True
        assert result.output_path == self.output_path
        assert len(result.errors) == 0
        assert result.metadata["is_bulk"] is False
        assert result.metadata["document_count"] == 1
        
        mock_makedirs.assert_called_once()
        mock_file.assert_called_once_with(self.output_path, 'w', encoding='utf-8')
        mock_generate_html.assert_called_once()
    
    @patch('builtins.open', new_callable=mock_open)
    @patch('os.makedirs')
    def test_generate_report_success_bulk_results(self, mock_makedirs, mock_file):
        """Test successful report generation with ProcessEvaluation results."""
        
        mock_process_eval = Mock(spec=ProcessEvaluation)
        mock_process_eval.document_count = 5
        
        with patch.object(self.reporter, '_generate_html_content') as mock_generate_html:
            mock_generate_html.return_value = '<html>Bulk Report</html>'
            
            result = self.reporter.generate_report(
                evaluation_results=mock_process_eval,
                output_path=self.output_path
            )
        
        assert result.success is True
        assert result.metadata["is_bulk"] is True
        assert result.metadata["document_count"] == 5
    
    def test_generate_report_file_write_error(self):
        """Test report generation with file write permission error."""
        
        individual_results = {'overall': {'cm_f1': 0.85}}
        
        with patch('builtins.open', side_effect=PermissionError("Permission denied")):
            result = self.reporter.generate_report(
                evaluation_results=individual_results,
                output_path="/invalid/path/report.html"
            )
        
        assert result.success is False
        assert len(result.errors) == 1
        assert "Permission denied" in result.errors[0]
    
    
    def test_generate_report_makedirs_error(self):
        """Test report generation with directory creation error."""
        individual_results = {'overall': {'cm_f1': 0.85}}
        
        with patch('os.makedirs', side_effect=OSError("Cannot create directory")):
            result = self.reporter.generate_report(
                evaluation_results=individual_results,
                output_path="/invalid/deep/path/report.html"
            )
        
        assert result.success is False
        assert len(result.errors) == 1
        assert "Cannot create directory" in result.errors[0]
    
    def test_generate_report_invalid_evaluation_results(self):
        """Test report generation with invalid evaluation results."""
        result = self.reporter.generate_report(
            evaluation_results=None,
            output_path=self.output_path
        )
        
        assert result.success is False
        assert len(result.errors) > 0
    
    def test_generate_report_empty_output_path(self):
        """Test report generation with empty output path."""
        individual_results = {'overall': {'cm_f1': 0.85}}
        
        result = self.reporter.generate_report(
            evaluation_results=individual_results,
            output_path=""
        )
        
        assert result.success is False
        assert len(result.errors) > 0
    
    @patch('builtins.open', new_callable=mock_open)
    @patch('os.makedirs')
    def test_generate_report_with_document_files(self, mock_makedirs, mock_file):
        """Test report generation with document files."""
        individual_results = {'overall': {'cm_f1': 0.85}}
        document_files = {
            'doc1': '/path/to/doc1.pdf',
            'doc2': '/path/to/doc2.jpg'
        }
        
        with patch.object(self.reporter, '_copy_files_to_report_dir') as mock_copy_files:
            mock_copy_files.return_value = {
                'doc1': 'images/doc1.pdf',
                'doc2': 'images/doc2.jpg'
            }
            
            with patch.object(self.reporter, '_generate_html_content') as mock_generate_html:
                mock_generate_html.return_value = '<html>Report with docs</html>'
                
                result = self.reporter.generate_report(
                    evaluation_results=individual_results,
                    output_path=self.output_path,
                    document_files=document_files
                )
        
        assert result.success is True
        mock_copy_files.assert_called_once_with(document_files, self.output_path)

    def test_generate_report_accepts_integer_document_file_key(self, tmp_path):
        """The public report API does not silently fail on an integer key (#454)."""
        path = tmp_path / 'scan.png'
        path.write_bytes(b'image data')
        output_path = tmp_path / 'report.html'
        config = ReportConfig(
            include_executive_summary=False,
            include_field_analysis=False,
            include_non_matches=False,
            include_confusion_matrix=False,
        )

        result = self.reporter.generate_report(
            evaluation_results={},
            output_path=str(output_path),
            config=config,
            document_files={1001: path},
        )

        assert result.success is True
        assert output_path.is_file()
        assert 'alt="1001"' in output_path.read_text(encoding='utf-8')

    def test_generate_report_accepts_numpy_key_and_path_in_both_modes(self, tmp_path):
        """generate_report succeeds with a DataFrame-shaped key and Path value (#454)."""
        src = tmp_path / 'scan.png'
        src.write_bytes(b'image data')

        for file_type in ('image', 'pdf'):
            output_path = tmp_path / f'report_{file_type}.html'
            config = ReportConfig(
                document_file_type=file_type,
                include_executive_summary=False,
                include_field_analysis=False,
                include_non_matches=False,
                include_confusion_matrix=False,
            )

            result = self.reporter.generate_report(
                evaluation_results={},
                output_path=str(output_path),
                config=config,
                document_files={np.int64(1001): src},
            )

            assert result.success is True
            assert output_path.is_file()
            assert '1001' in output_path.read_text(encoding='utf-8')

    @pytest.mark.parametrize(
        ("file_type", "attach_document", "heading"),
        [
            ("image", True, "Document Gallery"),
            ("pdf", True, "PDF Gallery"),
            ("image", False, None),
            ("other", True, None),
        ],
    )
    def test_sections_included_reports_document_gallery(
        self, tmp_path, file_type, attach_document, heading
    ):
        attachment = tmp_path / "sample"
        attachment.write_bytes(b"document fixture")
        output_path = tmp_path / "report.html"
        config = ReportConfig(
            document_file_type=file_type,
            include_executive_summary=False,
            include_field_analysis=False,
            include_non_matches=False,
            include_confusion_matrix=False,
        )

        result = self.reporter.generate_report(
            {},
            str(output_path),
            config=config,
            document_files={"doc": str(attachment)} if attach_document else None,
        )

        assert result.success
        report = output_path.read_text(encoding="utf-8")
        if heading:
            assert f"<h2>{heading}</h2>" in report
            assert result.sections_included == ["document_gallery"]
        else:
            assert "<h2>Document Gallery</h2>" not in report
            assert "<h2>PDF Gallery</h2>" not in report
            assert result.sections_included == []

    def test_report_omits_gallery_when_no_document_files_resolve(self, tmp_path):
        output_path = tmp_path / "report.html"
        with patch.object(self.reporter, "_copy_files_to_report_dir", return_value={}):
            result = self.reporter.generate_report(
                {}, str(output_path), document_files={"doc": "sample.png"}
            )

        assert result.success
        assert "document_gallery" not in result.sections_included
        assert "<h2>Document Gallery</h2>" not in output_path.read_text(encoding="utf-8")

    def test_copy_files_to_report_dir_same_basename_keeps_both(self):
        """Files with the same basename in different folders must not overwrite each other."""
        source_dir = tempfile.mkdtemp()
        paths = {}
        for doc_id, content in (("doc1", "DOC1"), ("doc2", "DOC2"), ("doc3", "DOC1")):
            folder = os.path.join(source_dir, doc_id)
            os.makedirs(folder)
            paths[doc_id] = os.path.join(folder, "page.png")
            with open(paths[doc_id], "w") as f:
                f.write(content)
        # doc4 reuses doc1's file: it should share the same copy
        paths["doc4"] = paths["doc1"]

        try:
            result = self.reporter._copy_files_to_report_dir(paths, self.output_path)

            assert result["doc1"] == "images/page.png"
            assert result["doc4"] == result["doc1"]
            assert len({result["doc1"], result["doc2"], result["doc3"]}) == 3
            report_dir = os.path.dirname(self.output_path)
            for doc_id, expected in (("doc1", "DOC1"), ("doc2", "DOC2"), ("doc3", "DOC1")):
                with open(os.path.join(report_dir, result[doc_id])) as f:
                    assert f.read() == expected
        finally:
            shutil.rmtree(source_dir, ignore_errors=True)

    def test_copy_files_to_report_dir_success(self):
        """Test successful file copying to report directory."""
        # Create temporary source files
        source_dir = tempfile.mkdtemp()
        source_file1 = os.path.join(source_dir, "doc1.pdf")
        source_file2 = os.path.join(source_dir, "doc2.jpg")
        
        with open(source_file1, 'w') as f:
            f.write("PDF content")
        with open(source_file2, 'w') as f:
            f.write("Image content")
        
        document_files = {
            'doc1': source_file1,
            'doc2': source_file2
        }
        
        try:
            result = self.reporter._copy_files_to_report_dir(document_files, self.output_path)
            
            assert 'doc1' in result
            assert 'doc2' in result
            assert result['doc1'] == 'images/doc1.pdf'
            assert result['doc2'] == 'images/doc2.jpg'
            
            # Verify files were actually copied
            images_dir = os.path.join(os.path.dirname(self.output_path), "images")
            assert os.path.exists(os.path.join(images_dir, "doc1.pdf"))
            assert os.path.exists(os.path.join(images_dir, "doc2.jpg"))
            
        finally:
            shutil.rmtree(source_dir)
    
    def test_copy_files_to_report_dir_missing_source(self):
        """Test file copying with missing source files."""
        document_files = {
            'doc1': '/nonexistent/path/doc1.pdf',
            'doc2': '/another/missing/doc2.jpg'
        }
        
        result = self.reporter._copy_files_to_report_dir(document_files, self.output_path)
        
        # Should return original paths as fallback
        assert result['doc1'] == '/nonexistent/path/doc1.pdf'
        assert result['doc2'] == '/another/missing/doc2.jpg'
    
    @patch('shutil.copy2', side_effect=OSError("Copy failed"))
    def test_copy_files_to_report_dir_copy_error(self, mock_copy):
        """Test file copying with copy operation error."""
        # Create temporary source file
        source_dir = tempfile.mkdtemp()
        source_file = os.path.join(source_dir, "doc1.pdf")
        
        with open(source_file, 'w') as f:
            f.write("PDF content")
        
        document_files = {'doc1': source_file}
        
        try:
            result = self.reporter._copy_files_to_report_dir(document_files, self.output_path)
            
            # Should return original path as fallback
            assert result['doc1'] == source_file
            
        finally:
            shutil.rmtree(source_dir)
    
    def test_get_sections_included(self):
        """Test sections included determination."""
        config = ReportConfig(
            include_executive_summary=True,
            include_field_analysis=False,
            include_confusion_matrix=True,
            include_non_matches=False
        )
        
        sections = self.reporter._get_sections_included(config)
        
        assert "executive_summary" in sections
        assert "confusion_matrix" in sections
        assert "field_analysis" not in sections
        assert "non_matches" not in sections
    
    def test_get_document_count_process_evaluation(self):
        """Test document count extraction from ProcessEvaluation."""
        mock_process_eval = Mock(spec=ProcessEvaluation)
        mock_process_eval.document_count = 42
        
        count = self.reporter._get_document_count(mock_process_eval)
        assert count == 42
    
    def test_get_document_count_individual_results(self):
        """Test document count extraction from individual results."""
        individual_results = {'overall': {'cm_f1': 0.85}}
        
        count = self.reporter._get_document_count(individual_results)
        assert count == 1
    
    def test_generate_title_bulk_results(self):
        """Test title generation for bulk results."""
        mock_process_eval = Mock(spec=ProcessEvaluation)
        mock_process_eval.document_count = 15
        
        with patch.object(self.reporter, '_get_document_count', return_value=15):
            title = self.reporter._generate_title(mock_process_eval, True)
        
        assert title == "Evaluation Report - 15 Documents"

    def test_bulk_title_never_shows_none_document_count(self):
        """A ProcessEvaluation without document_count counts as 1, not None (#467)."""
        results = ProcessEvaluation(metrics={})

        assert "- 1 Document" in self.reporter._generate_title(results, True)
        assert self.reporter._get_document_count(results) == 1

    def test_generate_report_never_shows_none_document_count(self):
        """generate_report's metadata and bulk page title use the count (#467)."""
        report = self.reporter.generate_report(ProcessEvaluation(metrics={}), self.output_path)
        with open(self.output_path, encoding='utf-8') as f:
            page = f.read()

        assert report.success, report.errors
        assert report.metadata["document_count"] == 1
        assert '<title>Evaluation Report - 1 Document' in page

        report = self.reporter.generate_report({'overall': {}, 'document_count': 7}, self.output_path)

        assert report.success, report.errors
        assert report.metadata["document_count"] == 7

    def test_get_document_count_reads_a_results_dict_key(self):
        """_get_document_count reads a results dict's document_count key (#467)."""
        assert self.reporter._get_document_count({'overall': {}, 'document_count': 7}) == 7

    def test_generate_title_individual_results(self):
        """Test title generation for individual results."""
        individual_results = {'overall': {'cm_f1': 0.85}}
        
        title = self.reporter._generate_title(individual_results, False)
        assert title == "Evaluation Report"
    
    @patch('builtins.open', new_callable=mock_open, read_data="body { color: blue; }")
    def test_get_basic_css_success(self, mock_file):
        """Test successful CSS loading."""
        css_content = self.reporter._get_basic_css()
        
        assert css_content == "body { color: blue; }"
        mock_file.assert_called_once()
    
    @patch('builtins.open', side_effect=FileNotFoundError("CSS file not found"))
    def test_get_basic_css_file_not_found(self, mock_file):
        """Test CSS loading with missing file."""
        css_content = self.reporter._get_basic_css()
        
        assert css_content is None
    
    @patch('builtins.open', new_callable=mock_open, read_data="console.log('test');")
    def test_load_javascript_file_success(self, mock_file):
        """Test successful JavaScript loading."""
        js_content = self.reporter._load_javascript_file()
        
        assert js_content == "console.log('test');"
        mock_file.assert_called_once()
    
    @patch('builtins.open', side_effect=FileNotFoundError("JS file not found"))
    def test_load_javascript_file_not_found(self, mock_file):
        """Test JavaScript loading with missing file."""
        js_content = self.reporter._load_javascript_file()
        
        assert js_content == "// JavaScript file not found"
    
    def test_build_html_document_basic(self):
        """Test basic HTML document building."""
        sections = ['<div>Section 1</div>', '<div>Section 2</div>']
        title = "Test Report"
        
        with patch.object(self.reporter, '_get_basic_css', return_value="body { margin: 0; }"):
            html = self.reporter._build_html_document(sections, title)
        
        assert '<!DOCTYPE html>' in html
        assert '<title>Test Report</title>' in html
        assert '<h1>Test Report</h1>' in html
        assert '<div>Section 1</div>' in html
        assert '<div>Section 2</div>' in html
        assert 'body { margin: 0; }' in html
        assert 'Generated by Stickler' in html
    
    def test_build_html_document_with_individual_docs(self):
        """Test HTML document building with individual documents."""
        sections = ['<div>Section 1</div>']
        title = "Test Report"
        individual_docs = [{'doc_id': 'doc1', 'field': 'value'}]
        mock_schema = Mock()
        
        with patch.object(self.reporter, '_get_basic_css', return_value=""):
            with patch.object(self.reporter, '_get_javascript', return_value="<script>test();</script>"):
                html = self.reporter._build_html_document(sections, title, individual_docs, mock_schema)
        
        assert '<script>test();</script>' in html
    
    @patch('stickler.reporting.html.utils.data_extractors.DataExtractor.extract_all_field_thresholds')
    def test_get_javascript_with_data(self, mock_extract_thresholds):
        """Test JavaScript generation with individual documents and schema."""
        individual_docs = [{'doc_id': 'doc1', 'metrics': {'f1': 0.85}}]
        mock_schema = Mock()
        mock_extract_thresholds.return_value = {'field1': 0.8, 'field2': 0.9}
        
        with patch.object(self.reporter, '_load_javascript_file', return_value="function test() {}"):
            js_content = self.reporter._get_javascript(individual_docs, mock_schema)
        
        assert 'function test() {}' in js_content
        assert 'initializeDocumentData(' in js_content
        assert '"doc_id": "doc1"' in js_content
        assert '"field1": 0.8' in js_content
        mock_extract_thresholds.assert_called_once_with(mock_schema)


class TestEvaluationHTMLReporterIntegration:
    """Integration tests for EvaluationHTMLReporter."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.reporter = EvaluationHTMLReporter()
        self.temp_dir = tempfile.mkdtemp()
    
    def teardown_method(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_end_to_end_report_generation(self):
        """Test complete end-to-end report generation."""
        individual_results = {
            'overall': {
                'cm_f1': 0.85,
                'cm_precision': 0.90,
                'cm_recall': 0.80,
                'cm_accuracy': 0.92
            },
            'fields': {
                'name': {'cm_f1': 0.90, 'cm_precision': 0.95, 'cm_recall': 0.85},
                'price': {'cm_f1': 0.80, 'cm_precision': 0.85, 'cm_recall': 0.75}
            },
            'confusion_matrix': {
                'overall': {'tp': 20, 'tn': 15, 'fp': 3, 'fn': 7}
            },
            'non_matches': [
                {
                    'field_path': 'category',
                    'non_match_type': 'EXTRA',
                    'ground_truth_value': None,
                    'prediction_value': 'Electronics'
                }
            ]
        }
        
        output_path = os.path.join(self.temp_dir, "integration_test_report.html")
        config = ReportConfig(
            include_executive_summary=True,
            include_field_analysis=True,
            include_confusion_matrix=True,
            include_non_matches=True
        )
        
        result = self.reporter.generate_report(
            evaluation_results=individual_results,
            output_path=output_path,
            config=config,
            title="Integration Test Report"
        )
        
        # Verify result
        assert result.success is True
        assert result.output_path == output_path
        assert len(result.errors) == 0
        assert "executive_summary" in result.sections_included
        assert "field_analysis" in result.sections_included
        assert "confusion_matrix" in result.sections_included
        assert "non_matches" in result.sections_included
        
        # Verify file was created and contains expected content
        assert os.path.exists(output_path)
        
        with open(output_path, 'r', encoding='utf-8') as f:
            html_content = f.read()
        
        assert '<!DOCTYPE html>' in html_content
        assert 'Integration Test Report' in html_content
        assert 'Executive Summary' in html_content
        assert 'Field Performance Analysis' in html_content
        assert 'Confusion Matrix' in html_content
        assert 'Non-Matches Analysis' in html_content
        assert '0.850' in html_content  # F1 score
        assert 'name' in html_content
        assert 'price' in html_content
        assert 'category' in html_content


def _dataframe_report(tmp_path, doc_ids):
    """Build a report from a DataFrame with the given ids, embedding the JSONL."""
    import json

    import pandas as pd

    from stickler import StructuredModel
    from stickler.reporting.html.html_reporter import EvaluationHTMLReporter
    from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
        BulkStructuredModelEvaluator,
    )

    class Invoice(StructuredModel):
        vendor: str

    jsonl = tmp_path / "results.jsonl"
    df = pd.DataFrame(
        [
            {
                "doc_id": doc_id,
                "expected": json.dumps({"vendor": "Acme"}),
                "predicted": json.dumps({"vendor": "Globex" if i == 0 else "Acme"}),
            }
            for i, doc_id in enumerate(doc_ids)
        ]
    )
    results = BulkStructuredModelEvaluator(
        Invoice, individual_results_jsonl=str(jsonl)
    ).evaluate_dataframe(df)
    out = tmp_path / "report.html"
    reporter = EvaluationHTMLReporter()
    report = reporter.generate_report(
        results, str(out), individual_results_jsonl_path=str(jsonl)
    )
    assert report.success, report.errors
    return reporter, jsonl, out.read_text(encoding="utf-8")


def test_an_integer_doc_id_is_embedded_as_the_string_the_page_selects(tmp_path):
    """The per-document view finds a document with ``d.doc_id === docId``, where
    ``docId`` is the dropdown value, always a string. An id embedded as a number
    matched nothing, so selecting it left every section on aggregate numbers."""
    reporter, jsonl, page = _dataframe_report(tmp_path, [1001, 1002])
    assert [d["doc_id"] for d in reporter._load_individual_results(str(jsonl))] == [
        "1001",
        "1002",
    ]
    assert '"doc_id": "1001"' in page
    assert '"doc_id": 1001' not in page


def test_the_pdf_viewer_disables_eval(tmp_path):
    """pdf.js 3.11.174 runs script from a crafted font unless eval is off
    (CVE-2024-4367). The viewer ships only with per-document data."""
    _, _, page = _dataframe_report(tmp_path, ["doc1"])
    assert "getDocument({ url, isEvalSupported: false })" in page
    assert "getDocument(url)" not in page
