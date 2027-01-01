# HTML reporting tests

Tests for `src/stickler/reporting/html/`, whose own README documents the module.

| file | covers |
|---|---|
| `test_data_extractors.py` | `DataExtractor`, the single place the renderers read results from |
| `test_section_generator.py` | each `SectionGenerator` section's HTML, with `DataExtractor` patched |
| `test_html_reporter.py` | `HTMLReporter` orchestration and file output |
| `test_visualization_engine.py` | the chart and gauge fragments |
| `test_report_config.py` | `ReportConfig` validation |
| `test_pdf_document_ids.py` | PDF loading, navigation and failure display for literal document IDs, using the Node.js DOM/PDF.js adapter in `pdf_document_ids.cjs`; skips when Node.js is absent |
| `test_document_gallery_visibility.py` | the document gallery is shown when the page has no script to reveal it, with links in place of the PDF viewer |
| `test_output_validation.py` | well-formedness and escaping of the emitted HTML |
| `test_html_non_match_records.py` | the non-match section driven end to end, no mocks |
| `test_decision_metrics_section.py` | the Decision Metrics section (#469) end to end: presence, byte-for-byte unchanged without it, escaping of hostile field names and labels, well-formedness |
| `test_report_options.py` | `image_thumbnail_size` limits gallery images; `model_schema` shows each field's threshold, checked against the one the comparison applies |
| `test_script_embedding.py` | document data in `<script>` cannot end the block (#431), byte-identical escaping |
| `test_script_embedding_nonfinite.py` | NaN/inf read from the JSONL as `null`, so the payload parses as strict JSON; one reaching `_json_for_script` raises (#450). The writer side is `../../structured_object_evaluator/test_jsonl_nonfinite.py` |
| `test_correct_empty_scores.py` | a field that is correctly empty shows `-` for precision, recall and F1, not 0.000 (#915); the page's document filter is checked through `correct_empty_scores.cjs`, which skips when Node.js is absent |
| `test_field_name_escaping.py` | a field name with `<>&'"` from a config or a JSON Schema is escaped in the performance and non-matches table cells (#451) |
| `test_caller_strings_render_as_text.py` | one marker in field names, values, doc ids, the title and gallery keys and paths, through every gallery mode with and without the JSONL; the parsed page has no injected element, attribute or `javascript:` URL, whatever code built the HTML (#449) |

## Mocking boundary, and why one file deliberately crosses it

`test_section_generator.py` patches `DataExtractor.extract_non_matches` and friends, which
keeps each section's HTML independent of how results are shaped. The cost is that a defect
living *at* that boundary is invisible: a patched return value replaces exactly the code under
suspicion.

That is how #411 survived. `extract_non_matches` returned `[]` both when records had been
collected and were empty and when they were never collected at all, and the renderer turned
the second case into `No non-matches found.` over a document with a field scoring `0.0`.
Every section test passed throughout, because each one supplied its own list.

So when the question is *what the renderer decides about real results*, build the results for
real. `test_html_non_match_records.py` does that: actual `compare_with()` dicts and an actual
`BulkStructuredModelEvaluator`, through `SectionGenerator` with no patching. Add to it rather
than to the mocked file whenever a change concerns which conclusion the report draws, as
opposed to which markup it emits.

## Record semantics the tests pin

Three states, and they must stay distinguishable:

- `None`: no records collected. `compare_with()` writes the `non_matches` key only under
  `document_non_matches=True`, with or without `evaluator_format=True`, and `ProcessEvaluation.non_matches` is `None` when the bulk
  evaluator was built with `document_non_matches=False`. Says nothing about whether fields
  matched, so the section reports the records as missing. A bulk result that has no records and
  was given a result without the key keeps `non_matches == []` but renders the same way (#425).
- `[]`: collected, none produced. The only state that may claim success, and only when no document
  raised: a document that raised was never compared (#425). An `errors` record with an
  `accumulator` key does not count, since its document was compared. Under `elide_errors=True` a
  document that raised leaves no record, so the section still claims success.
- a populated list: rendered as the table, capped by `ReportConfig.max_non_matches_displayed`.

The terminal printers in `structured_object_evaluator/utils/pretty_print.py` carry the same
three-state rule. They are separate implementations; unifying them is tracked by #137.
