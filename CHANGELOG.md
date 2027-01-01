# Changelog

All notable changes to this project are documented here. The format is based
on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html), except that
a breaking change an earlier release announced ships in a minor release. See
[RELEASING.md](RELEASING.md#what-counts-as-a-breaking-change) for what counts
as breaking.

Each release links to full notes on the
[GitHub Releases page](https://github.com/awslabs/stickler/releases).

## [Unreleased]

### Added

- **`cutoff_table` and `disagreements` in `stickler.decisions`** measure answers
  scored outside Stickler, from plain arrays. `cutoff_table` reports what each
  confidence cut-off accepts, with a 95% upper bound on its error rate;
  `disagreements` lists the cases whose answer differs from the reference.
- **Unmatched list items vetoed by `required_match` now name the failing field(s).**
  `non_matches` records carry `required_match_failed` (deduplicated list of
  failing field names across candidate pairs) and append it to `reason`; the
  static and interactive HTML reports display it inside the Type column
  ([#883](https://github.com/awslabs/stickler/issues/883)).
- **`CurrencyComparator` compares an amount and its currency.** `"$1,250.00"`
  matches `"USD 1250"` but neither `"€1,250.00"` nor `"1250.00"`, and
  `"1.250,00 €"` and `"1 250,00 kr"` read as 1250.00. `NumericComparator` reads
  what it did before
  ([#890](https://github.com/awslabs/stickler/issues/890)).
- **`NumericComparator(strip_units=False)` reads a value only when it is a
  number and nothing else.** `"10 kg"` then matches neither `"10 lb"` nor `"10"`.
  The default, `True`, compares only the number and keeps every score
  ([#890](https://github.com/awslabs/stickler/issues/890)).
- **`BulkStructuredModelEvaluator` accepts plain Pydantic objects.** Pass a
  plain class as `target_schema` and ordinary instances to `update()`; they
  score as `stickler.evaluate()` scores them. Upgrade note: plain instances
  were recorded as errors and reported as F1 0.0. An input that is not a
  Pydantic model or `None`, such as a dict, now raises `TypeError`, and so does
  a plain instance of an unrelated class. Such an input was recorded as an
  error, except a dict prediction against a `StructuredModel`, which scored as
  all misses with no error. The docs never allowed these: the
  [Bulk Evaluation guide](https://github.com/awslabs/stickler/blob/v1.1.0/docs/docs/Guides/Evaluation/bulk-evaluation.md?plain=1#L34)
  accepted "any `StructuredModel` subclass" and validated inputs against it.
  State saved by an evaluator built with `from_pydantic(Invoice)` is labelled
  `InvoiceEval` and one built with `Invoice` is labelled `Invoice`, so the two
  cannot be merged
  ([#828](https://github.com/awslabs/stickler/issues/828)).
- `ComparableField(required_match=True)` now accepts `Enum` and `Literal`
  fields, including their `Optional` forms, for labels used in list
  matching. These labels default to exact comparison at threshold 1.0
  ([#682](https://github.com/awslabs/stickler/issues/682)).
- **A union field round-trips through JSON Schema.** `to_json_schema()` writes
  `Union[int, str]` as `"type": ["integer", "string"]` and a union with a
  mapping or list arm as `anyOf`, on its own and as a list element at any
  depth. Upgrade note: these were written as `"type": "string"` with a
  `UserWarning`, or with none inside a nested list, and the rebuilt model
  rejected values the original accepts. A union with a tuple arm, a list of
  models as an arm, or an arm JSON Schema has no type for is still a string and
  still warns, now inside a nested list too. `from_json_schema()` also ignores
  `alias` beside `anyOf`, as it does beside a type, instead of raising
  ([#426](https://github.com/awslabs/stickler/issues/426)).

- **A fixed-length `Tuple` field round-trips through JSON Schema.**
  `to_json_schema()` writes it as an array with `prefixItems`, `minItems` and
  `maxItems`, and `from_json_schema()` reads `prefixItems` with no `items`
  schema as `Tuple[...]`. This covers a tuple in a list or in another tuple.
  Upgrade note: such a field was written as `"type": "string"` with a
  `UserWarning`, and the model rebuilt from it rejected the tuple. A tuple of
  any length, or with an element JSON Schema has no type for, is still written
  that way. Read by `from_json_schema()`, `prefixItems` alone used to raise
  "Array type must specify 'items' schema"
  ([#636](https://github.com/awslabs/stickler/issues/636)).
- **`stickler.evaluate()` returns a typed `EvalResult` with the same shape for
  every document.** New: `fields` (every path in the model, typed),
  `field_comparisons`, `failures`, `overall`, `aggregate`, `doc_id`, and
  `result["billing.city"]` lookup. `print(result)` shows the verdict, what failed
  and every field, and `model_dump_json()` saves a result that loads back.
  Existing attributes keep their values. `Counts`, `FieldResult` and
  `FieldComparison` are exported from `stickler`
  ([#728](https://github.com/awslabs/stickler/issues/728)).
- **Bulk results are typed too.** `BulkStructuredModelEvaluator.compute()` returns
  a `ProcessEvaluation` with `overall`, `fields`, `weighted_overall_score`,
  `precision`, `recall`, `f1` and `accuracy`, and `result["billing.city"]`
  lookup. `update()` returns the document's `EvalResult` instead of `None`, and
  `keep_documents=True` keeps a summary of every document. `get_state()` and
  `save_metrics()` now always carry a `"documents"` key (`None` unless
  `keep_documents=True`). `print(result)` now
  shows a report. `metrics`, `field_metrics` and the other attributes keep their
  values. `BulkStructuredModelEvaluator`, `ProcessEvaluation`, `FieldMetrics` and
  `DocumentSummary` are exported from `stickler`. In saved JSON, every `Counts` carries
  `precision`, `recall`, `f1` and `accuracy` beside its counts, so `result.f1`
  is `overall.f1` in the JSON and `result["vendor"].f1` is
  `fields.vendor.overall.f1`. Loading recomputes them. Upgrade note: a dumped
  `ProcessEvaluation` gains `schema_version`, `weighted_overall_score`,
  `overall`, `fields` and `documents` keys; the keys it had keep their values
  ([#728](https://github.com/awslabs/stickler/issues/728)).

- **Saved results record the stickler release that scored them.** `EvalResult`
  and `ProcessEvaluation` have `stickler_version`, and `save_metrics()` writes it
  under `metadata`, so a difference between two saved runs can be traced to an
  upgrade. `get_state()` carries it. It is `None` for totals whose documents
  were scored by different releases, or added from saved `compare_with()` results
  ([#885](https://github.com/awslabs/stickler/issues/885)).

- `print_confusion_matrix` accepts `show_aggregates` to control the
  `[aggregate]` marker on rows with child field metrics (#784).

- **`SticklerScorer` for MLflow GenAI evaluation**
  ([#372](https://github.com/awslabs/stickler/issues/372)).
  `pip install "stickler-eval[mlflow]"`, then
  `SticklerScorer(model=Invoice)` in `mlflow.genai.evaluate` grades
  structured output field by field: one numeric Feedback per top-level
  field plus overall/precision/recall/f1, so each field gets its own
  metric and `result_df` column. A prediction that fails validation
  scores 0 on every field instead of dropping out of the means.
  In-process only; `.register()` needs an upstream MLflow allowlist
  change.

### Changed

- HTML reports now pin `pdf.js` 3.11.174 and its worker from cdnjs with
  SHA-512 Subresource Integrity hashes (`integrity` and `crossorigin="anonymous"`
  on the script tag, and SRI-verified `fetch()` + blob URL for the worker) so a
  modified CDN file fails closed
  ([#852](https://github.com/awslabs/stickler/issues/852)).
- **Matching a list with `required_match` fields is faster.** A pair that a
  required field vetoes is no longer scored, and each required field's
  threshold is resolved once per class. Scores, counts and pairings do not
  change ([#681](https://github.com/awslabs/stickler/issues/681)). Upgrade note:
  a comparator on a required field that returns NaN or a negative score now
  always raises `ValueError`. The Custom Comparators guide requires a score
  between 0.0 and 1.0.
- `LLMComparator` asks the model for a structured verdict (one boolean
  `match` field), so a correct but chatty reply such as
  `True, they are equivalent.` no longer scores 0.0. If the structured call
  fails for any reason but missing credentials or throttling, for example on a
  model without tool use, it asks again for one word and reads the reply
  strictly, as before. Only that fallback prompt asks for one word. Each
  comparison now starts from an empty agent history, so earlier comparisons no
  longer ride along in later prompts (#584).
- **`FuzzyComparator` raises `ValueError` for an unknown or non-string
  `method`.** Upgrade note: a config with a typo in `method` now fails to load.
  An unknown string used to score as `ratio`, but the Comparators guide's
  `method` row lists the only four: `ratio`, `partial_ratio`,
  `token_sort_ratio` and `token_set_ratio`. Python and config values must use
  one of them.

- Confusion-matrix reports use `[aggregate]` in place of `{obj}` for rows
  with child field metrics. Upgrade note: the marker also appears in
  single-document reports and saved files; pass `show_aggregates=False`
  for unmarked rows (#784).
- **`overall_score` will leave out fields absent on both sides from 1.3.0.**
  Scores do not change in this release. Today such a field counts as 1.0 at full
  weight, so on ten optional fields with one populated, a prediction that found
  nothing scores 0.9 and `matched` is `True`. In 1.3.0 it will score 0.0 and
  `matched` will be `False`. A perfect extraction will still score 1.0, and
  `accuracy` will still credit correct absence. Before upgrading to 1.3.0,
  re-check any threshold you apply to `overall_score`, `matched` or
  `weighted_overall_score`.
  The first comparison in a process that the new rule would score differently
  now emits a `FutureWarning`. If you turn warnings into errors, filter it, or
  each such document fails (the bulk evaluator records it as an error and leaves
  it out of the metrics):
  `warnings.filterwarnings("ignore", message="overall_score changes in stickler 1.3.0")`
  ([#392](https://github.com/awslabs/stickler/issues/392)).

- **`ReportConfig.image_thumbnail_size` and `generate_report(model_schema=)` now
  change the HTML report.** Both were accepted and had no visible effect.
  `image_thumbnail_size` limits the width of document images, and
  `model_schema` shows each field's threshold beside its F1 score.
  Upgrade note: `image_thumbnail_size` now defaults to `None` (full width)
  instead of `200`, so images keep their size unless you set it. A report that
  already sets either option looks different
  ([#784](https://github.com/awslabs/stickler/issues/784)).
- The Strands Evals snapshot now covers NaN predictions when the expected
  lead has no findable fields. The integration tests pin all five NaN verdicts
  ([#458](https://github.com/awslabs/stickler/issues/458)). Test-only; no
  runtime behaviour changes.

- `explain()` reports `required_match` for every field, beside `threshold` and
  `weight` ([#680](https://github.com/awslabs/stickler/issues/680)).

### Performance

- **Comparing nested models no longer takes exponentially longer with depth.**
  `compare()` and `compare_with()` each called the other on every nested model,
  so one field nested 8 levels deep was scored 55 times. It is now scored twice
  at any depth. Scores do not change
  ([#392](https://github.com/awslabs/stickler/issues/392)).

### Fixed

- **A scalar beside a `StructuredModel` in one list scores pair by pair, in
  any element order.** A `List[Union[str, Model]]` whose first element was a
  model raised `AttributeError`; with the string first it scored, but the
  models were scored by their string form. Now a model pair is held to its
  class's bar, a scalar pair to the field's, and a model against anything
  else is one false discovery, as a list mixing plain models and
  `StructuredModel`s already was. Upgrade note: a list that scored today with
  a scalar first can change score and counts: a differing model that counted
  as a true positive by its string form is now a false discovery, and
  `compare()` and `compare_with()` now agree on such a list
  ([#685](https://github.com/awslabs/stickler/issues/685)).
- **Bounding box mAP counts the boxes of extra and below-threshold list items.**
  The boxes of a predicted item with no ground truth were left out, so invented
  items never lowered `mean_ap`. So were both sides' boxes when an item was
  paired below its `match_threshold`, or a nested object was missing on one side.
  They now count as false positives, misses, or a pair compared by IoU. Upgrade
  note: `mean_ap`, `map_50` and `map_75` change, and usually drop, for documents
  with such items, and `coverage` counts each of their boxes.
- **`aggregate` counts every value in the document once.** It skipped the values
  of a list item that was missing, extra or below its `match_threshold`, unless
  no item in the list matched, when it counted items instead. Dropping rows could
  leave `aggregate` F1 at 1.0, and rows dropped from a list inside a list item
  showed in neither `overall` nor `aggregate`, so the documented check for
  mistakes passed. Each value of a missing item is now an FN and of an extra item
  an FA. None in a rejected item is right: each is an FD, and the longer side's
  extras are FN or FA. A nested object missing on one side counts its values the
  same way. Upgrade note: `aggregate` counts, and the precision, recall and F1
  derived from them, change for documents with such items, usually downward.
  `overall`, `overall_score`, `matched` and bulk metrics do not change. To compare
  the fields of an item that is rejected, lower its `match_threshold`.
  `print(result)` now shows the `aggregate` rates on a second line when they
  differ from `overall`
  ([#917](https://github.com/awslabs/stickler/issues/917)).
- **`DateComparator` matches the same text on both sides when it isn't a date.**
  Two identical values such as `"VARIOUS"` or `"ASAP"` scored `0.0`, so a correct
  copy counted as a wrong value. They now score `1.0`, ignoring case and extra
  spaces. Text against a date, and two different texts, still score `0.0`.
  Upgrade note: scores rise for date fields that hold text, including
  `format: date` fields in a JSON Schema
  ([#916](https://github.com/awslabs/stickler/issues/916)).
- **`field_comparisons` reads an empty string or dict as absent, as the counts
  do.** A field that was `""` on one side and `None` on the other counted as a
  true negative, but its row said `false negative` or `false alarm`. That row now
  matches, so `failures` and the printed report leave it out. A value against
  `""` now says `false negative` or `false alarm` instead of `below threshold`.
  Upgrade note: confidence metrics read these rows, so a correctly empty field
  now counts as right, which moves AUROC, Brier score, calibration error and
  error capture. Scores and counts do not change.
- **Bounding box mAP no longer depends on the order of the documents.** Boxes
  with the same `_confidence`, or with none, were ranked in the order they came
  in. With three right boxes and one wrong one, `mean_ap` was 0.752 with the
  wrong box last and 0.564 with it first. Tied boxes now share one point of the
  precision-recall curve, as they already do in `ece_mass` and AURC. Upgrade
  note: `mean_ap`, `map_50` and `map_75` can be lower, never higher, when
  confidences are missing or repeat. With distinct ones they do not change.
- **`NormalizedComparator` now matches equivalent accented letters across case.**
  Upgrade note: With the default settings, `"Μαΐου"` and its uppercase spelling
  now score `1.0` instead of `0.0`. Removing the acute accent still changes the score.
- **Stickler now requires pydantic 2.11.4.** On 2.11.0 to 2.11.3,
  `from_json_schema()` failed for almost every schema with `Could not import JSON
  Schema: to avoid confusion __config__ and __base__ cannot be used together`.
  Upgrade note: a project that pins one of those versions has to move to a newer
  one.
- **Catch forward-referenced nested `required_match` models built via a parent list and warn through nested containers.**
  Direct forward-referenced nested models holding `required_match` fields now
  raise `ValueError` even when instantiated only through a parent's list (where
  `model_rebuild()` is skipped), and models holding `List[Det]` inside a `Dict`
  or nested list now warn that `Det`'s `required_match` is ignored. Remaining
  `required_match` edge cases are documented and tested
  ([#882](https://github.com/awslabs/stickler/issues/882)).
- **Model exports now warn when dropping a model default or losing models inside a nested list.**
  Both `to_json_schema()` and `to_stickler_config()` now emit a `UserWarning`
  when a `Model` or `List[Model]` default holds a model instance (which rebuilds
  as `None`), or when a nested list contains a model directly or inside a
  mapping such as `List[List[Dict[str, Card]]]` (which rebuilds as plain
  `dict`s and can score differently). The Model Export table matches both
  ([#891](https://github.com/awslabs/stickler/issues/891)).
- **The bulk evaluator no longer counts one document twice after a failure.** If
  writing its `individual_results_jsonl` row failed, a counted document also added
  a false negative. It now counts once, and `errors` gets a record with the path
  under `jsonl`. A malformed result passed to `update_from_comparison_result()`
  left part of its counts and non-matches behind; now it adds only its error.
  Upgrade note: totals from a run with such failures change
  ([#507](https://github.com/awslabs/stickler/issues/507)).
- **The HTML report fills the summary and field sections for an `EvalResult`.**
  The summary had no F1, precision, recall or accuracy, and the field section
  said "No field data available". Both now show what a bulk report of the same
  document shows ([#884](https://github.com/awslabs/stickler/issues/884)).
- **`EvaluationHTMLReporter.generate_report()` accepts an `EvalResult`.**
  Passing the result of `stickler.evaluate()` failed with `'EvalResult' object
  has no attribute 'get'`. The report now lists the same non-matches as one
  built from `compare_with(document_non_matches=True)`, with the result's
  `doc_id` in the Document column when it has one
  ([#425](https://github.com/awslabs/stickler/issues/425)).
- **`from_json_schema()` loads a schema with any `title`, and with a field called
  `properties`.** A nested object or list item titled `Box 12 entry` raised
  `x-aws-stickler-model-name must be a valid Python identifier`, though the schema
  never set that key, and so did a definition called `mailing-address`. Such a
  name is now made a valid class name, `Box12Entry`. A field called `properties`
  raised `'str' object has no attribute 'get'`. A default or an example that holds
  a key called `properties` or `examples` is now kept as written. Upgrade note: a
  field called `examples` came with an invented extra field that always counted as
  right. It is gone, so for those schemas `overall_score` and accuracy can be lower
  ([#927](https://github.com/awslabs/stickler/issues/927)).
- **Three deprecation warnings no longer promise removal "in 0.5.0".** The
  `process_confidence` argument, the `{"value", "confidence"}` rich-value shape
  and the `auroc_confidence_metric` result key still work. Their warnings now say
  they will be removed in a future release
  ([#570](https://github.com/awslabs/stickler/issues/570)).
- **`NumericComparator` reads an amount beside a currency abbreviation that ends
  in a dot.** `"Rs. 1,250.00"` read as no number, so it scored 0.0 even against
  itself, and `"Rs. 1,250"` read as 0.1250. Both now read 1250, as do `"kr."`,
  `"S/."`, `"B/."`, `"Rp."` and the other symbols the comparator knows, before or
  after the number.
- **`DateComparator` scores a date near year 9999 or year 1 instead of raising.**
  `"9999-12-31T23:59:59-05:00"`, a common way to write "no expiry", raised
  `OverflowError` against any other timestamp with a UTC offset, itself included,
  so `evaluate()` stopped and the bulk evaluator recorded an error. It now
  matches itself and scores like any other date, and so does a year-less range
  against a range ending 12/31/9999 under `allow_partial_year=True`. Two values
  with an impossible offset, such as `+9999`, score 0.0 instead of raising
  `ValueError`. A pandas `Timestamp` with digits below a microsecond now matches
  another value on the same day; it scored 0.0 before. Upgrade note: a bulk run
  counts documents that used to raise instead of recording an error for each, so
  its totals can change.
- **`examples/notebooks/fixtures/systemone/record_systemone.py` no longer leaks
  `TYPESAFE_API_KEY` in plaintext.** With a key set, the script now refuses to
  start unless `--url` is `https://` or a loopback host (exit code 4), never
  follows a redirect (which would resend the key to whatever host and scheme
  the response names), and no longer hands the key to an `HTTP_PROXY`
  ([#733](https://github.com/awslabs/stickler/issues/733)).
- **`ANLSStarComparator` scores a NumPy number or boolean as its Python
  value.** A `numpy.int64`, `numpy.float32` or `numpy.bool_` inside a `Dict[str, Any]`
  field was refused as having no JSON form, so it warned and scored 0.0
  against an identical copy. A float32 is read by its shortest decimal, so
  `numpy.float32(12.99)` matches `12.99`. `numpy.float64` already scored,
  because it subclasses `float`. Upgrade note: fields holding these values
  score higher, 1.0 instead of 0.0 when both sides are equal.
  `numpy.datetime64` and `numpy.timedelta64` still warn and score 0.0
  ([#765](https://github.com/awslabs/stickler/pull/765)).
- **`ProcessEvaluation.non_matches` is `None`, not `[]`, after state is loaded
  or merged.** `get_state()` does not carry the non-match rows, so after
  `load_state()` or `merge_state()` brought in documents, `non_matches` read as
  an empty list or as only the rows processed in that evaluator, which looks
  like no failures. `load_state()` also kept the rows the evaluator held before.
  For a bulk result, `print_non_matches()` and the HTML report name the cause.
  Upgrade note: code that reads `non_matches` after a load or merge gets `None`;
  to keep the rows from each worker, set `individual_results_jsonl`.
- **`evaluate_dataframe()` records rows that fail to parse or validate.** A bad
  row was skipped silently, with no entry in `errors`, no `fn`, and a message
  only with `verbose=True`, so metrics were computed over fewer documents than
  the frame held. Failed rows are now recorded as document failures the same way
  `update()` records them
  ([#851](https://github.com/awslabs/stickler/issues/851)). Upgrade note: a
  frame with bad rows now reports a higher `fn` and lower recall and F1; pass
  `elide_errors=True` to keep the old counts.
- **`ErrorCaptureAtBudgetMetric` keeps every review budget it is given.** Results
  were keyed by the budget rounded to two decimals, so 0.001, 0.002 and 0.004 all
  landed under `"0.00"`: only the last one was kept, and `value` read its gain
  instead of the middle budget's. Upgrade note: a budget with more than two
  decimals gets a longer key, such as `"0.005"` instead of `"0.01"` and
  `"0.333333"` instead of `"0.33"` for 1/3. Other keys do not change.
- **`stickler.evaluate()` accepts `None` inside a `List[Any]`.** `["x", None]`
  raised a `ValidationError` ("Input should be a valid string") when the field
  was annotated `List[Any]`, `List[object]` or bare `List`, and so did `None` in
  a required `object` field. The `None` now scores as it does in a
  `List[Optional[str]]`, and an exported schema or config marks these values as
  nullable.
- **An `Any` field holding an empty list against a value that is not a list is
  one `field_comparisons` row, `not comparable`.** A number or a boolean raised
  `TypeError` with `document_field_comparisons=True`, so the bulk evaluator
  recorded an error and left the document out. A string gave one row per
  character. Scores and counts do not change.
- **Comparing documents with list fields from several threads is safe.** Every
  comparison shared one munkres solver, which kept its working matrix on
  itself. Threads overwrote each other's matrix, which raised `IndexError` or
  `UnsolvableMatrix`, or rarely gave a wrong score with no error. Every earlier
  release has this. The bulk evaluator records the exception in `errors` and
  leaves the document out of its metrics, and Strands Evals, whose
  `run_evaluations_async()` scores in threads, reports the case as a score of 0.
- **The same lists give the same counts on every install, and munkres is no
  longer a dependency.** Stickler has its own assignment solver. A fresh
  install could get munkres 3.0.0, a rewrite under the same name by a new
  maintainer, which can pick a different one of two equally good pairings than
  1.1.4 did. When pairings of a `List[StructuredModel]` tie on total
  similarity, the one with more pairs meeting `match_threshold` now wins, then
  the one where those pairs are more similar, as lists of values already did;
  before, element order decided. Upgrade note: for such a list the score or the
  counts can move, and so can bulk totals. The score of a dict field that holds
  a list can move too, because its ties may now fall the other way; there
  element order still decides. Totals that differ by less than about 2e-9 can
  count as tied. Other lists do not change. Matching long lists that have
  little in common is much faster
  ([#736](https://github.com/awslabs/stickler/issues/736)).
- **Required and non-`None`-default nullable fields preserve nullability across
  `to_json_schema()` and `to_stickler_config()`.** Upgrade note: a model rebuilt
  from an older export rejected `None` on these fields, whereas one rebuilt from
  a new export accepts `None`, so predictions holding `null` there now build and
  score instead of raising (moving counts). Required nullable fields now export
  as `Optional[...]` (and nullable nested models as `optional_structured_model`)
  in `to_stickler_config()`, `List[Optional[...]]` preserves element
  nullability, a required `StructuredModel` field now exports `"required": true`
  so the rebuilt field remains required, and a required `Optional[List[Model]]`
  warns that `"list_structured_model"` rejects `None` when rebuilt
  ([#727](https://github.com/awslabs/stickler/issues/727)).
- **Strict clustering keeps generated error IDs separate from real groups.**
  Upgrade note: scores may decrease when a correctly classified page has a
  group ID like `ERROR_ROW_0` that previously matched an error ID (#768).
- **`model_from_json()` now rebuilds tuple and set defaults inside `Set`, `Dict`,
  and `Union` annotations (such as `Set[Tuple[int, int]]`,
  `Dict[str, Tuple[int, int]]`, and `Union[List[str], List[Tuple[int, int]]]`)
  via `TypeAdapter`.** Upgrade note: a document that falls back on such a
  default now scores `1.0` against an identical ground truth where it previously
  scored `0.0` because the JSON list default stayed a `list`. For annotations
  that name a tuple or set, `TypeAdapter.validate_python()` also applies
  Pydantic's standard lax coercion to the default (for example `Tuple[int, int]`
  with `["1", "2"]` becomes `(1, 2)`, and `Optional[Union[bool, Set[str]]]` with
  `"false"` becomes `False`), while validation failures, collapsed mapping keys,
  or coercions that introduce `bytes` fall back to the legacy tuple walker.
  Nested set defaults (`Dict[str, Set[int]]`, `List[Set[int]]`) also serialize
  recursively in `to_stickler_config()` and `to_json_schema()`
  ([#714](https://github.com/awslabs/stickler/issues/714)).
- **The HTML report no longer scores a bool or NaN `cm_f1` or `f1`.** A `True`
  was drawn as `1.000`. The report now draws no Overall gauge and no field bar
  for such a value, and the field table shows it as it is, without a colour, as
  the Executive Summary card already did. NumPy numbers are formatted and
  coloured like any other score
  ([#654](https://github.com/awslabs/stickler/issues/654)).
- **Packet ordering counts only documents present in the data.** Upgrade note:
  scores can decrease when a categorical `group_id` retains unused categories
  after filtering. Each absent document previously earned a perfect ordering
  score. Single-page documents still score 1.0 (#766).

- **Strict clustering in the document packet metrics gives every misclassified
  page its own error id even when the page-level DataFrame's index labels
  repeat.** The id was built from the index label, so pages whose labels repeat
  (a frame assembled per document with `pd.concat`, or `read_csv` with
  `index_col=`) shared one id, landed in the same predicted cluster, and were
  scored as correctly grouped: a run where every page class was wrong reported
  `clustering_score` 1.0 instead of 0.0
  ([#752](https://github.com/awslabs/stickler/issues/752)). Upgrade note:
  strict clustering scores move for repeated or colliding index labels, and
  for a missing class label in a `"string"` or pyarrow column, which now
  counts as misclassified. Numeric predicted group ids and categorical label
  columns with different categories now return a score instead of raising
  `TypeError`.
- A class now warns when it is defined if a field holds an object whose
  `required_match` fields are not applied: a `Union` arm, a `Dict` value, a
  `List[List[...]]`, or a list that mixes objects with other values. The
  fields were ignored with no message. Scores do not change
  ([#678](https://github.com/awslabs/stickler/issues/678)).
- `print_evaluation_results(show_aggregates=...)` now controls the
  `[aggregate]` marker on object/list rows with child fields, including plain
  text and file output ([#784](https://github.com/awslabs/stickler/issues/784)).
- **`field_comparisons` now reports raw scores and expands nested lists and
  objects inside `List[StructuredModel]` items the same way as at top level,
  and reports a `None` list against a populated list per element like `[]`**
  ([#418](https://github.com/awslabs/stickler/issues/418)). Scores and
  confusion-matrix counts are unchanged. Upgrade note: `field_comparisons` and
  `failures` have more rows there, with deeper keys such as `items[0].tags[1]`
  where there was one `items[0].tags` row. The confidence, bounding-box and
  decision metrics read these rows, so they now include values nested inside
  list items, which they left out, and their numbers move.
- HTML report results now include rendered image and PDF galleries in
  `sections_included`, so the report summary counts them.
- **Extra fields on `List[StructuredModel]` elements count as false alarms in
  root `overall`.** Upgrade note: root `overall.fa` and `overall.fp` rise by one
  per extra field on a paired list element, including an FD pair below
  `match_threshold`; `fields.<list>.overall.fa` and `aggregate.fa` stay `0`,
  matching a single nested model. Previously,
  `isinstance(gt_val[0].__class__, StructuredModel)` checked whether the class
  object itself was an instance of `StructuredModel`, which always evaluated to
  `False`. This bypassed extra field counting on list elements, causing extra
  fields on models in lists to report `fa = 0`
  ([#439](https://github.com/awslabs/stickler/issues/439)).
- **`NumericComparator` matches a difference exactly at its tolerance.**
  Upgrade note: scores move for a difference exactly at the tolerance, which
  now matches. The exact decimal difference was compared against the float's binary value, so
  `absolute_tolerance=0.3` failed `8.0` against `8.3` while `0.5` passed `2.0`
  against `2.5`. `absolute_tolerance`, `tolerance` and `relative_tolerance` are
  now read as written
  ([#648](https://github.com/awslabs/stickler/issues/648)).
- List matching and ANLS* now reject invalid scores before the solver can
  hang ([#684](https://github.com/awslabs/stickler/issues/684)).
  Upgrade note: the Custom Comparators guide requires `_compare` to return
  a float between 0.0 and 1.0. Scores such as 1.5 now raise `ValueError`
  beyond a rounding allowance of `1e-6`. Semantic and BERT comparators
  now clip scores to this interval, including negative cosine similarities.
- **`raw_similarity_score` on a `List[StructuredModel]` is unclipped inside each
  item, and `explain()` says why such a list scored 0.0.** It averaged each
  item's `overall_score`, whose fields were already clipped at their own
  thresholds: `banana` against `banxxx` at a field threshold of 0.9 reported
  `0.0` and now reports `0.5`. `explain()` gives the list a `verdict` naming
  the thresholds that applied. Upgrade note: `raw_similarity_score`, and
  `raw_similarity` in `explain()`, can rise on these lists. Scores and counts
  do not change ([#437](https://github.com/awslabs/stickler/issues/437)).
- **`LLMComparator` no longer raises `KeyError: 'text'` when the reply does not
  start with a text block**, as with a reasoning model that sends
  `reasoningContent` first. The verdict is read from the reply's text blocks; a
  reply with none still raises, now as a `ValueError` that says so.
- **The HTML report shows the `document_files` gallery when there is no
  `individual_results_jsonl_path`.** The gallery was in the page but hidden,
  and the button that reveals it needs per-document results. Images are now
  visible, and PDFs are links to the copied files
  ([#782](https://github.com/awslabs/stickler/issues/782)).
- `field_comparisons` reports a top-level or nested-model field whose pair
  cannot be compared (a scalar against a list or a dict, or two objects the
  field cannot score as one) as `match: False` with reason `not comparable`,
  as the confusion matrix counts it (one FD). Upgrade note: at a threshold
  of `0.0` such a row read `match: True`, so confidence metrics, which score
  against `match`, move for it. At other thresholds only the reason changes.
  Its `non_matches` record also says `not comparable` instead of describing a
  threshold comparison that never ran; its similarity and counts are unchanged
  ([#509](https://github.com/awslabs/stickler/issues/509)).
- A `field_comparisons` row that meets its threshold only through the `1e-10`
  allowance now reads `within threshold tolerance (<score> vs <threshold>)` for a
  top-level or nested-model field too, where it read `above threshold` (or
  `exact match` at a threshold of `1.0`), and the score is shown in full
  (`0.7999999999999999`, not `0.8`). An `above threshold` or `below threshold`
  reason also shows the full score where three decimals would round it across
  the threshold (`0.7996 < 0.8`, not `0.800 < 0.8`). Every row with the same
  verdict gets its reason from `ThresholdHelper.match_reason`
  ([#462](https://github.com/awslabs/stickler/issues/462)).
- `compare()` scores a tuple or set against a list, dict or model as 0.0 on a
  field that names its comparator, as `compare_with()` already did. **Upgrade
  note:** scores and counts can move. With `PointDistanceComparator`, the pair
  `(1.0, 2.0)` and `[1.0, 2.0]` scored 1.0 from `compare()` and 0.0 from
  `compare_with()`, and a `List[StructuredModel]` paired two such items as a
  true positive whose field score was 0.0. That item is now a false discovery.
  The same mismatch applies to a tuple or set against a dict or model. A tuple
  against a set is unchanged ([#719](https://github.com/awslabs/stickler/issues/719)).

- **`print_confusion_matrix()` shows each field's counts for a standard
  `compare_with()` result.** Every field row printed zeros, and sorting by a
  metric such as `sort_by="f1"` raised `KeyError: 'derived'`. Evaluator-format
  and bulk results already printed correctly
  ([#779](https://github.com/awslabs/stickler/issues/779)).
- **`accept_or_escalate` raises `ValueError` for a `taus` entry or a
  `target_accuracy` that is NaN or outside [0, 1].** Upgrade note: a call that
  passed one of these on 1.1.0 now raises instead of reporting. A NaN or a
  value above 1 gave zero coverage. A value below 0 accepted every answered
  decision. A threshold is a confidence, and "Confidence is the probability of
  the predicted answer" (decision-models guide), so `accept_or_escalate`
  "measures accepting each decision whose confidence is at least `tau`" only
  for a `tau` in [0, 1].
  A generator of `taus` shared by several fields now gives each field its
  rows. On 1.1.0 only the first field got rows
  ([#708](https://github.com/awslabs/stickler/issues/708)).
- **The HTML report's static non-matches table renders a missing, `None`,
  NaN or infinite value as an empty cell.** It printed `None`, `nan` or
  `inf`, while the per-document view showed the same value as an empty cell,
  so the text changed when you picked a document and changed back on return.
  Other values are unchanged and still cut at 100 characters
  ([#578](https://github.com/awslabs/stickler/issues/578)).

- **A Score question with a repeated level name raises `ValueError` when it is
  defined.** Upgrade note: questions that built on 1.1.0 with duplicate level
  names now raise in `model_from_questions`, `model_from_json()` and
  `from_json_schema()`, naming the field. `accept_or_escalate` and
  `confidence_intervals` also raise for `decision_metrics` saved from one,
  naming the affected field.
  Missing required keys in saved records still raise `KeyError`, now naming
  the affected field as well as the missing key.
  The [decision-models guide](docs/docs/Guides/Evaluation/decision-models.md#answers)
  says "Score keys may be level numbers (`"0"`) or level names (`"low"`)",
  and a repeated name does not pick one level
  ([#705](https://github.com/awslabs/stickler/issues/705)).
- **A non-numeric string in a numeric field is scored instead of aborting the
  run.** Upgrade note: under strict validation, including
  `model_validate_json(..., strict=True)`, a numeric string such as `"1234.5"`
  is now kept as a string rather than raising. A prediction holding `"N/A"`,
  `""` or `"see attached"` in a `number` or `integer` property of
  `from_json_schema()`, or a `float` or `int` field of `model_from_json()`,
  raised `ValidationError` when the model was built, so a bulk run stopped at
  that document. Such a string is now kept as written and scored by the field's
  comparator: `NumericComparator` scores `"N/A"` as 0.0 and reads `"١٢٥٠"` as
  1250. A value the numeric type accepts is stored as before (`"1234.50"` still
  becomes `1234.5`); `FieldInfo.annotation`, `to_json_schema()`,
  `to_stickler_config()` and `model_json_schema()` in both modes are unchanged;
  and `model_dump()` returns the kept string. The field's `FieldInfo.metadata`
  now holds the serializer that does that. A ground truth holding such a string
  now builds too; one the comparator cannot read, such as `"N/A"`, scores 0.0
  against every prediction (`""` is absent, so `""` against `""` or `None`
  scores 1.0). Only strings in a numeric or optional numeric field are kept; a
  list or a dict there, an element of a numeric array, a union of two numeric
  types or a mixed numeric enum, and a string in a class written by hand, built
  by `from_pydantic()`, or built by `ModelFactory.create_model_from_fields()` on
  a base that is not itself schema- or config-built, still raise. A decision
  field, such as a `Score`, keeps its own validation, and so does a field a
  subclass redeclares as anything other than a number. `model_dump(mode="json")`
  now writes a `Decimal`, `Fraction` or numpy value set on such a field without
  validation as `model_dump_json()` does
  ([#310](https://github.com/awslabs/stickler/issues/310)).
- **A field rebuilt from an `x-comparison` dict now gets the comparator that
  dict names.** Upgrade note: scores move for affected rebuilt models: two
  disjoint dicts in a `List[Dict]` go from 0.80 to 0.0, and the same date in
  two formats from 0.0 to 1.0, as on the original. For a field with no
  `ComparableField` runtime data, such as
  `Field(json_schema_extra={"x-comparison": ...})`, the comparator was rebuilt
  from a private list of six names, and every other one, including ANLS*,
  Date, Fuzzy, BBoxIoU and Semantic, became `LevenshteinComparator` with no
  warning. It is now resolved through the comparator registry with its
  `comparator_config`. A name the registry does
  not know, or a comparator that fails to build (`LLMComparator` with no
  model, a BERT model that cannot download, a bad `comparator_config`), still
  scores with Levenshtein but emits a `UserWarning` naming the field and the
  reason.
  `x-comparison` now records `comparator_explicit`, so an inferred comparator
  no longer comes back marked as declared, and the rebuilt field gets the
  same read-time comparator swap as the original: a forward-referenced
  `List["Line"]` of plain models scores identical lists 1.0 with ANLS* rather
  than 0.0 with Levenshtein. Its `clip_under_threshold` is kept as exported,
  so it may still zero a partial score the original keeps
  ([#432](https://github.com/awslabs/stickler/issues/432)).
- `to_json_schema()` and `to_stickler_config()` write `required_match`, as
  `x-aws-stickler-required-match` and `"required_match"`, and
  `from_json_schema()` and `model_from_json()` read it. A round trip dropped
  it, so the rebuilt model paired list objects without the veto. A field that
  does not set it exports as before
  ([#679](https://github.com/awslabs/stickler/issues/679)). Upgrade note: a
  model rebuilt from a new export of a model that sets `required_match` now
  scores as the original does, so its scores and counts can move.
- Matching NumPy and Decimal NaN set members now score 1.0.
  Upgrade note: two sets containing matching `numpy.float16`, `numpy.float32`,
  `numpy.longdouble` or `Decimal` NaNs now score 1.0 where 1.1.0 scored 0.0.
  Distinct NumPy NaN families retain distinct keys
  ([#698](https://github.com/awslabs/stickler/issues/698)).
- **`compare_with(evaluator_format=True)` no longer raises when an `Any` field
  holds a list of models and the prediction is not a list.** It raised
  `TypeError` or `KeyError` where the default format scored the field 0.0. The
  field now scores 0.0 in both, with an empty `items`
  ([#780](https://github.com/awslabs/stickler/issues/780)).
- **`SemanticComparator` matches scipy again for `np.longdouble` embeddings.**
  The numpy cosine similarity from 1.1.0 rounded the cosine distance to a
  Python float before subtracting it from 1, so on platforms where
  `np.longdouble` is wider than float64 (Linux x86_64 and arm64) scores could
  differ from `1 - scipy.spatial.distance.cosine` by a few ulp. The
  subtraction now happens in the input's precision and the result is rounded
  once. Scores for float64, float32, float16, integer and list inputs are
  unchanged ([#700](https://github.com/awslabs/stickler/issues/700)).
- Exact comparison uses each set member's text and preserves the type of non-strings.
  Upgrade note: on 1.1.0, sets containing `0.0` and `-0.0`, or `Decimal("1")` and
  `Decimal("1.0")`, scored 1.0; they now score 0.0. A string-mixin enum whose text
  differs from its value also stays distinct in case-insensitive mode. A string
  subclass with the same text as a plain string now matches it in case-sensitive
  mode. A string subclass inside a tuple member can now score 0.0 against its
  plain string in case-insensitive mode, where 1.1.0 scored 1.0. Text of
  non-string members is also folded in case-insensitive comparisons. String
  subclasses inside nested sets within tuple members retain their printed
  representation, as the scalar path compares them
  ([#699](https://github.com/awslabs/stickler/issues/699)).
- **`from_json_schema()` raises for a decision property whose type is not its
  kind's answer type.** Upgrade note: a schema with such a property now fails
  to load. 1.1.0 ignored the property's `type` and rebuilt it as its kind's type
  anyway, so an `integer` Choice came back as `Optional[str]` with no warning.
  It now raises `ValueError` naming the field and what it imported as, unless
  the property imports as `string` for Choice, `integer` for Score or `boolean`
  for Noul, alone or with `null`, so an `enum`, a `const` or a `format` such as
  `date-time` raises too. The decision-models guide already required this: "the
  field's `type` must be its answer type (`str` for Choice, `int` for Score,
  `bool` for Noul)". That line is written for a hand-written config; the guide
  now says the same for a JSON Schema property. `required` on a decision
  property is unchanged, and schemas written by `to_json_schema()` are not
  affected ([#707](https://github.com/awslabs/stickler/issues/707)).
- **`from_json_schema()` raises for an object-level key on a node that generates
  no class.** `x-aws-stickler-match-threshold`, `x-aws-stickler-model-name` and
  `x-aws-stickler-infer-unspecified` raise on an object with no `properties`,
  and on a scalar, array, `anyOf`, `oneOf` or `allOf` used as `items` or as an
  arm. They did nothing there, but raised only in a `$defs` entry. Upgrade note: a schema
  carrying one now fails to import; remove the key, or move it to an object
  with `properties`. The documentation allows these keys only on the root and
  on an object that builds its own class
  ([#463](https://github.com/awslabs/stickler/issues/463)).

- **`explain()`, `to_json_schema()` and `to_stickler_config()` report an unset
  `clip_under_threshold` as `False` for a list of models, as the list scores.**
  `List[Union[A, B]]`, `Sequence[A]`, a bare `List[Optional[A]]`, a bare
  `List[Annotated[A, ...]]` and a `List["Item"]` whose class is defined later
  reported `True` while the list scored with clipping off. Scores do not
  change. A `List[Any]` or `Sequence[Any]` that holds models still reports
  `True`, because the annotation cannot say what the list will hold
  ([#691](https://github.com/awslabs/stickler/issues/691)).
- **`to_json_schema()` and `to_stickler_config()` write the comparator,
  threshold, weight and clip each field is scored with, including on a bare
  annotation.** Upgrade note: scores can move for a model rebuilt from a new
  export, to those of the original. A bare `name: str` exported no settings, so
  `from_json_schema()` rebuilt it at the importer's 0.5 threshold rather than
  the class's `match_threshold`, a bare `number: float` was rebuilt with
  `NumericComparator` rather than `LevenshteinComparator`, a bare nested model
  at 0.7 rather than 0.9, and `model_from_json()` raised because the field named
  no comparator. A plain-model field, or a list of them, whose type is defined
  after its class exported `LevenshteinComparator` with clipping on, while it is
  scored with `ANLSStarComparator` and clipping off. An export of a bare field
  now names a comparator, so adding `x-aws-stickler-infer-unspecified` to it no
  longer infers one for that field
  ([#435](https://github.com/awslabs/stickler/issues/435)).
- **A default on a list or mapping field survives repeated exports, and one
  that does not fit the exported type is left out.** Upgrade note: a model
  rebuilt from a new `to_json_schema()` export holds the original's default when
  a document omits such a field, where it held `None`. `to_json_schema()` wrote
  a `default_factory` default but not a literal one, which is what the first
  re-import turns it into, so `default_factory=list` gave `[]` after one round
  trip and `None` after two. `default_factory=dict` on a `List[str]` exported
  `"default": {}`, and `Set[str] = ComparableField(default={"a"})` exported a
  list default on a `"str"` field; both now export no default and re-import as
  `None` ([#435](https://github.com/awslabs/stickler/issues/435)).
- **`NumericComparator` applies `absolute_tolerance` when the reference is
  zero.** With both tolerances set, a reference of `0` was judged by
  `relative_tolerance` alone, so `0` against `4` failed with
  `absolute_tolerance=5`. It now matches if it is within either tolerance, as
  other references do. Upgrade note: these pairs score `1.0` instead of `0.0`.
  This includes a float field with `"comparator": "auto"` and an
  `absolute_tolerance`, because `auto` adds a relative tolerance of `0.001`
  ([#857](https://github.com/awslabs/stickler/issues/857)).
- **`NumericComparator` reads a number in scientific notation.** Upgrade note:
  scores move for values in scientific notation: `"1.5e3"` against `"1500"`
  goes from 0.0 to 1.0, and against `"1.53"` from 1.0 to 0.0. The `E` was
  dropped with the other non-numeric characters, so
  `Decimal("1500.00").normalize()` (`"1.5E+3"` as text) read as 1.53 and
  `Decimal("0.00000050")` (`"5.0E-7"`) as no number: `evaluate()` scored a
  `Decimal` field holding 0.00000050 as 0.0 against itself. A value that is
  exactly a number in scientific notation, with an exponent of at most five
  digits, now reads as that number. This includes strings: `"1.5e3"` reads
  1500, where it read 1.53.
- **`NumericComparator` reads a minus sign such as U+2212 in a number in
  scientific notation.** Upgrade note: scores move for these values:
  `"−1.5E+3"` against `"-1500"` goes from 0.0 to 1.0, and against `"-1.53"`
  from 1.0 to 0.0. `"−1.5E+3"` read as -1.53 and `"1.5E−3"` as 1.53. Either
  sign of a number in scientific notation may now be one of the minus signs
  that read as `-` in a value such as `"−1250"`. A negative number in
  parentheses or after such a minus sign is also no longer rounded to 28
  digits when it is read.
- **`NumericComparator` reads accounting parentheses with the currency outside
  them as negative.** Upgrade note: scores of existing evaluations move for
  these values: `"$(1,250.00)"` against `"-1250.00"` goes from 0.0 to 1.0, and
  against `"1250.00"` from 1.0 to 0.0. `"$(1,250.00)"`, `"USD (1,250.00)"` and
  `"(1,250.00) USD"` read as 1250.00, while `"($1,250.00)"` read as -1250.00.
  Only a currency symbol or code may stand beside the parentheses, so
  `"Total (12)"` and `"1,250.00 (USD)"` are still positive. So is a symbol
  of ASCII letters only, as in `"RM(1,250.00)"`.

- **Two `StructuredModel`s of different classes are a false discovery.** Upgrade
  note: scores and counts fall where a nested field or a list held a model of
  another class, a subclass included. Such a pair scores 0.0 and counts one FD.
  It was compared field by field, so `Pet(name="rex")` against
  `Cat(name="rex")` was a TP at 1.0, against the rule in Classification Logic
  that two objects of different classes are always an FD. Classes are compared
  by identity: if you build a nested class from a schema, build it once and use
  it for both sides. The root objects passed to `compare_with()` are still
  compared across classes, and a nested plain model under `evaluate()` is not
  covered yet ([#327](https://github.com/awslabs/stickler/issues/327)).
- **A list holding plain pydantic models beside `StructuredModel`s scores the
  same in any order.** It raised `AttributeError` or `TypeError` when a
  `StructuredModel` came first in the ground truth. Upgrade note: a
  `StructuredModel` pair in such a list is now scored field by field against its
  class's `match_threshold`, as in a `List[StructuredModel]`, rather than by the
  field's comparator, so its score and field detail can move. In a
  `List[Union[A, B]]`, each pair is held to the `match_threshold` of its own
  class rather than the first element's
  ([#351](https://github.com/awslabs/stickler/issues/351)).
- `compare_with(evaluator_format=True)` gives an empty `items` when a list of
  `StructuredModel`s is compared with a value that is not a list. It raised for
  a dict or a number, and listed items that were never compared for a string.
- A warning that two objects are of different classes, or that a comparator
  cannot score one, is given only for list elements that end up paired. A list
  in an `Any` field and a bare `HungarianMatcher` also warned about pairs the
  matching discarded, which used up the field's one warning before a real
  mismatch arrived ([#433](https://github.com/awslabs/stickler/issues/433)).
- **`evaluate()` and `eval_for()` read every field they score, whatever the
  model's aliases.** Under `serialize_by_alias=True` a required field raised
  `ValidationError` and an optional one scored 1.0 against any value. An aliased
  `StructuredModel` could do the same. Upgrade note: scores fall where such a
  field was wrong ([#378](https://github.com/awslabs/stickler/issues/378)).
- **`evaluate()` and `eval_for()` leave out a plain model's
  `Field(exclude=True)`.** It was listed as compared and scored 1.0 against any
  value, or raised `ValidationError` when required. Upgrade note: the field is
  no longer in `field_scores` or `explain()`, so averages move, and a model with
  no other field raises `TypeError`. A nested one is scored on whether it is
  present, so `compare_with()` now scores two models with no fields 1.0, as
  `compare()` does. `StructuredModel.from_pydantic()` is unchanged. An excluded
  field of a `StructuredModel` is now compared, as `compare_with()` always did,
  so a mismatch lowers the score and shows both values in `non_matches`. See
  [Excluded fields](https://awslabs.github.io/stickler/API-Reference/auto/#excluded-fields)
  ([#379](https://github.com/awslabs/stickler/issues/379)).
- **`PointDistanceComparator` on a list field scores the point, not its coordinates.**
  Upgrade note: scores and counts move for a list-typed single-point field that uses
  `PointDistanceComparator`. The 1.1.0 notes advised that a `List[float]` point
  field always scores `0.0`; that has changed. A field holding one point as a list
  (`List[float]`, `Optional[List[float]]`, `Sequence[float]`, bare `list`,
  `List[Any]`, an `Any` field holding a list, or a JSON Schema `array` or config
  `list` field) previously paired coordinates one by one and scored `0.0` even
  against an identical point, with one count per coordinate. Because
  `PointDistanceComparator` now implements `scores_as_one_value`, it scores the
  Euclidean distance and counts one decision, matching a tuple-typed point: one TP
  or FD, one FN or FA against `None` or `[]`, while `List[List[float]]` remains a
  list of points ([#735](https://github.com/awslabs/stickler/issues/735)).
- A decision answer's probability is now read from any real number, not only an
  `int` or a `float`: `np.float32`, `np.float16`, `np.int64`, `np.uint8`,
  `np.longdouble`, `Fraction`, `Decimal` and a 0-d numpy array all count. On
  1.1.0 a softmax's `np.float32` probability raised `AnswerError` ("probability
  must be a number"). A number `float()` cannot convert, such as
  `np.timedelta64`, `Decimal("sNaN")` or a `Fraction` too large for a float, is
  still refused as that same `AnswerError`, so with `on_invalid="missing"` it is
  counted as a rejected answer
  ([#701](https://github.com/awslabs/stickler/issues/701)).
- **Tuples and sets inside `List[Any]` (when no comparator is declared) now
  score with `ExactComparator` instead of the list's inferred text comparator.**
  Upgrade note: scores and counts move for tuple or set elements inside a
  `List[Any]` (or other unconfigured list) field. Previously, `[(1, 2)]` against
  `[(2, 1)]` scored `0.667` (a TP) via `LevenshteinComparator(str(...))`, and
  equal sets could score below `1.0` depending on `PYTHONHASHSEED`; now
  `[(1, 2)]` vs `[(2, 1)]` scores `0.0` (an FD), equal sets score `1.0`, and a
  tuple scores `0.0` against a set or a string element
  ([#717](https://github.com/awslabs/stickler/issues/717)).
- **`BBoxIoUComparator` reads boxes held in NumPy.** A flat box
  `[x1, y1, x2, y2]` whose coordinates were NumPy scalars (`np.int64`,
  `np.float32`, for example from `list(array)`), a box passed as a NumPy
  array, or a two-point box whose points were NumPy arrays, scored 0.0 even
  against an identical box, so a correct detection
  counted as a miss in `bbox_metrics`. Flat coordinates are now any
  `numbers.Real` and an array is read with `tolist()`, as
  `PointDistanceComparator` does. A coordinate too large for a float, such as
  `10**400`, scores 0.0 instead of raising `OverflowError`. Upgrade note:
  scores and `mean_ap` rise for boxes given this way. The `ground_truth_bboxes`
  and `prediction_bboxes` maps from `compare_with()` now hold these boxes as
  built-in lists and numbers, so a run replayed from its JSONL scores them
  the same as `update()` did.
- **The HTML report and the terminal printer no longer print "No non-matches
  found." for a bulk run that has no records to show it.** That covers results
  aggregated from `compare_with()` calls without `document_non_matches=True`,
  which are now reported as having no records, and documents that raised, which
  are now counted as not compared. `ProcessEvaluation.non_matches` is unchanged
  ([#425](https://github.com/awslabs/stickler/issues/425)).
- **The `DocSplitClassificationMetrics` markdown report shows a matched
  predicted section whose `section_id` is `0` or `""`.** The Section Split
  Analysis table tested the matched ID's truthiness, so such a section showed
  "N/A" as the match and was listed again as an unmatched prediction. The
  table now treats only `None` as no match. Scores and counts are unchanged.
- **`DocSplitClassificationMetrics` reads page indices held in a NumPy array
  or a pandas Series.** `load_sections()` tested `page_indices` with `not`, so
  an array of several pages, an empty array or a Series raised `ValueError`
  ("truth value ... is ambiguous"), and an array holding only page 0 was read
  as a section with no pages. They are now read like a list, and the indices
  are stored as built-in ints. Upgrade note: page-level and split accuracy
  change for a section whose `page_indices` is a one-element array holding
  page 0, which was scored as an empty section.
- **`ErrorCaptureAtBudgetMetric` reviews the full budget when `n * budget` is
  a whole number.** The number of fields reviewed was `int(n * budget)` on
  floats, and the product can land just below a whole number: at budget `0.7`,
  90 fields gave `62.99999999999999`, so 62 fields were reviewed, not 63. The
  product is now rounded to 6 decimal places before it is floored. Upgrade
  note: `fields_reviewed`, `errors_found`, `pct_errors_caught`,
  `pct_errors_random` and `gain` can move by one field for budgets such as
  `0.7`, `0.35` or `0.29` at some field counts. The default budgets (`0.1`,
  `0.3`, `0.5`) give the same counts as before for up to a million fields.
- **Documents with no asked decision fields are now marked `unscored=True` and
  excluded from `weighted_overall_score`.** Upgrade note: in 1.2.0,
  `compare_with()` and `EvalResult` keep `overall_score=1.0` (and numeric
  count-derived rates) for backwards compatibility with the Strands Evals 1.x
  contract, while setting `unscored=True` and leaving these documents out of
  `BulkStructuredModelEvaluator`'s `weighted_overall_score`. Returning
  `overall_score=None` is planned for a future release once announced and
  supported by Strands Evals. Nested unscored models and lists are omitted from
  `field_scores`, and list matching prioritizes scorable gold items over
  unasked-only gold items so list scores are independent of item order
  ([#706](https://github.com/awslabs/stickler/issues/706)).
- **`mean_score` no longer depends on the order of list elements.** For an object
  or list inside a list element, such as `items.addr`, the bulk evaluator reported
  the first matched pair's score. It now reports the mean over each document's
  matched pairs. Counts and `overall_score` do not change. Upgrade note:
  `mean_score` moves at these paths, including in Strands Evals field metrics
  ([#428](https://github.com/awslabs/stickler/issues/428)).
- **A tuple in a `Sequence[...]` field of a `StructuredModel` is scored like a
  list.** Pydantic turns a tuple into a list for `List[int]` but keeps it for
  `Sequence[int]`, so the same data scored differently: a box given as a tuple
  scored `0.0` against the same box as a list, and `()` against `None` was a
  false negative. The model now stores the tuple as a list, so both annotations
  give the same scores, counts and reports. Upgrade note: two tuples in a `Sequence[...]` field are now
  compared element by element in any order, with one count for each element,
  where they were one value compared exactly. The field also reads back as a
  list. Annotate it as `Tuple[...]` to keep the old behaviour. `Tuple`, `Any`,
  bare `Sequence` and a union that names a tuple type are unchanged
  ([#664](https://github.com/awslabs/stickler/issues/664)).
- **`explain()` now says when an inferred comparator compares two tuples, or two
  sets, exactly.** A field typed `Any` or `List[Any]` with no `comparator=` was
  reported as `LevenshteinComparator` alone, although a pair of tuples or sets in
  it is scored by `ExactComparator`. The field's `why` trail now adds a
  `value:tuple|set -> ExactComparator per value` line, and its comparison info
  reads `LevenshteinComparator (tuples and sets compared exactly)`. A comparator
  the field declared is still reported by its name alone. Scores do not change
  ([#718](https://github.com/awslabs/stickler/issues/718)).
- **`PointDistanceComparator` accepts a NumPy number or a `Fraction` as
  `max_distance`.** Only a Python `int` or `float` was accepted, so
  `max_distance=np.float32(10)` or `np.int64(10)` raised `ValueError` ("must be
  a finite number greater than 0"). It now takes any real number the
  coordinates take, except a boolean, and still stores it as a `float`.

### Documentation

- Result Objects' "Gate a build" recipe counts errors on named paths, not a
  field's f1. Bulk Evaluation adds gate, weakest-field and compare-runs
  recipes. Ultra Quick Start adds "From an LLM JSON string", an address row
  and which comparators ignore case. Two snippets that did not run now do,
  and one no longer counts a pair twice
  ([#728](https://github.com/awslabs/stickler/issues/728)).
- A new use-case guide, Evaluating Object Detections from Robots and Cameras,
  scores per-frame lists of detected objects against ground truth
  ([#538](https://github.com/awslabs/stickler/issues/538)).
- Confidence Metrics no longer calls an AUROC of 0.7 or more well calibrated.
  AUROC measures whether confidence ranks right answers above wrong ones, and
  the page now points to `ECEMetric`'s bins to check calibration
  ([#491](https://github.com/awslabs/stickler/issues/491)).
- Confidence Metrics no longer says `document_field_comparisons=True` is
  required: `compare_with(add_confidence_metrics=True)` is enough. Rich Value
  Pattern now says a wrapped null scores as `None` and keeps its confidence,
  and its example `_bbox` follows the documented `[x1, y1, x2, y2]` order.
  Confidence Evaluation no longer calls the Brier score a calibration error
  ([#491](https://github.com/awslabs/stickler/issues/491)).
- The README gives `false` as the default `x-aws-stickler-clip-under-threshold`
  for an array of models, as the Evaluation guide does. The README said `true`
  for that case. Scoring is unchanged
  ([#436](https://github.com/awslabs/stickler/issues/436)).

### Documentation

- Dynamic Model Creation no longer reads as if 0.85 were the `str` default:
  `vendor: str` gets it from its name, and a `str` field that no name rule
  matches gets 0.7. The page also says when `explain()` reports `explicit`
  for a field you did not configure
  ([#489](https://github.com/awslabs/stickler/issues/489)).

### Documentation

- Best Practices starts from `stickler.evaluate(gt, pred).explain()`, says
  clipping is on by default (its example now turns it off to keep partial
  credit), sends dates to the `DateComparator` page and comparator speed to the
  catalog's selection table, and says `document_non_matches` lists every field
  that did not match. Agentic Development is for agents that use Stickler; the
  repository navigation for agents that change Stickler moved to the
  Contributing guide and now says there is one `AGENTS.md`
  ([#499](https://github.com/awslabs/stickler/issues/499)).
- The docs recipe for silencing the `auroc_confidence_metric`
  `DeprecationWarning` never matched it (it filtered on the comparison engine
  module). It now filters by message, adds the pytest `filterwarnings` form, and
  names the second `UserWarning` that `compare_with(add_confidence_metrics=True)`
  emits.

- **A list of values scores the same in any order when pairings tie.** Upgrade
  note: counts and scores can move for a primitive, dict or plain-model list
  whose pairings tie. The solver picked among equally good pairings by
  position, so reordering a `List[str]` could move it from 2 TP and 1 FD
  (`0.5`) to 1 TP and 2 FD (`0.25`). A tie now goes to the pairing with more
  pairs meeting the field's threshold, then to the one where those pairs score
  more. `List[StructuredModel]` is unchanged
  ([#658](https://github.com/awslabs/stickler/issues/658)).

## [1.1.0] - 2026-12-04

### Added

- `stickler.decisions` (experimental): evaluation for typed decision models
  that answer System One questions (Strands Decider, OpenJev, Jev). `Choice`,
  `Score` and `Noul` fields score the predicted answer, read from the answer's
  `probabilities` (or `noul`), with confidence taken as the probability of the
  predicted answer. A schema with decision fields gets
  `ProcessEvaluation.decision_metrics` from `BulkStructuredModelEvaluator`
  automatically: per-field correctness (accuracy, balanced accuracy, coverage,
  per-class precision/recall/F1, macro-F1, confusion matrix; QWK and MAE for
  Score) and calibration (AUROC, equal-mass ECE, multiclass Brier, NLL; Brier,
  log loss and label AUROC for Noul; RPS for Score). `accept_or_escalate()`
  reports coverage and accuracy at confidence thresholds, and AURC with
  missing answers counted as errors (`aurc`) or left out (`aurc_answered`).
  `confidence_intervals()` bootstraps the rates by document. A repeated
  `doc_id` is an error and is counted nowhere, unless
  `DecisionAccumulator(..., repeated_doc_ids="group")` pools it
  ([#704](https://github.com/awslabs/stickler/issues/704)). Decision fields
  work in nested models and lists of models, must be `Optional`, and export
  as `x-aws-stickler-decision` in JSON Schema and as `decision` in a Stickler
  config, so both round trips rebuild them. `on_invalid="missing"` on a
  field scores a malformed answer as no answer, counted as `rejected` and
  warned about, instead of raising for the whole document. A decision field
  whose gold is `None` was not asked: it is left out of every decision metric,
  the confusion matrix, `field_comparisons`, `field_scores` and the weight of
  `overall_score`. `doc_id` may be any hashable value, a dict or a list;
  equal ids are one document. Models without decision fields score and save
  as before ([#469](https://github.com/awslabs/stickler/issues/469))
- `stickler.integrations.systemone` (experimental): `model_from_questions()`
  builds the eval model from the questions sent to a System One model, and
  `from_systemone()` passes a response's answers through. No dependency on
  `typesafe_sdk` or `strands-decider`. A 100-ticket fixture and a recorder
  script are in `examples/notebooks/fixtures/systemone/`
  ([#469](https://github.com/awslabs/stickler/issues/469))
- New optional attributes for consumers that check key sets:
  `ProcessEvaluation.decision_metrics` (None without decision fields),
  `ReportConfig.include_decision_metrics`, and
  `PostComparisonAccumulator.start_document(doc_id)`, a no-op hook the
  evaluator calls before counting a document; if it raises
  `DocumentRejected` (same module), the document is only an error, and any
  other exception skips only that accumulator
  ([#469](https://github.com/awslabs/stickler/issues/469))
- `AngleComparator`, which compares angles such as heading or yaw by their
  shortest difference around the circle, so `359` and `1` are 2 degrees apart.
  It scores 1.0 within `max_angular_difference` and 0.0 beyond it, in
  `angle_unit` `"degrees"` (default) or `"radians"`. Invalid configuration,
  including a non-string `angle_unit`, raises `ValueError`
  ([#663](https://github.com/awslabs/stickler/issues/663)); a non-numeric or
  infinite angle scores 0.0.
- `PointDistanceComparator` scores two 2D or 3D points by Euclidean distance,
  `max(0.0, 1.0 - distance / max_distance)`. Positions scored as separate `x`,
  `y` and `z` fields under `NumericComparator(absolute_tolerance=...)` gate on
  a box and give no partial credit; this gates on a radius of
  `max_distance * (1 - threshold)` and scores by distance. `max_distance` is
  required and must be a finite number greater than 0, or construction raises
  `ValueError`. Points are lists, tuples or 1D NumPy arrays of
  `numbers.Real` coordinates. A point of the wrong length, a 2D point against
  a 3D one, and non-numeric (including `Decimal`) or non-finite coordinates
  score 0.0. Exported from `stickler` and `stickler.comparators`, and named by
  `"PointDistanceComparator"` in a Stickler config or
  `x-aws-stickler-comparator`, with `max_distance` in the comparator config.
  Annotate a single point field as a `Tuple`: a `List[float]` point field
  always scores 0.0. A `Tuple` point field round-trips through
  `to_stickler_config()` but not `to_json_schema()`, which writes a `Tuple`
  as a string type ([#636](https://github.com/awslabs/stickler/issues/636));
  a `List[List[float]]` list of points round-trips through both.
- `model_from_json()` reads a variable-length tuple, `"Tuple[int, ...]"`; a
  config that uses `...` cannot be read by earlier versions.
- `ComparableField(required_match=True)` makes a primitive field a veto when
  objects are paired in a list: a pair whose required field is not at or above
  its threshold is excluded before the assignment, which keeps as many allowed
  pairs as it can. An object left with no allowed partner counts as a false
  negative or a false alarm, never a false discovery. Off by default; scores
  and counts do not change unless a field sets it. Only `str`, `int`, `float`
  and `bool` fields may be required, and a class may not hold a single nested
  model that has required fields (`ValueError` when the class is defined, or on
  first use for a nested class defined further down). When the two objects have
  different classes, a field required by either one vetoes the pair. The
  unmatched objects follow the `aggregate` rule for any FN or FA item: left out
  when a sibling was accepted, in the list's own counts when none was.
  `HungarianMatcher` takes a new `is_pair_excluded` keyword for this. Python
  only: `to_json_schema()` and `to_stickler_config()` do not write it, and
  `model_from_json()` and `from_json_schema()` do not read it.

### Changed

- **`clip_under_threshold` now applies to a `List[StructuredModel]` field.**
  Upgrade note: scores move for a list field that sets it to `True`, including
  one loaded from a 1.0.x export (below). It was accepted there and ignored, so an item below the element class's
  `match_threshold` (an FD) kept its partial score either way. With
  `clip_under_threshold=True` that item now contributes `0.0` to the list's
  score. The default is `False`, as on dict and plain-model fields and lists of
  them, so a list that does not set it scores as before; on the JSON Schema
  path the same holds for an array of models without
  `x-aws-stickler-clip-under-threshold`, and on the Stickler-config path for a
  `list_structured_model` without `clip_under_threshold`. Scores change for a
  list field that sets it to `True`: one line item with two of its three exact
  fields wrong scores `0.0` instead of `0.33`. The list's own counts do not
  change, and its `raw_similarity_score` stays unclipped at the list level. A
  list that holds such a list scores each item through its `compare_with`, so
  its score and `raw_similarity_score` reflect the inner clip, and a list two
  levels up can count an item differently, as with any clip inside a list item
  ([#437](https://github.com/awslabs/stickler/issues/437)).
  - **A schema or config exported by 1.0.x clips.** `to_json_schema()` and
    `to_stickler_config()` in 1.0.x wrote `true` on every array of models
    declared with `ComparableField` that did not set the flag, and that `true`
    now takes effect on import, so the
    example above scores `0.0` instead of `0.33` from such a file. To keep
    1.0.x scores, delete `x-aws-stickler-clip-under-threshold` (or
    `clip_under_threshold`) from those arrays, or set it to `false`.
  - `to_json_schema()` and `to_stickler_config()` now export `false` for a
    `List[StructuredModel]` that sets nothing, where they exported `true`, so a
    round trip keeps its score, and `explain()` reports `False` for it. A few
    other spellings, such as `List[Union[A, B]]` or `Sequence[A]`, still report
    `True` and score with it off
    ([#415](https://github.com/awslabs/stickler/issues/415)).

- **The Stickler-config and JSON Schema importers now resolve an unstated
  `threshold` and `clip_under_threshold` as the documented Python path
  (`ComparableField`) does.** Upgrade note: verdicts move for an imported
  field that relied on either default (below). Both importers filled in their
  own defaults (0.5 and `true`) before building the field, so every imported
  field read as "the author stated this", and the two defaults that key on that
  were skipped. Verdicts move wherever a field relied on that:
  - **A threshold named on the comparator reaches the field.**
    `"comparator_config": {"threshold": 0.9}` (or
    `x-aws-stickler-comparator-config`) with no field `threshold` gated at the
    importer's own default instead (0.5 for a string), so a pair scoring 0.78
    was a TP there and an FD in Python. It is 0.9 on all
    three paths now. The same goes for a threshold a custom comparator's
    constructor passes to `super().__init__()`, which
    `ComparableField(comparator=...)` already adopted: a field that names that
    comparator and no threshold moves from the importer's default, 0.5 or a
    schema type default such as 1.0 for an enum, to that value. For a
    registered comparator whose constructor passes `threshold=0.95`, a string
    pair it scores 0.9 was a TP at 0.5 and is an FD at 0.95 now, as in
    Python. No built-in
    comparator passes one when built without a threshold, so fields naming
    one do not move. A field threshold still wins, and a comparator threshold
    outranks an inferred one. This includes a `structured_model` or
    `optional_structured_model` field and an object with `properties`, where
    `ComparableField(comparator=X(threshold=0.9))` also gates at 0.9; the
    config path dropped it there and the schema path did too
    ([#334](https://github.com/awslabs/stickler/issues/334)). An adopted
    comparator threshold is checked as a field threshold is; see the next item.
  - **A threshold that is not a number from 0.0 to 1.0 raises `ValueError`
    in 1.1.0 when the class is defined or the config or schema is loaded.**
    Upgrade note: some inputs that loaded on 1.0.x now raise (listed below).
    This is not a breaking change, because the 1.0.x docs already required a
    number from 0.0 to 1.0: the Evaluation guide's `ComparableField` table
    gives `threshold` as a `float` (0.0 to 1.0), its JSON Schema extension
    table gives `x-aws-stickler-threshold` and `x-aws-stickler-match-threshold`
    as numbers from 0.0 to 1.0, and `BaseComparator` documents its `threshold`
    as a similarity threshold from 0.0 to 1.0. It applies to the threshold the
    field ends up with, and to `match_threshold`:
    - Python: `ComparableField(threshold=...)`, also inside `Annotated[...]`
      and on a field whose type is defined further down the module; a
      comparator threshold the field adopts, such as
      `LevenshteinComparator(threshold=85)`; and the `match_threshold` class
      attribute, also as `ModelFactory.create_model_from_fields(match_threshold=...)`.
      None was checked: a field threshold of 85 scored an identical pair 0.0
      FD, and a class `match_threshold` of 85 made every list pair of that
      class an FD. An `Annotated` field that names something defined further
      down, its type or a value in its `ComparableField(...)`, is not yet
      checked at class definition when its annotation is a string, as every
      annotation is under `from __future__ import annotations`.
    - Stickler config: `"threshold"`, an adopted `"comparator_config"`
      threshold, and `"match_threshold"` on the model or a nested-model field.
    - JSON Schema: `x-aws-stickler-threshold`, an adopted
      `x-aws-stickler-comparator-config` threshold, and
      `x-aws-stickler-match-threshold`.

    `85`, `1.5`, `-1`, `"0.9"`, `true`, NaN and infinity all raise. These
    inputs loaded on 1.0.x and raise in 1.1.0:
    - `"threshold": true` in a config and `x-aws-stickler-threshold: true` in
      a schema, which loaded as 1. Write `1.0`.
    - `match_threshold = True` on a class, `"match_threshold": true` in a
      config and `x-aws-stickler-match-threshold: true` in a schema, which
      loaded as 1. Write `1.0`.
    - An out-of-range value such as `85`, `1.5` or `-1` in
      `ComparableField(threshold=...)` or a class `match_threshold`, which the
      Python path never checked. The config and schema paths already refused
      one in `"threshold"` and `"match_threshold"`. Write a number from 0.0 to
      1.0, such as `0.85` for 85.
    - A comparator constructor threshold that a field adopts because it sets
      no threshold of its own, such as `LevenshteinComparator(threshold=85)`
      in Python or `"comparator_config": {"threshold": 85}` in a config or
      schema. The importers never read the config's value, so any value
      loaded. A field whose type is defined further down the module also
      raises on a list of models, where the comparator is never read.
    - A custom comparator that reads `threshold` as a distance or a count
      rather than a similarity score, such as `"comparator_config":
      {"threshold": 5}` for an edit-distance comparator. The field now adopts
      5 and raises.

    For a comparator threshold, set the field's own `threshold`
    (`ComparableField(threshold=...)`, `"threshold"` or
    `x-aws-stickler-threshold`). It wins over the comparator's, which is then
    neither adopted nor checked, and the comparator keeps the value it was
    given. A `Decimal`,
    `Fraction`, numpy number or 0-d numpy array from 0.0 to 1.0 now loads on
    every path, converted with `float()`; the comparator keeps the value it
    was given. A numpy float16 or float32 threshold or `match_threshold` is
    then compared as a Python float, not in its own dtype, so a score within
    its rounding below the threshold is an FD where it was a TP. Python kept
    such a value unconverted, so a `Decimal` raised `TypeError` on a pair
    scoring below it. The importers refused it, except a numpy float64, which
    is a `float` subclass and loaded unconverted. The `match_threshold`
    passed to `evaluate()` or `eval_for()` is outside this rule: for a plain
    pydantic model it keeps its own check and message, now on every call, and
    for a `StructuredModel` it is not checked. On a plain model it now also
    takes any other real number from 0.0 to 1.0, such as a `Decimal`, a
    `Fraction` or a numpy `int64` or `float32`, converted with `float()`;
    before, one raised unless an equal value had reached the class first.
    `True` and `False` still count as 1.0 and 0.0. Every path gives one
    message. It quotes the value as written, names the model and the field,
    says why the value fails and gives the fix in full; on the Python path it
    ends with where the value was set, though a base class that overrides
    `__init_subclass__` can make a `match_threshold` point at the line of
    that override. The refusal of `ComparableField(threshold=...)`
    on a `List[StructuredModel]` field uses the same template, says to remove
    it and names the element class, and is headed `Unused threshold` whatever
    its value. The warning for a comparator threshold there names the model
    and the element class, and points at the class rather than at
    `<frozen abc>`, or at a base class's `__init_subclass__` if it overrides
    one. On the config path it is no longer prefixed
    `Invalid field configuration:` or
    `Error converting field configurations:`, and a field inside a
    `list_structured_model` is named `items[].sku` there and in warnings, as
    on the schema path:

    ```text
    Invalid threshold for field 'vendor' of model 'Invoice': ComparableField sets no threshold, so the field adopts its comparator's: LevenshteinComparator(threshold=85). A threshold is the minimum similarity score for a match, from 0.0 to 1.0. 85 is above 1.0, so even identical values would not match. If 85 is a percentage, write LevenshteinComparator(threshold=0.85), or ComparableField(threshold=0.85), which wins over the comparator's. (Set at invoice_models.py:6.)
    ```

    A comparator threshold the field does not adopt is not checked: one a field
    threshold overrides, or one on a list of models, which matches its items
    on `match_threshold`. A field whose type is defined further down the
    module is read as adopting, since stickler cannot tell yet whether it is a
    list of models, so there an invalid comparator threshold raises even on a
    list of models. `to_stickler_config()` leaves an out-of-range comparator
    threshold off a `list_structured_model` field, so the export reloads.
  - **A mapping field keeps its partial credit.** A `dict` field naming a
    comparator, or a list of them, defaulted to `clip_under_threshold: true`,
    so ANLS\* partial credit below the threshold was zeroed: 0.0 where Python
    reports 0.3333 for two of three keys wrong. It now defaults to `false` on
    both importers, as it does in Python; an explicit `true` is still honoured
    ([#348](https://github.com/awslabs/stickler/issues/348)).

  Any other field that states neither is unchanged. The schema path's
  free-form object default (`ExactComparator` at 1.0, #348 item 1) is unchanged
  too, except that its `clip_under_threshold` now reads `false`; Exact scores
  0 or 1, so its scores do not move. `explain()` names an adopted comparator
  threshold in `why` (`config: comparator_config.threshold=0.9 (overrides
  above)`), as it already named a field `threshold`. The schema path named
  neither and now names both, along with `-weight` and `-clip-under-threshold`
  overrides.

- **`model_from_json()` raises `ValueError` for `match_threshold` on a
  primitive field, which 1.0.x only warned about.** This is a breaking change:
  a config that loaded on 1.0.x with that warning now raises, as 1.0.2
  announced. The error names the field and the model. `match_threshold` is the
  object-level threshold, so 1.0.x ignored it there; use `threshold` on the
  field, or set `match_threshold` on the model or a `structured_model`,
  `list_structured_model` or `optional_structured_model` field. The JSON Schema
  importer already refused the same misplacement
  ([#607](https://github.com/awslabs/stickler/issues/607)).

- **The `semantic` extra no longer installs scipy.** `SemanticComparator`
  computes its cosine similarity in numpy, a core dependency, so the extra is
  boto3 alone and drops about 97 MB from container and Lambda images. Scores
  are unchanged: the numpy code repeats `scipy.spatial.distance.cosine`'s
  arithmetic, including NaN for a zero vector and clipping to [0, 2]. An
  install without scipy now gets real semantic scores instead of falling back
  to exact string equality. Add scipy yourself if you import it directly
  ([#605](https://github.com/awslabs/stickler/issues/605)).

- **`to_json_schema()` and `to_stickler_config()` raise `ValueError` for a
  union with a model arm or a model in a nested list, which 1.0.x only warned
  about.** This is a breaking change: 1.0.x exported both typed as a string
  with a `UserWarning`, and the re-imported model could not load or score the
  field as the original did. It covers a field such as `Union[Card, Bank]` or
  `Union[Plain, str]`, the same union as a list element, such as
  `List[Union[Card, Bank]]`, and a `StructuredModel` inside a nested list, such
  as `List[List[Card]]`. The error names the model and the field. That
  includes the `Union[Card, Bank]` that `from_json_schema()` builds from a
  multi-arm `anyOf`. Declare a union as a single model type, wrap the inner
  list in its own `StructuredModel` (a list of rows, each holding a list of
  models), or leave the field out of the exported model.
  `JsonSchemaFieldConverter.field_to_property()` and
  `field_to_stickler_config()` raise for the same types
  ([#349](https://github.com/awslabs/stickler/issues/349)).

- **`from_json_schema()` raises `ValueError` for the model keys that 1.0.2
  only warned about.** This is a breaking change: a schema that loaded on
  1.0.x with that warning now raises. `x-aws-stickler-model-name`,
  `x-aws-stickler-match-threshold` and `x-aws-stickler-infer-unspecified` are
  not read at two positions on an object-typed property, and 1.0.x dropped
  them there:
  - beside a `$ref` on a property typed `"object"` or a list form that
    includes it (`["object", "null"]`), such as `{"type": "object", "$ref":
    "#/$defs/Row", "x-aws-stickler-match-threshold": 0.93}`, which built `Row`
    at `0.7`. Put the keys on the target;
  - on a property reached only through the root `$ref` or an `allOf` arm, such
    as a root `{"$ref": "#/$defs/Wrap/properties/inner"}`, which built
    `DynamicModel` or `AllOfModel` at `0.7`. Put them on the root, beside its
    `$ref`, or reference the object without `allOf`.

  The error names the key, its position and where it is read, as at the
  positions that already raised. It is raised before the import builds, so a
  schema that also fails for another reason, such as a root `$ref` to a
  property typed `["object", "null"]`, now gives this error. The nodes that
  1.0.2 left unchecked, such as a `$ref` target under an `x-*` key, still
  import with the keys dropped
  ([#609](https://github.com/awslabs/stickler/issues/609)).

### Removed

- **`compare_with(evaluator_format=True)` no longer returns a `non_matches`
  key unless `document_non_matches=True`.** This is a breaking change: code
  that reads `result["non_matches"]` from evaluator-format output without
  `document_non_matches=True` now raises `KeyError`. Through 1.0.x the key
  held `[]`, which meant the records were not collected, not that none were
  found, and 1.0.1 and 1.0.2 warned about it with a `DeprecationWarning`. The
  key and that warning are gone, as is the `[]` on each per-item entry under a
  list field's `items`. Pass `document_non_matches=True` for records, or read
  `result.get("non_matches")`. With the key absent, `print_non_matches`,
  `print_evaluation_results` and the HTML report now say the records were not
  collected instead of `No non-matches found.`, as they already did for the
  default `compare_with()` dict. Output with `document_non_matches=True` is
  unchanged, and so are scores and counts
  ([#608](https://github.com/awslabs/stickler/issues/608)).

- **The deprecated `stickler.structured_object_evaluator.models.confusion_matrix_calculator`
  shim that 1.0.2 restored for 1.0.x is gone.** This is a breaking change:
  importing the module now raises `ModuleNotFoundError`, as 1.0.2 announced
  with a `DeprecationWarning`. Nothing in Stickler used it; read the counts
  from `compare_with(include_confusion_matrix=True)` instead
  ([#610](https://github.com/awslabs/stickler/issues/610)).

### Fixed

- **A tuple held in a list is scored as one value, not by its repr.**
  Upgrade note: scores move for a list of tuples with no comparator named.
  `List[Tuple[int, int]]` with no comparator named scored each element by the
  edit distance between `"(1, 2)"` and `"(2, 1)"`, so a swapped pair kept most
  of the credit and `[(1, 2), (3, 4)]` against `[(2, 1), (3, 4)]` scored `0.83`.
  The inferred comparator for a list of tuples is now `ExactComparator`, so that
  pair scores `0.0` and the list `0.5`. A comparator named with `comparator=`
  is never replaced
  ([#659](https://github.com/awslabs/stickler/issues/659)). `to_stickler_config()`
  and `to_json_schema()` name `ExactComparator` for such a list, so a model
  re-imported from that export scores the pair the same way.
- **`to_stickler_config()` exports a tuple field as a tuple.** It was written
  as `"str"`, so the model rebuilt by `model_from_json()` rejected the original
  value. Tuples of primitives keep their element types (`Tuple[float, float]`);
  others are written as `tuple`. `to_json_schema()` is unchanged.
- **`to_stickler_config()` names variable-length, listed and nested tuples.**
  `Tuple[float, ...]` and `Tuple[Tuple[float, float], Tuple[float, float]]`
  were written as `tuple`, and `List[Tuple[float, float, float, float]]` as
  `List[Tuple]`, so the rebuilt field accepted a 3-element or string box. Each
  is now written by name, and an optional list element keeps its `Optional`
  (`List[Optional[Tuple[float, float]]]`); a tuple with an element that has
  no config name, such as `Optional[float]`, is still `tuple`. A nested tuple
  default re-imports as tuples at every level, not as inner lists, and so do
  the tuples in a list default (`List[Tuple[int, int]]`,
  `Optional[List[...]]`), which scored `0.0` against the equal tuples
  ([#695](https://github.com/awslabs/stickler/issues/695)).
  `model_from_json()` raises `ValueError` for `...` anywhere but the second of
  two `Tuple` arguments.
- **An exported field type that re-imports as a string field now warns.**
  `to_json_schema()` and `to_stickler_config()` still write a type they do not
  map as a string, and now emit a `UserWarning` naming the model, the field and
  the type when the rebuilt string field rejects some of its values: `Decimal`,
  `UUID`, dates, sets, `bytes`, `Any`, `Union[int, str]`, an `IntEnum`, a tuple
  in `to_json_schema()`, and a list of these in `to_json_schema()`. An enum with
  only string values, a `Literal` of strings, a `NewType` or `type` alias of
  `str`, and a union whose arms other than `None` are all `str` or one of these
  do not warn ([#662](https://github.com/awslabs/stickler/issues/662)).
  In `to_json_schema()`, a field typed as a union of several arms with
  `None`, such as `Union[str, Literal["b"], None]`, and a list of one, are
  written nullable, so the rebuilt model accepts `None` where the original
  does. A nested list of one, a `type` alias or `NewType` of an optional type,
  a required `Optional` nested model, and `to_stickler_config()` still lose
  `None`, as in 1.0.x ([#727](https://github.com/awslabs/stickler/issues/727)).
  `to_stickler_config()` also warns for a list element type
  `model_from_json()` cannot read, such as `List[Decimal]`. `model_from_json()`
  turns a list default on a tuple field back into a tuple
  ([#636](https://github.com/awslabs/stickler/issues/636)).
- `model_from_json()` raises `ValueError` for a bare `Union` or `Optional`, in
  any position (`"List[Union]"`). Before, the result depended on the Python
  version; up to 3.13 `list[Union]` accepted any value unvalidated.
- **`BBoxIoUComparator` on a list field scores the box, not its coordinates.**
  Upgrade note: scores and counts move for a list-typed box field that uses
  `BBoxIoUComparator`. A field holding one box as a list (`List[float]`, `Optional[List[float]]`,
  `Sequence[float]`, bare `list`, or a JSON Schema `array` or config `list`
  field) paired the coordinates one by one and scored `0.0` even against an
  identical box, with one count per coordinate. It now scores the IoU and
  counts one decision, as a tuple-typed box does: one TP or FD, one FN or FA
  against `None`, `[]` or a list of only `None` or NaN, and one FD for a
  malformed or string-element value against a box. The annotation decides
  when it names the element type, also through a union, `NewType` or type
  alias, so a `List[List[float]]` field stays a list of boxes whatever the
  prediction's shape; a bare `list` is decided by the ground truth. Only fields that use
  `BBoxIoUComparator` change score. A custom comparator opts in by overriding
  `scores_as_one_value()`
  ([#635](https://github.com/awslabs/stickler/issues/635)).
- **A `Sequence[X]` field holding a list follows the list null rule, as `List[X]` does.**
  `None` against `[]` or a list of only NaN was an FA scoring `0.0` (the
  reverse an FN), and `[]` against `[]` recorded no count at all, where
  `List[X]` records a TN scoring `1.0`.
  Under `BBoxIoUComparator`, `Optional[Sequence[float]]` now gives a TN for two
  null lists, as `Optional[List[float]]` does. In a `List[StructuredModel]`
  element, a `Sequence[str]` sub-field now goes to the dispatcher directly,
  and `None` against `[]` there scores `1.0`, not `0.0`.
  Bare `Sequence` and `Sequence[Any]` are unchanged, since they also hold a
  string ([#661](https://github.com/awslabs/stickler/issues/661)).

- **A comparator key on a nested model now warns instead of being dropped in
  silence or refused.** A nested model is scored field by field, so its
  comparator is never called, as on the Python path. `comparator` on a
  `structured_model` or `optional_structured_model` field raised, and
  `comparator_config` there, or on a `list_structured_model` field, was dropped
  in silence; on the schema path `x-aws-stickler-comparator` and
  `-comparator-config` on an object with `properties` were dropped, and on an
  array of objects the config's `threshold` was reported by `explain()` as the
  field's explicit threshold though nothing read it. Every such key that is
  written on a field or a property and not read now emits a `UserWarning`
  naming it, the model, and where the effective setting goes (`threshold` /
  `x-aws-stickler-threshold` on an object, `match_threshold` /
  `x-aws-stickler-match-threshold` on a list). The model is named as the
  threshold errors name it: by its `model_name`, `x-aws-stickler-model-name`
  or `title`, or else as an unnamed model, with the key that names one. On a
  `$defs` definition that a property references, they are still ignored
  without a warning; beside the `$ref`, they are treated as on any property.
  A threshold
  the comparator names on a single nested model, in its config or its own
  constructor, is read (see Changed), and the warning gives its value. A named
  comparator stays on the field, as on the Python path, so `explain()` reports
  it rather than a placeholder `LevenshteinComparator`. A threshold that
  comparator names on a single nested model is now checked, so one that is
  not a number from 0.0 to 1.0 raises in 1.1.0 where the importers dropped it
  on 1.0.x (see Changed). `comparator` on a `list_structured_model` field, and
  `"auto"` on any nested model, still raise. A property that is a union of
  objects (`anyOf` or `oneOf` whose arms declare `properties`) is not covered:
  as on the Python path for a `Union` field, a comparator-config threshold
  gates it, and a named comparator is installed and never called, with no
  nested-model warning
  ([#348](https://github.com/awslabs/stickler/issues/348))

- Scalar-union lists such as `List[Union[int, str]]` now round-trip through
  `to_stickler_config()` and `model_from_json()`. The exported type keeps each
  built-in scalar arm, including nullable elements. Before, `List[Union[int, str]]`
  exported the unusable `List[Union]`, and the `list[int | str]` spelling raised
  `AttributeError` at export
  ([#476](https://github.com/awslabs/stickler/issues/476)).
- **Replaying the results JSONL gives the same bbox mAP as `update()` when a
  box is NaN or infinite.** Upgrade note: the results JSONL now writes a NaN or
  infinite value in `ground_truth_bboxes` or `prediction_bboxes` as the string
  `"nan"`, `"inf"` or `"-inf"`, as it already did for a confidence, where 1.0.2
  wrote `null`. Replay read `null` as no box, so replayed mAP differed from
  `update()` (0.6262 against 0.5842 on a three-document repro). This is not a
  breaking change: the map-reduce guide says replay produces identical metrics
  to `update()` (`Advanced/map-reduce-evaluation.md`, "When these conditions
  are met"), and a non-finite scalar `_bbox` is not one of the two box formats
  the bbox guide accepts (`Advanced/bbox-map-metrics.md`, "Supported formats")
  ([#600](https://github.com/awslabs/stickler/issues/600)).
- `ErrorCaptureAtBudgetMetric` no longer depends on input order when a review
  budget cuts through a group of tied confidences. Upgrade note: in that case
  `errors_found` is now a fractional expected count (a float) instead of an
  integer that varied between runs
  ([#601](https://github.com/awslabs/stickler/issues/601)).
- `LLMComparator.get_comparison_details` now calls the model once and scores
  the reply it returns as `llm_response`. It called the model a second time
  for `comparison_result`, so the score could come from a different reply
  than the one shown, and each call cost two Bedrock requests. When either
  value is `None` or NaN it no longer calls the model: `comparison_result`
  follows the `None` policy as before, and `prompt` and `llm_response` are
  `None`. The warning for a reply that is neither `true` nor `false` now
  points at the caller of `get_comparison_details`
  ([#589](https://github.com/awslabs/stickler/issues/589)).

- **A `Tuple`, `Set` or `FrozenSet` field with no comparator named is compared
  exactly.** Upgrade note: scores move for these fields. It scored `0.0` against an identical value in `compare_with()`,
  while `compare()` scored edit distance over the repr, so an identical
  `List[StructuredModel]` with a tuple sub-field scored `0.5`. The inferred
  comparator is now `ExactComparator`, for the field, a `NamedTuple` or
  `AbstractSet` one too, and for a list of them, as for a list of tuples
  ([#659](https://github.com/awslabs/stickler/issues/659)): `1.0` for equal
  values, `0.0` otherwise. Empty values are values: `()` against `()` is a true
  positive, against `None` a false negative. `to_stickler_config()` and
  `to_json_schema()` name `ExactComparator`. A comparator named with
  `comparator=` is never replaced; declare one, such as
  `PointDistanceComparator`, for partial credit. A field typed `Any` or
  `Sequence[int]` with no comparator named compares two tuples, or two sets, the
  same way, at the top level, on a nested model and in a list-of-models item:
  two identical tuples there scored `0.0` in `compare_with()` and `1.0` in
  `compare()`. A tuple or set inside a `List[Any]` still uses the list's
  comparator. With an inferred comparator, `compare()` now scores a tuple
  against a list or a set as `0.0`, as `compare_with()` does. A declared
  comparator gives the same scores as before in both readers, except
  `ExactComparator` on two sets, which now compares them by membership (next
  item) ([#391](https://github.com/awslabs/stickler/issues/391)).

- **`ExactComparator` compares two sets by membership.** Upgrade note: scores
  move for set and frozenset values compared with `ExactComparator`, including
  a `Set[str]` field with `"comparator": "auto"`. 1.0.x compared their string
  forms, which follow iteration order, so two equal sets could score `1.0` or
  `0.0` depending on `PYTHONHASHSEED`, and a `frozenset` never equalled an
  equal `set`: `ExactComparator().compare(frozenset({"a"}), {"a"})` goes from
  `0.0` to `1.0`. With `case_sensitive=False` the members are folded. A set
  against a list, or against a string, is still unequal
  ([#656](https://github.com/awslabs/stickler/issues/656)).

### Performance

- `LevenshteinComparator` uses RapidFuzz's edit distance, accelerating string
  comparisons and ANLS* leaf scoring while preserving public similarity scores.
  [#510](https://github.com/awslabs/stickler/issues/510)

### Documentation

- The bounding box mAP page says boxes have no page: the same coordinates on
  another page score IoU `1.0`, and `_page` is ignored. For a multi-page
  document, compare each page as its own document
  ([#339](https://github.com/awslabs/stickler/issues/339)).
- The comparator guide has a Language Support section
  ([#592](https://github.com/awslabs/stickler/issues/592)). It gives the score
  each text comparator returns for Arabic spelling variants, diacritics,
  invisible marks, presentation forms and full-width and half-width characters,
  says which digits, dates and phone numbers in other scripts the numeric, date
  and phone comparators read and which they score `0.0`, and suggests a
  comparator for each kind of field.

- Understanding Results now documents the three `non_matches` record shapes
  ([#486](https://github.com/awslabs/stickler/issues/486)). Whole list-item
  records and sub-field records of matched list items carry `reason` at the top
  level instead of in `details`, and only false discoveries have
  `similarity_score`, so code written from the old table
  (`nm["details"]["reason"]`) raised `KeyError` on the first list record. The
  Understanding Results snippet now reads the reason from either place, and
  the Evaluation guide's snippet no longer reads `similarity_score` on false
  alarms and false negatives.

## [1.0.2] - 2026-11-20

### Changed

- The three changes that 1.0.1 announced for 1.0.2 now land in 1.1.0, because
  patch releases ship no breaking changes. They are the `ValueError` for
  exporting a union of models or a `StructuredModel` inside a nested list, the
  `ValueError` for `match_threshold` on a primitive config field, and dropping
  the `non_matches` key from `compare_with(evaluator_format=True)` output when
  `document_non_matches` is not set. Until 1.1.0 these keep their 1.0.1
  behaviour, and their warnings now name 1.1.0.

- `from_json_schema()` now warns for `x-aws-stickler-model-name`,
  `x-aws-stickler-match-threshold` or `x-aws-stickler-infer-unspecified` on an
  object-typed property where no class reads them. The keys are still dropped.
  One position is beside a `$ref` on a property typed
  `"object"` or a list form that includes it (`["object", "null"]`), such as
  `{"type": "object", "$ref": "#/$defs/Row", "x-aws-stickler-match-threshold":
  0.93}`: the class is built from the target, which reads only its own keys, so
  it builds `Row` at `0.7`. The other is an object-typed property that no
  position builds, reached only through the root `$ref` or an `allOf` arm, such
  as `{"$ref": "#/$defs/Wrap/properties/inner"}`: the root reads the keys beside
  its `$ref`, and `allOf` merges its arms into one class at the defaults, so it
  builds `DynamicModel` or `AllOfModel` at `0.7`. Both hold wherever the property
  sits, for example in a `$defs` entry, under `not`, `then` or an `x-*` key in
  one, under `#/components/...`, or in an `x-*` payload such as `#/x-models/T`.
  One exception: where a property of the first kind is itself the target of a
  `$ref` from a property, `items` or an `anyOf`/`oneOf` arm, the keys beside its
  own `$ref` warn only on a property node of a `$defs` entry outside an `x-*`
  key, and elsewhere are still dropped with no warning (see Fixed). An import
  that fails anyway, such as a root `$ref` to a property typed
  `["object", "null"]`, still fails, with no warning. The warning names the
  key, its position and where it is read. It becomes a `ValueError` in 1.1.0, as
  at the positions no doc names for these keys (see Fixed)
  ([#340](https://github.com/awslabs/stickler/issues/340))

### Deprecated

- `stickler.structured_object_evaluator.models.confusion_matrix_calculator` is
  back as a deprecated shim, so an import of it keeps working in 1.0.x.
  Importing it emits a `DeprecationWarning`, and
  `ConfusionMatrixCalculator.classify_field_for_confusion_matrix` classifies a
  field as it did in 1.0.1. Nothing in Stickler uses it any more, and it will be
  removed in 1.1.0 ([#406](https://github.com/awslabs/stickler/pull/406))

### Fixed

- `StructuredModel.from_json` no longer forces the first model arm of a
  `Union[A, B, None]` field: a dict is now left for pydantic's union validation,
  so it resolves to the same arm as `model_validate`
  ([#505](https://github.com/awslabs/stickler/issues/505)). Before, data shaped
  like `B` was built as `A`, and two different `B` values could score 1.0.
  This also fixes a `ValidationError` that `from_json` raised on `dev` when the
  first arm had a required field or a `Literal` tag the data did not fit. Scores
  can change for pairs whose two sides resolve to different arms, and some go
  up, because two `StructuredModel`s of different classes are not yet scored as
  a false discovery.
- **The individual-results JSONL file and the HTML report's embedded document
  data are now valid JSON when a value is NaN or infinite.** A blank numeric
  cell from pandas (NaN) was written as a bare `NaN` token, which JavaScript
  evaluates but `JSON.parse` and other strict parsers reject. The
  `individual_results_jsonl` writer now writes NaN, `inf` and `-inf` as `null`,
  with two exceptions written as the string `"nan"`, `"inf"` or `"-inf"`: a
  `doc_id`, which matches the id the report's tables show, and a confidence
  (`_confidence` in `prediction_raw`, and `prediction_confidences`), so
  replaying the file still rejects that document's confidences as `update()`
  does rather than counting it as having none. The report reads any such token
  left in an older file as `null`, except a `doc_id`, which keeps its string so
  the document stays selectable. The per-document view shows these values as an empty cell, as it
  already did for `None`, instead of `NaN` or `Infinity`. A NaN or infinite
  `ComparableField` threshold is left out of the report's threshold data
  ([#450](https://github.com/awslabs/stickler/issues/450)).

- `from_json_schema()` now reads `x-aws-stickler-model-name`,
  `x-aws-stickler-match-threshold` and `x-aws-stickler-infer-unspecified` on a
  node typed `["object", "null"]`, as it does on `"object"`, and so on one
  typed `["object"]`. The list form is rewritten to `anyOf` before parsing,
  and the keys stayed beside the `anyOf` instead of on the object arm that
  becomes the class, so the node built
  `DynamicModel` at `0.7` while its field keys were honoured. A regression in
  1.0.0 for the name and match threshold, which `0.7.0` read. Results move for
  any such schema that declared one: an `items` element scoring `0.9` against a
  declared `0.93` was a true positive (`tp 1, fd 0, fp 0`) and is now a false
  discovery (`tp 0, fd 1, fp 1`), and inference inside the node now uses its
  tuned thresholds (`number` at `0.95` rather than `0.5`). An invalid value
  there (a match threshold of `1.5`, a name that is not an identifier) was
  ignored and now raises, as it does on `"object"`. Beside a `$ref`, the
  rewrite also copied the `$ref` onto the null arm, so a node typed
  `["object", "null"]` or `["array", "null"]` built a union of two types
  compared with `ExactComparator` at `1.0` (a one-character difference scored
  `0.0`). It now builds what the single type builds, and scores as it does:
  `["object", "null"]` as `"object"` (`0.9`), and `["array", "null"]` as
  `"array"`, so an array of objects is paired by Hungarian matching at field
  threshold `0.5`, and a `$ref` to an object builds that class with
  `LevenshteinComparator` at `0.7`. Beside a `$ref` to a scalar, every arm
  still builds that scalar, as before, so the node builds what the single type
  builds and a required property stays required. A list form holding both
  `"object"` and `"array"` still builds a union compared with
  `ExactComparator`, of two arms
  where it built three. Where the single type fails to import, the list form
  now fails too, with the same error, where the union imported: a comparator
  on an array whose `items` are such a node, or on an `anyOf` whose arm is one
  that leads to an array of objects (an array of objects takes no comparator),
  and a `$ref` to an array of objects with no properties. Part A of
  [#349](https://github.com/awslabs/stickler/issues/349)

- A recursive `$ref` that no model is named after, such as one back to
  `#/properties/kind` or to an array definition, now raises the `ValueError`
  for a recursive model, naming the field, where it raised `PydanticUserError`.
  Back to a property named `type`, it raised `PydanticInvalidForJsonSchema`, or
  imported as a union of two types when that property is typed
  `["object", "null"]` beside its `$ref`, and now raises too

- `from_json_schema()` now checks an `x-aws-stickler-*` key on a `$defs` or
  `definitions` entry that a `$ref` reaches, as it does inline. The walk entered
  a definition without checking its own keys, so `x-aws-stickler-thresold` there
  imported silently where inline it raises. A definition with `properties` reads
  only the object-level keys, which configure the class it generates for every
  property, `items` or `anyOf`/`oneOf` arm that `$ref`s it. A field-level key
  (`comparator`, `comparator-config`, `threshold`, `weight`,
  `clip-under-threshold`) inside one now raises and names where it belongs: on
  the property that uses it, beside the `$ref`, or beside the
  `anyOf`/`oneOf`/`allOf` when the `$ref` is one of its arms (for `allOf`, only
  an object with `properties`, directly or through an alias, where it and each
  alias hop to it are typed `"object"` or untyped, since a one-arm `allOf` of
  anything else fails to import); for `items`, or an arm of them, on the array
  property, which for an array of objects reads only the weight. A definition
  used as the root reads no field keys. Honouring it instead would make one key
  work on a property `$ref` and
  vanish on an `items` `$ref`, which does not read field keys. Any other
  definition (a scalar, an array, a combiner, an alias `$ref`, a mapping)
  generates no class and reads neither set, so an object-level key there raises
  too. `x-aws-stickler-aggregate` is still accepted and ignored on a definition
  entry, as on a field. A `$ref` to a node inside an entry also checks the
  entry, but checks the node's own keys only on a property or `items` node
  anywhere in the entry, under `not` or `then` too. At the top of another node
  (`#/$defs/W/not`, `#/$defs/W/x-sub/T`), a typo or a misplaced key on the node
  still imports, as before. A property or `items` target is checked as before,
  under an `x-*` key or `#/components/...` too, and a typo at the top of a
  target outside `$defs` (`#/x-models/T`) still imports. Only the node is
  built: the rest of the entry around it builds nothing, as an unused
  definition, so its contents are checked, but object-level keys there that no
  class reads import, as before. A field key on a property node is valid
  there, but another property that `$ref`s the node does not read it:
  `{"$ref": "#/$defs/W/properties/s"}` keeps the default threshold whatever `s`
  declares. An entry no `$ref` reaches builds nothing, so its own keys are not
  checked and a dereferenced schema, which keeps the originals beside their
  inlined copies, imports as before. Its contents are checked, and so are the
  contents of its `$ref` targets, so a typo in one of its properties, or inside
  an `x-*` node that only it references, still raises. A target that is a
  `properties` map, such as `#/$defs/W/properties`, is read one property at a
  time, so a property named like a keyword is a name there, as before. An
  entry named like a keyword is now read as an entry, where it was read as that
  keyword: a typo in a property of an entry named `properties` now raises, and
  an unused entry named `items`, `anyOf`, `allOf` or `patternProperties` no
  longer has its own keys checked or its name rejected. The shape of an entry
  named `properties` is still not checked, so `patternProperties` or a keyword
  beside a combiner at its top imports, as before. Only a `$defs` or
  `definitions` keyword of the root, or of a node reached from it through schema
  keywords, holds entries. One under `#/components/...`, inside an `x-*` payload
  or a data value, or a property named so, holds none, so a `$ref` into it
  checks no definition, as before. Every key that
  now raises was dropped in silence
  (`x-aws-stickler-threshold: 0.88` in `$defs` gave `0.7`). `to_json_schema()`
  never writes `$defs`, so its exports are unaffected. Closes the known gap
  recorded for this key in 1.0.0
  ([#340](https://github.com/awslabs/stickler/issues/340))

- `from_json_schema()` now raises for an object-level key at a position where no
  class is built from it, where it was dropped: beside a `$ref` on `items` or an
  `anyOf`/`oneOf` arm, where the class is built from the target and reads the
  target's keys; on an `allOf` arm, inline or through `$ref`, which is merged
  into one class at the defaults; and on an object reached through a root
  `$ref`, where the root reads the keys beside the `$ref` instead. No doc names
  these positions for the keys. On an object-typed property, which the docs
  accept them on, they warn instead (see Changed). Beside a `$ref`, this
  includes an `items` node anywhere in a `$defs` entry outside an `x-*` key,
  such as `#/$defs/List/items` or `#/$defs/W/not/items`, that a property,
  `items` or arm `$ref`s. At the top of another node of an entry
  (`#/$defs/W/not`), under an `x-*` key, or outside `$defs` (`#/components/R`),
  the keys beside the target's `$ref` are still dropped, as before. The last two
  raise only when no other position builds the same object from its keys,
  counting positions inside any `$ref` target; a `$ref` under `not`,
  `additionalProperties` or `if` builds nothing, so it does not count. All three
  also apply inside any `$ref` target that a position building a class
  references, wherever it sits, for example under `#/components/...`, or under
  `not`, `then`, `additionalProperties` or an `x-*` key in a `$defs` entry. Each
  of these resolved the default in silence: `items: {"$ref": ...,
  "x-aws-stickler-match-threshold": 0.93}` built at `0.7`, and an `allOf` arm
  reaching a keyed definition built `AllOfModel` at `0.7`. The warning for
  `x-aws-stickler-threshold` on an array of models now names the definition
  that `items` `$ref`s, inside an `allOf` arm and under a property name that
  holds a `.` too, where it said to declare the match threshold inside `items`,
  which beside the `$ref` now raises. Where it cannot find the property, it says
  what holds for inline `items` and for a `$ref`
  ([#340](https://github.com/awslabs/stickler/issues/340))

- An import error under `not`, `then`, `contains`, `additionalProperties` or
  another keyword that builds no class now names that keyword in its path
  (`'$defs.W.not[]'`, `'not.p'`), where it left the keyword out and so named a
  node that does not exist (`'[]'`, `'p'`)

- `from_json_schema()` no longer checks, as a schema, a value under an `x-*` key
  that no `$ref` reaches, or a schema-shaped value under `default`, `examples`,
  `enum` or `const`. Such a value is another tool's data or instance data, so a
  typo, a misplaced key, `patternProperties` or a keyword beside a combiner
  there no longer raises. Where a `$ref` from the schema or from a definition,
  used or not, points into an `x-*` payload, the node it points at is walked
  for its contents, and a property or `items` node's own keys are checked too
  (the payload's other members are not). A member of such a value named like a
  keyword, such as `anyOf` or `definitions`, is a schema, so a `$ref` through it
  reads the `properties` under it as names, as before. A `$defs` or
  `definitions` inside such a value is part of it, so its entries are not
  walked either. A `$ref` held in such a value is not followed, so a payload
  that only such a `$ref` names is not checked either
  ([#340](https://github.com/awslabs/stickler/issues/340))

- A root schema typed `["object", "null"]`, a root `anyOf`/`oneOf`, or a root
  `$ref` to either, now raises `ValueError` saying the root must be a single
  object, rather than `AttributeError: model_fields`. A nested
  `["object", "null"]` node is supported.

- A sub-field of a `List[StructuredModel]` element is now classified by the
  same dispatcher as a top-level field, so its counts match top level, apart
  from the four cases below. Scores do not change. A sub-field the list path
  did not route as a nested model or a list took its counts from the field's
  comparator directly, skipping the dispatcher's guards. That covers `Any`,
  `object`, `Union[A, B]`, `Dict` and `str`, and also spellings such as
  `Sequence[str]`, `Sequence[Inner]` and
  `Optional[Annotated[Inner, Field(...)]]`. Where their counts differed from
  top level, they now match it. For example:
  - a dict its comparator cannot score (in an `Any` or `Union[A, B]`
    sub-field, or a `Dict` one with an explicit `LevenshteinComparator`)
    raised `TypeError` out of `compare_with()`. It now warns and counts an FD;
  - a pair that top level does not give the field's comparator, inferred or
    explicit, is an FD, not a TP the item's score did not credit. Examples
    are a tuple, a `Decimal` or `UUID` against its string, members of two
    `Enum` classes, and `Inner(a="x")` against `[Inner(a="x")]`;
  - a value top level does not read as null, such as `()`, `frozenset()`,
    `b" "` or `"  "`, is no longer a TN against a null one: `"  "` vs `None`
    is an FN (the reverse an FA), and `"  "` vs `"  "` a TP;
  - two lists count one per element, not one in total, and a list of models
    now keeps its fields under `aggregate`, so `["a", "b"]` vs `[]` in an `Any`
    or `Sequence[str]` sub-field is 2 FN, not 1;
  - a model of the ground truth's class takes its verdict from the item's
    score for that field, not from its own `compare_with()`, so it can move
    from FD to TP or back. Its fields now appear under `aggregate` when every
    pair of that sub-field has them. For example, `Inner(a="hotel")` against
    `Inner(a="hotels")` at a field threshold of 0.9 is now an FD, not a TP, in
    `Any` or `Optional[Annotated[Inner, Field(...)]]`, as it already was in
    `Optional[Inner]`;
  - a field that the classes of a union declare with different annotations
    is read by the first matched ground-truth element that declares it, or
    by each pair's own class when the list's first element is not matched.
    With `AStr(x: Optional[str])` listed before
    `BList(x: Optional[List[str]])`, `BList(x=["a", "b"])` against
    `BList(x=["a", "c"])` now counts `x` as 1 TP and 1 FD, not 1 TP, as it
    does with `BList` first.

  In a list of models, whatever the sub-field's type, a matched prediction
  that lacked a field of the first ground-truth element's class raised
  `AttributeError`: a subclass listed before its base, `List[Union[A, B]]`, or
  a list of models in an `Any`, `object` or `List[Any]` field, at top level or
  in a list element, against a list holding a dict, string, number, list or
  model of another class. The field now reads as missing, and each pair is
  classified on its ground-truth element's own fields. Such a pair still takes
  its object-level verdict from `compare()`, which skips the fields the
  prediction lacks, so `[Search(query="hotels")]` against
  `[Browse(url="x.com")]` now counts a TP, with `query` an FN under
  `aggregate`, while the field scores 0.0. A model against a non-model
  element, such as `[Inner(a="x")]` against `["a"]`, is a TP the same way. A
  plain pydantic prediction element is the exception: scoring a model against
  it still raises `TypeError`, as before. A list with the base class first did
  not raise, and now also counts the subclass's fields. A ground-truth list
  whose first element is a model still raises `AttributeError` when a matched
  ground-truth element has no `compare_with()`, such as `[Inner(a="x"), "b"]`
  against itself. A matched ground-truth element that is not a model but has
  its own `compare_with()`, such as a plain pydantic model, raised as well
  and now runs.

  When a list element's class overrides `compare_with()` to return a score
  without recursing, scoring the element never reaches its sub-fields. So a
  list of models in its `Any` or `object` sub-field did not raise against a
  list of non-models or of models of another class, and counted one TP or FD
  from the comparator, with no subtree. Where the dispatcher can score such a
  pair, it now counts what the same pair does without the override and at top
  level. `[Inner(a="x")]` against `["a"]`, `[1]`, `[["a"]]` or `[{"a": "x"}]`
  was an FD, and against `[Other(c="z")]` an FD at a field threshold of 0.9
  and a TP at the default. Each now counts a TP, with `a` an FN and `b` a TN
  under `aggregate`. Like the other pairs above, they follow the
  field-by-field scoring `StructuredModel` still uses for objects of
  different classes. Where the dispatcher raises, as it does at top level and
  without the override, a sub-field not routed as a nested model or a list
  counts the pair as before. Two lists count one TP or FD from the
  comparator. That covers a ground-truth list holding a value without
  `compare_with()`, such as `[Inner(a="x"), "b"]` against `["a", "b"]`, and a
  list of models against plain pydantic models, such as `[Inner(a="x")]`
  against `[Point(x=1)]`. Two models of one class count one TP or FD from the
  ground truth's own `compare_with()`, which runs when that too returns a
  fixed score. For such a `Leaf` with an `Any` field `d`,
  `Leaf(d=[Inner(a="x")])` against `Leaf(d=[Point(x=1)])` is a TP. The score
  is 1.0 before and after in each of these cases. A sub-field routed as a
  nested model or a list, such as `Optional[Leaf]` or `List[Any]`, still
  raises on them, as before, if the list's first element's class declares it
  that way too. If that class does not, the pair counts the same way, since
  only that class's fields were read before. So a fixed-score subclass's
  `List[Any]` field, listed after its base, which lacks the field, counts one
  FD for `[Inner(a="x"), "b"]` against `["a", "b"]`, where it was not
  counted. A union class's `Optional[List[Any]]` field counts one FD there,
  as before, when the list's first element is of a class that declares the
  field as `Optional[str]` or `Any`.
  Every sub-field of such an element now also gets the dispatcher's
  warnings, as it does without the override and at top level. A dict or a
  plain pydantic model its comparator cannot score, or two models of
  different classes where one is a plain pydantic model, now warns where it
  was silent, so a run that turns warnings into errors, such as pytest's
  `filterwarnings = error`, raises there.

  Four cases still differ from top level. The first two apply to every
  sub-field, and the last two to a sub-field not routed as a nested model or
  a list, such as `Any`, `object`, `Union[A, B]` or `Sequence[str]`:
  - an extra field on the prediction, one its class does not declare, is not
    counted, where top level adds an FA to the root `overall`;
  - when the sub-field holds models in some pairs and `None` or a primitive
    in others, `aggregate` keeps one shape. In a sub-field not routed as a
    nested model or a list, every pair stays one leaf, so all pairs count but
    the models' fields do not, and a model of another class has the same
    effect. In one that is, such as `Optional[Inner]` or
    `Optional[List[Inner]]`, the models' fields count and the other pairs
    are left out, as before. So `[Inner(a="x"), Inner(a="y")]` against
    `[Inner(a="x"), None]` gives `aggregate` 1 TP and 1 FN in `Any` and
    1 TP and 1 TN in `Optional[Inner]`, where the same pairs at top level
    give 1 TP, 1 TN and 1 FN;
  - a model of another class still takes its verdict from `compare_with()`
    against the field's threshold. That reads a field the prediction lacks as
    `None`, so a `Search` against a `Browse` scores 0.0 and stays an FD,
    while `Inner(a="x", b=None)` against `Other(c="z")` scores 0.5, from `b`,
    and stays a TP at the default threshold. It scores only the ground
    truth's own fields, so a `Pet` against its subclass `Cat` stays a TP. In
    an `Optional` union of models or a union with a list arm, such a pair
    counts as at top level;
  - an empty list counts as null, as the classification docs say, so in an
    `Any` sub-field `None` vs `[]` is a TN and `"x"` vs `[]` an FN, where top
    level and `non_matches` give an FA and an FD
    ([#400](https://github.com/awslabs/stickler/issues/400))

- **`LLMComparator` scores a reply as a match only when it is exactly `true`**
  ([#506](https://github.com/awslabs/stickler/issues/506)). Scores change:
  verbose replies such as `True, they are equivalent.` previously scored 1.0
  and now score 0.0 with a `UserWarning`, and replies that only contained
  "true" as a substring (`untrue`, `Not true`) no longer match. Formatted
  replies still match: surrounding whitespace, quotes, backticks, markdown
  emphasis and trailing `.` `,` `;` `:` `!` `?` are stripped and case is
  ignored, so `**True**.` scores 1.0 and `"false"` scores 0.0. Any other reply
  scores 0.0 and warns, showing the start of the reply, rather than raising.

- The Postal Codes guide now says postal codes are compared exactly only when
  `stickler.evaluate` gets a plain Pydantic `BaseModel`, and by edit distance on
  a `StructuredModel` field without a comparator (even one passed to
  `stickler.evaluate`) or a JSON Schema `string`
  ([#492](https://github.com/awslabs/stickler/issues/492)).

- Corrected introductory example scores, the default text comparator description,
  and the sample amount in the documentation and README
  ([#478](https://github.com/awslabs/stickler/issues/478)).

- Pretty printers restore stdout when rendering fails, propagate rendering errors,
  and include the bulk summary in confusion-matrix file output.

- **The HTML report's PDF viewer loads documents whose IDs contain spaces
  or CSS punctuation.** It found its canvas, loading, error, page-label and paging
  elements with CSS selectors built from the document ID, so an ID such as
  `invoice_1.pdf`, `inv 001` or `a:b` matched nothing or threw, and the gallery
  stayed on "Loading PDF...". Those lookups now use the literal element ID
  (Refs [#476](https://github.com/awslabs/stickler/issues/476))

- `DateComparator` now treats a naive date against a tz-aware one the same way
  in range comparisons as for single dates: the aware side's own calendar date
  is used and the naive side is read on that calendar
  ([#508](https://github.com/awslabs/stickler/issues/508)). Before, the range containment and overlap paths read the
  naive date as UTC, so the same aware date matched a different calendar day
  against a range than against a single date. Range scores change only for
  inputs that mix naive and tz-aware dates.

- **Warnings emitted by `StructuredModel.compare_with()` now attribute to the caller's line.**
  Passing `add_confidence_metrics=True` or `add_bbox_metrics=True` no longer points `UserWarning`
  and the legacy `auroc_confidence_metric` `DeprecationWarning` at Stickler's internal `structured_model.py`
  line ([#541](https://github.com/awslabs/stickler/issues/541)).
- **The HTML report gallery now accepts non-string `document_files` keys and
  paths.** Integer and NumPy keys and `pathlib.Path` values no longer make the
  gallery step of `generate_report()` fail without writing a page
  ([#454](https://github.com/awslabs/stickler/issues/454))
- **The HTML report's Executive Summary now colours its metric cards and shows
  the right document count.** A guard on a method that does not exist kept every
  float score blue regardless of `color_thresholds`. An integer score such as
  `1` showed uncoloured, and now shows as `1.000` in a threshold colour. The
  Documents card ignored a results dict's `document_count` key and could render
  `None`. The count is now read in one place,
  `DataExtractor.get_document_count`. The bulk title and
  `ReportResult.metadata["document_count"]` now show `1` instead of `None` for a
  `ProcessEvaluation` without a count, and the metadata reports a results dict's
  own `document_count` instead of `1`
  ([#467](https://github.com/awslabs/stickler/issues/467))

- **The HTML report is fast to write again with `individual_results_jsonl_path`.**
  1.0.1 escaped the report's embedded JSON with a `str.translate` table, which
  is about ten times slower than `json.dumps` on large reports. The same escapes
  are now applied with `str.replace`, and the page bytes are unchanged
  ([#457](https://github.com/awslabs/stickler/issues/457))

- `NumericComparator` treats booleans as non-numeric and returns `0.0` instead of
  raising `decimal.InvalidOperation`, including in uncoerced model fields.
- **`NumericComparator` reads digits in other scripts.** Digits outside ASCII
  (Arabic-Indic, Persian, Devanagari, Thai, fullwidth, ...) were deleted before
  parsing, so `"١٢٥٠"` never matched `"1250"` and `"١٢٥٠.50"` read as `0.50`. A
  string written in such digits now reads as its number when it holds one
  unambiguous number, and otherwise as no number, as before. A number whose
  digits switch script reads as no number, unless it is the same amount
  written twice (`"1250١٢٥٠"`). A compact form such as `"١٫٣ ألف"` reads the
  number shown, as `"1.3K"` does. String values only: a `float`, `int` or
  `Decimal` field rejects `"١٬٢٥٠٫٥٠"` before the comparator runs
  ([#559](https://github.com/awslabs/stickler/issues/559))
- `NumericComparator` reads as negative some ASCII-digit values that it read
  as positive: U+2212 and other minus signs that open the value, before the
  number, a currency or a parenthesis (`"−1250"`, `"−AED 1250"`,
  `"−(1250)"`, `"−.75"`), or come right after a currency symbol (`"$−1250"`);
  fullwidth accounting parentheses (`"（1250）"`); accounting parentheses with
  spaces or invisible format characters around them (`" (1250) "`); and a
  negative inside accounting parentheses, which was negated twice
  (`"(-1250)"`). A minus sign after a word keeps its old reading
  (`"Total – 1250"` reads 1250)
  ([#559](https://github.com/awslabs/stickler/issues/559))

- Quoted the `pip install "stickler-eval[...]"` commands in the docs, examples and the
  `LLMComparator` `ImportError`, since zsh reads unquoted brackets as a glob,
  and the comparator guides now install BERT and Semantic through their extras
  ([#482](https://github.com/awslabs/stickler/issues/482), based on
  [#533](https://github.com/awslabs/stickler/pull/533) by @HarshRajSinghania)

### Security

- **`print_confusion_matrix_html` now escapes its output.** It wrapped the
  printed confusion matrix in `<pre>` as is, so a field name carrying markup,
  declared in a JSON Schema or Stickler config or present in a hand-built
  result, rendered as live HTML in a notebook. The text is now passed through
  `html.escape`, and reads the same
  ([#449](https://github.com/awslabs/stickler/issues/449))

### Documentation

- Documented that a bare `int` or `float` field on a `StructuredModel` is compared as
  text by `LevenshteinComparator`, not as a number. `inf` against `-inf` scores 0.75
  and `1000` against `-1000` scores 0.857 for a `float`, both above the 0.7 default
  threshold. `ComparableField(comparator=NumericComparator())` compares numbers.
  Scoring is unchanged ([#579](https://github.com/awslabs/stickler/issues/579))

- Corrected the default field threshold on Thresholds and Metrics. The page
  gave `0.5` for every field, which holds only for `ComparableField()`. A bare
  annotation on a `StructuredModel` (`name: str`) takes the class
  `match_threshold`, `0.7` unless set, and a bare `StructuredModel` field takes
  `0.9`. At a raw similarity of `0.6`, `name: str` scores `0.0` and
  `name: str = ComparableField()` scores `0.6`. The page also said a runtime
  `match_threshold` overrides the element class's for list pairing; on a
  `StructuredModel` it sets only `EvalResult.matched`. Scoring is unchanged
  ([#484](https://github.com/awslabs/stickler/issues/484))
- The list contract is stated once, as a table in `classification-logic.md`
  (pairing, bar, counts, recursion, score, reports), and other pages link to
  it instead of restating it. Scoring is unchanged. Claims corrected against
  measured output:
  - A list declared without `ComparableField` pairs against the class
    `match_threshold` (`0.7` unless set), not `0.5`.
  - A list field's element order does not matter, but a nested list element
    is compared as one value, and on the zero-config path it must match
    exactly, order included.
  - On a plain pydantic class, the runtime `match_threshold` of `evaluate()`
    and `eval_for()` also sets `List[Model]` and `List[dict]` pairing and the
    threshold of nested plain-model and `dict` fields, while a primitive list
    keeps its inferred threshold. On a `StructuredModel` class it sets only
    `matched`, and a `List[StructuredModel]` field pairs at the element
    class's own `match_threshold` on either path
    ([#416](https://github.com/awslabs/stickler/issues/416)). The docstrings
    now say TP/FD, not TP/FN/FA.
  - `clip_under_threshold` has no effect on `List[StructuredModel]`, so an FD
    pair keeps its score, a known defect
    ([#415](https://github.com/awslabs/stickler/issues/415)).
  - `clip_under_threshold` defaults to off, not on, for dict and plain-model
    fields and lists of them on a `StructuredModel` declared in Python. With
    `x-aws-stickler-infer-unspecified`, an inferred JSON Schema property takes
    its clip setting from inference, which is off for a free-form object and a
    free-text string, rather than always `true`.
  - `aggregate` leaves out FN and FA items beside an accepted sibling, and a
    field `threshold` on `List[StructuredModel]` raises `ValueError`.
  - A primitive list element row's `weighted_score` in `field_comparisons` is
    its raw similarity, unweighted. Rows inside list items are described as
    they are today ([#418](https://github.com/awslabs/stickler/issues/418)).
  - The Hungarian matching example shows measured counts and the list score,
    and its result block is checkable.
- Amount examples no longer present a field threshold as rounding tolerance for
  `NumericComparator`. It scores 1.0 or 0.0, so the README, Best Practices,
  Evaluation and IDP Accelerator examples now set `absolute_tolerance=0.01` (or
  `x-aws-stickler-comparator-config`) instead of `threshold=0.95`, and amounts
  are out of the threshold tables
  ([#479](https://github.com/awslabs/stickler/issues/479))

- Corrected the install docs. They said Python 3.12+, but `requires-python` is
  `>=3.10` and CI tests 3.10 to 3.14. The Installation page now lists the
  `docsplit`, `reporting` and `all` extras, says `BERTComparator` downloads a
  model on first use, names every core comparator, and keeps only the import
  check under Verify, since `examples/` and `tests/` are not in the wheel
  ([#483](https://github.com/awslabs/stickler/issues/483))

## [1.0.1] - 2026-11-02

### Changed

- `to_json_schema()` and `to_stickler_config()` no longer write a plain
  pydantic `BaseModel` or a list of lists as a string, and warn on a union of
  models. Both fell back to `"string"` / `"str"` for a type they had no entry
  for, so the re-imported model could not load the data the original accepted.
  A plain model field, or a list of them, now exports as a free-form object
  (`{"type": "object"}`, `"dict"` in a Stickler config), since it is scored as
  one object the way a mapping is, and re-imports as `dict` with the
  comparator, threshold, weight and clip setting it declared; its own field
  types are not exported. A list of lists, including `List[List[Dict]]`,
  exports as nested arrays. A consumer reading the exported schema sees these
  types change. `to_stickler_config()` has no type for a union with a model
  arm, such as the `Union[Card, Bank]` that `from_json_schema()` builds from a
  multi-arm `anyOf`, or for a `StructuredModel` inside a nested list
  (`List[List[Card]]`). Both methods still write these exactly as 1.0.0 did,
  typed as a string, which cannot load the original data or (for the nested
  list, in the Stickler config) scores it differently, and emit a
  `UserWarning` naming the field on every export. `to_stickler_config()` on
  `List[A | B]`, which raised `AttributeError` in 1.0.0, now exports it as
  `List[Union]` with the same warning. This becomes a `ValueError`
  in 1.1.0. `Optional` and `Annotated` are stripped before the type is chosen,
  so a nested model or list of models declared as
  `Annotated[..., Field(...)] | None` exports as the model, and an annotated
  scalar such as `Annotated[int, Field(...)] | None` as its own type rather
  than a string. The warning reads the field, its list levels and the arms of
  a union, not other containers: `Union[List[Card], str]`,
  `Union[Dict[str, Card], str]` and `Tuple[Card, ...]` still export as
  `"string"` without one, `List[List[Dict[str, Card]]]` exports without the
  model's schema, and a union leaf in a list of lists
  (`List[List[Union[str, int]]]`) is still written as `"string"`.
  Parts B and C of [#349](https://github.com/awslabs/stickler/issues/349)

- A mapping field exports as a mapping. `to_json_schema()` wrote
  a `Dict[...]` field as `"type": "string"` and `to_stickler_config()` as
  `"type": "str"`, so the rebuilt model rejected every mapping, including the
  `{}` its own `default_factory=dict` exported. They now write
  `"type": "object"`, with `additionalProperties` for a primitive value type,
  and `"Dict[str, str]"`, or `"dict"` when a key or value type has no config
  name. A consumer reading the exported schema sees this type change. Through
  JSON Schema the field rebuilds as `dict`, without the value type.
  `List[Dict[...]]` items are not covered: `to_json_schema()` still exports
  them as `"string"` (see
  [#333](https://github.com/awslabs/stickler/issues/333))
  ([#306](https://github.com/awslabs/stickler/issues/306))

- A `StructuredModel` field typed `date`, `datetime`, `time`,
  `timedelta`, `Decimal`, `UUID` or `Enum` now reaches its comparator, and a
  declared comparator is always called. The dispatcher treated only `str`,
  `int` and `float` as scalars, so these fell through to the mismatched-types
  case: an identical value scored `0.0` and counted as a false discovery, and
  the declared comparator (including `DateComparator`) was never called. The
  zero-config path (`stickler.evaluate()` on a plain pydantic model) was
  unaffected, because its shadow models convert these values first.

  `compare_with()` and `compare()` now share one rule, so the two no longer
  disagree on such a pair. Results move for existing callers:
  - **A declared comparator is called for any non-structured pair**, including
    `bytes`, a custom class, a tuple or set, or a `date` against its ISO string
    under `DateComparator`. In `compare_with()` these scored `0.0` without the
    comparator being called.
  - **An inferred comparator sees only `str`/`int`/`float`, numbers (`Decimal`
    included), and related `date`/`time`/`timedelta`/`UUID`/`Enum` values.**
    Anything else is a mismatch in both readers. `compare()`, which feeds list
    matching, used to call the comparator for such a pair, so a `date` against
    its ISO string, `bytes`, or an arbitrary object now score `0.0` there.
  - **Enum members match only members of a related `Enum` class.** With an
    inferred comparator, two different `IntEnum` or `StrEnum` classes, or a
    member against a bare value, are now a mismatch where they used to compare
    as `int`/`str`.
  - **A `Decimal` is compared with an `int` or `float` as a number.**

  `Tuple` and `Set` fields with an inferred comparator are unchanged
  ([#391](https://github.com/awslabs/stickler/issues/391)), and #392 tracks
  merging the two readers into one implementation
  ([#383](https://github.com/awslabs/stickler/issues/383))

- `match_threshold` on a **primitive** field in a Stickler config now emits a
  `UserWarning` naming the model and field, once per model and field path. It is the object-level
  threshold; nothing reads it on a leaf, so `"match_threshold": 0.99` beside a
  `float` leaves that field at `threshold` 0.5 and scores it against a value
  the author never chose. The key is still ignored and the field scores as it
  did in 1.0.0. Use `threshold` on the field. This becomes a `ValueError` in
  1.1.0, matching the JSON Schema path, which already refuses the same
  misplacement. It stays accepted on the model and on a `structured_model`
  field, where it is read and where `to_stickler_config()` exports it
  ([#350](https://github.com/awslabs/stickler/issues/350))

- A field config that is not a mapping now raises `ValueError` naming the type
  it got, rather than reaching a containment test that gave an undocumented
  `TypeError`: `5` and `None` produced "argument of type 'int' is not iterable",
  and a list or set containing the string `"type"` got past the check and died
  later on subscripting
  ([#350](https://github.com/awslabs/stickler/issues/350))

- A float `NaN` is now absent, the same as `None`. Two identical
  `NaN`s scored `0.0` and counted as a false discovery, because `NaN` equals
  nothing under IEEE 754. `NaN` vs `NaN` or `None` is now a true negative
  scoring `1.0`, `NaN` vs a number is a false alarm or false negative, and
  comparators apply the same rule. This changes confusion counts for any field
  holding `NaN`, and can move a pass/fail verdict in either direction. A
  prediction of `NaN` where a number is expected was a false discovery and is
  now a false negative, which lowers recall: a Strands Evals `test_pass` that
  gates on recall can go from pass to fail at its default threshold. `NaN` vs
  `NaN` or `None` can now pass where it failed. First listed under Fixed; its
  effect on verdicts was measured in
  [#443](https://github.com/awslabs/stickler/issues/443)
  ([#367](https://github.com/awslabs/stickler/issues/367))

- A `None` element in a list is now absent. It is left out
  before matching, so it is never paired, counted or scored, and a list of only
  `None` is an empty list. A float `NaN` element counts as `None`; an empty
  string is still a value. This holds for lists of models and of primitives,
  in `compare_with()` and `compare()`, and reports keep each element's
  original index. Counting a `None` as an element credited two of them as a
  true positive, and counted a missed row as a false discovery, or as a true
  positive in a list of models, so recall stayed at `1.0`. For lists holding a
  `None`:
  - `[A, None]` against `[A, None]` is 1 TP, not 2;
  - `[A, B, C]` against `[A, None, C]` is 2 TP and 1 FN, where the missed `B`
    was an FD in a list of strings and a TP in a list of models;
  - `[A]` against `[None]` is an FN and `[None]` against `[A]` an FA, both
    previously FD, except a model against `None`, which was a TP;
  - `[None]` against `[None]` is a TN, not a TP.

  It also removes the order dependence these lists had. What a list held was
  read from its first element, so `[None, Model]` was treated as a list of
  primitives: the class gate and field-by-field scoring were skipped, and a
  `Cat` scored against a `Dog` got `0.961` with no warning
  ([#386](https://github.com/awslabs/stickler/issues/386)). The element class's
  `match_threshold` was likewise replaced by the parent's
  ([#322](https://github.com/awslabs/stickler/issues/322)). See
  [`None` elements in a list](https://awslabs.github.io/stickler/Advanced/classification-logic/#none-elements-in-a-list)

- A score that floating-point arithmetic leaves just under its
  threshold now gets the same verdict at every classification gate. A
  primitive list element allowed a `1e-10` tolerance, but a field, a nested
  model, a `List[StructuredModel]` pair, `EvalResult.matched` and
  `binary_compare()` used a bare `>=`. The Laptop pair in the threshold-gating
  docs scores `0.7999999999999999` against `match_threshold = 0.8`, so it was an
  FD and was not descended into, while the same score on a `List[str]` element
  was a TP. Each of these now uses `ThresholdHelper.is_above_threshold`. A score
  up to `1e-10` under its threshold:
  - counts as a TP instead of an FD, in the confusion matrix, `non_matches` and
    `field_comparisons`, for a field, a nested model, a list item's sub-field and
    a list pair;
  - keeps its score instead of being clipped to `0.0`, so `field_scores` and
    `overall_score` can rise, and `ComparisonInfo.compare()` and
    `ComparableFieldConfig.compare()` return it;
  - opens a list pair for field-by-field evaluation;
  - sets `EvalResult.matched`, makes `BaseComparator.binary_compare()` return
    `(1, 0)`, and counts as a TP in `HungarianMatcher.calculate_metrics` and the
    `evaluator_format=True` fallback metrics.

  A score further under the threshold is unchanged, and so is a primitive list
  element. `ANLSStarComparator`'s `leaf_threshold` and the bounding-box
  `iou_thresholds` are separate metrics and keep their exact comparison
  ([#417](https://github.com/awslabs/stickler/issues/417)). See
  [Meeting a Threshold](https://awslabs.github.io/stickler/Getting-Started/thresholds-and-metrics/#meeting-a-threshold)

- `compare_with(evaluator_format=True)` without `document_non_matches=True`
  now emits a `DeprecationWarning`, once per process. Its `"non_matches": []`
  is unchanged from 1.0.0, a plain list, but it means the records were not
  collected, not that none were found: `print_non_matches` and the HTML report
  print `No non-matches found.` over it even for a document with a wrong field.
  The printers' "records were not collected" message (#298, #411) does not yet
  apply to evaluator-format output; it applies once 1.1.0 omits the key there,
  as the default `compare_with()` dict already does. To read records, pass
  `document_non_matches=True`. Scores and counts are unchanged
  ([#413](https://github.com/awslabs/stickler/issues/413))

- The Strands Evals golden snapshot now covers three `NaN` shapes
  (`lead/nan_for_value`, `lead/nan_both`, `lead/nan_vs_none`), so the `NaN`
  change ([#367](https://github.com/awslabs/stickler/issues/367)) is recorded
  and any further movement fails CI. The
  snapshot's `Lead` aggregate moves because it now averages over three more
  cases; no existing case's values change. Test-only; no runtime behaviour
  changes.

- The Strands Evals golden snapshot now covers the two `None`-in-a-list corpus
  shapes (`tagged/none_element`, `tagged/leading_none`). They were held out of it
  while the change that moves them was open, so future behaviour drift in those
  shapes fails CI instead of passing unnoticed. Test-only; no runtime behaviour
  changes.

### Fixed

- **A once-per-process warning raises on every call under `-W error`.** The
  helper recorded a warning as shown before showing it, so when the warning
  filter turned it into an exception (`-W error`, or pytest's
  `filterwarnings = error`) only the first call raised, every later one passed
  silently, and a later `pytest.warns` saw nothing. Which test failed depended
  on test order. A warning is now recorded only once it has been emitted.

- **The HTML report's field performance table now escapes field names.** It
  wrote each name into the page as raw HTML, while the chart beside it escaped
  the same name, so a name containing `<`, `>` or `&` was read by the browser as
  markup. A field name that is not a string no longer raises there, and the
  non-matches table truncates a long value before escaping it, so the cut can
  no longer split an entity such as `&amp;`
  ([#422](https://github.com/awslabs/stickler/issues/422))

- **The HTML report's Executive Summary escapes its `Documents` count.** A
  `document_count` assigned to a `ProcessEvaluation` after construction, or set
  through `model_construct`, is not validated as an `int`, so a string assigned
  there was written into the page unescaped. Document data does not reach this
  value.

- List reporting ([#332](https://github.com/awslabs/stickler/issues/332)):
  `non_matches` and `field_comparisons` reuse the pairings, scores, and
  threshold decisions made during list scoring. Rejected pairs produce indexed
  false-discovery records. Primitive-list reports avoid extra comparator calls
  and preserve scoring's threshold tolerance. Standard structured-child reports
  reuse scored child results; custom comparison overrides retain their fallback.
  Field-comparison rows treat float `NaN` as missing, consistently with scoring,
  both for top-level fields and fields in accepted structured-list pairs.
  A nested list row inside a list element reports `match=False` when an element
  was a false discovery, false alarm or false negative, so `field_comparisons`
  agrees with `non_matches`.

- **A `List[Dict[...]]` field exported by `to_json_schema()` can now load its
  own data.** The element was exported as `items: {"type": "string"}`, so
  `from_json_schema()` rebuilt the field as `List[str]` and raised
  `ValidationError: Input should be a valid string` on the data the original
  model accepted. A list whose element is any mapping (`Dict`, `dict`,
  `Mapping`, optionally `Optional`) now exports `items: {"type": "object"}`
  (`["object", "null"]` for an optional element) and re-imports as
  `List[dict]` (`List[Optional[dict]]` for an optional element), including on
  a model built with `from_pydantic()`, with the two limits the
  [export guide](https://awslabs.github.io/stickler/Advanced/model-export/)
  states. A consumer reading the exported schema
  sees the `items` type change from `"string"` to `"object"`.
  `to_stickler_config()` now writes a mapping element as `List[Dict]`
  (`List[Optional[Dict]]` for an optional element), which `model_from_json()`
  re-imports as written; it wrote `List[Mapping]` or `List[Counter]`, which
  `model_from_json()` refused with `Unknown type`, and `List[dict]` for a
  `dict` element, which loaded and is now written `List[Dict]` too. On a `from_pydantic()` model
  it still writes `List[Any]`, which loads the same data. Both
  exports now carry the comparator, threshold, weight and clip the field
  resolves even when it is declared without `ComparableField`, so it scores as
  the original did (`0.5` for one wrong key of two) unless the data relied on
  coercion to the value type, which is not exported. Before, such a field could
  not be re-imported: the JSON Schema path raised `ValidationError`, and
  `model_from_json()` refused it for having no comparator. A declared
  `ComparableField` whose annotation resolves only at `model_rebuild()` now
  exports ANLS* with clip off, what the engine scores with, instead of
  Levenshtein with clip on (`0.5`, not `0.95`, for the same data after the
  round trip)
  ([#333](https://github.com/awslabs/stickler/issues/333))

- **A `RootModel` is now refused when the evaluator is built, instead of failing
  once per document or scoring a wrong value `1.0`.** `eval_for()` accepted one
  and returned a spec. What happened next depended on the root type:
  `RootModel[list[...]]` raised `AttributeError: 'list' object has no attribute
  'keys'`, `RootModel[int]` raised `'int' object has no attribute 'copy'`,
  `RootModel[dict[...]]` raised a `ValidationError` for a missing `root`, and
  **`RootModel[Model]` scored `1.0` for two values that differed in every
  field.** The two `AttributeError`s named neither the shape nor a field; the
  mapping case named `root`, the shadow's own field rather than the model field
  that held the value. None of the three said the shape was unsupported, and all
  three arrived once per document rather than once at configuration time; the
  fourth reported a perfect match for a wrong prediction. `eval_for()`,
  `evaluate()` and `StructuredModel.from_pydantic()` now raise `TypeError`
  naming the class and pointing at declaring the root value as a named field on
  a `BaseModel`. The refusal covers every model the zero-config builder mirrors,
  so a `RootModel` in a field (`Holder.pt`) or as a list element
  (`Holder.items[]`) is refused too, with the path in the message; both scored
  `1.0` for values differing in every field before this. A root value is still
  not compared, and an explicitly configured `StructuredModel` is unchanged: it
  is used as configured and never mirrored, so its fields keep the comparators
  the caller declared
  ([#366](https://github.com/awslabs/stickler/issues/366))

- **`specs_for` now refuses what the builder refuses, starting with a
  `RootModel`.** After #366 it still returned specs for the root's internal
  `root` attribute, such as `pt.root.x`, a path no data carries and that is
  never scored. It now raises the same `TypeError` as `structured_model_for`
  for any class the builder refuses: a `RootModel`, a recursive model, a field
  named `extra_fields`, or a model with no fields. A class that is not a
  pydantic model now raises `TypeError` rather than `AttributeError`.
  `explain()` on an `EvalSpec` is unchanged: its model was either already
  built, or written by hand and never built. An explicitly configured
  `StructuredModel` is never built either, so it is not checked: a `RootModel`
  reached through one is still described
  ([#423](https://github.com/awslabs/stickler/issues/423))

- **An unrecognized key in a model config is now reported instead of dropped.**
  `model_from_json` read a closed set of keys and ignored everything else, so
  `"threshhold": 0.99` built at the fallback 0.5 with no exception and no warning,
  and every score under it was wrong with nothing to point at. Unknown keys now
  emit a `UserWarning` naming the key and listing the accepted ones, at both field
  and model level. The key was never applied, so the model still builds. A nested
  field's `model_name` stays accepted: it is not read, but `to_stickler_config()`
  exports it, so rejecting it would break the library's own round-trip
  ([#350](https://github.com/awslabs/stickler/issues/350))

  The warning names the full path (`billing.city`, not `city`) and is deduped on
  the model it came from as well as on that path, so two fields sharing a name
  each report, and a second `model_from_json` in the same process still warns.
  Keyed on the leaf name alone, the first model built in a process silenced every
  later one carrying the same typo.

- **The class gate on a nested field no longer warns about discarded pairs when
  `StructuredModel` list rows are matched.** `compare()` is the cost function for a list of `StructuredModel`
  rows, and it reached the gate for every cell of the cost matrix. An all-correct
  `List[Holder]` scored `1.0` with `tp=2` and still warned that a `Cat` had been
  compared against a `Dog`, and because `warn_once` spends one message per field,
  the real `Cat`-vs-`Dog` pair that followed warned nothing. When `HungarianHelper`
  matches `StructuredModel` list rows (`compare_with`, `compare`, and nested lists),
  the class-mismatch and mapping warnings are now deferred to the pairs the matcher
  keeps, which are scored again through `compare_with` and carry the warning. A
  bare `HungarianMatcher`, and an `Any` field whose list does not start with a
  model, still score every cell with warnings on, as before, so they can still
  spend the field's one message on a discarded cell; that is left to a follow-up.
  Scores and counts are unchanged ([#336](https://github.com/awslabs/stickler/issues/336))

- **The pretty printers no longer report success over results that carry no
  non-match records.** `print_non_matches` and `print_evaluation_results` printed
  `✅ No non-matches found - all fields matched successfully!` for `EvalResult.raw`
  or a `compare_with()` dict computed without `document_non_matches=True`,
  including one with a wrong field, because that dict has no `non_matches` key
  and the printers fell back to the always-empty `confusion_matrix["non_matches"]`
  placeholder. They now say the records are missing and how to collect them. The
  same applies to a bulk `ProcessEvaluation` built with
  `document_non_matches=False`. `print_non_matches` on input that is not a result
  at all now prints an error. An empty record list still prints a success
  message, now `✅ No non-matches found.` without the `all_fields_matched`
  wording removed in #287
  ([#298](https://github.com/awslabs/stickler/issues/298))

- **The HTML report no longer claims a document is clean when it holds no
  non-match records.** The Non-Matches Analysis section rendered `No non-matches
  found.` for a `compare_with()` dict computed without `document_non_matches=True`,
  including one with a field scoring `0.0`, and for a bulk `ProcessEvaluation`
  built with `document_non_matches=False`. `DataExtractor.extract_non_matches`
  returned `[]` for both "no records collected" and "collected and empty", so the
  renderer could not tell them apart. It now returns `None` for the first, and the
  section says the records are missing and how to collect them. An empty record
  list still renders the success message. Not yet covered: results from
  `aggregate_from_comparisons()`, a bulk run in which every document raised
  ([#425](https://github.com/awslabs/stickler/issues/425))
  ([#411](https://github.com/awslabs/stickler/issues/411))

- **`ComparableField` accepts `default_factory`.** It always forwarded its own
  `default` to pydantic's `Field`, so the two collided and every collection field
  raised `TypeError: cannot specify both default and default_factory` -- the case
  pydantic's own documentation tells users to reach for. Supplying both a `default`
  and a `default_factory` still raises, as it does in plain pydantic, except
  `default=...` or `PydanticUndefined`, which pydantic ignores beside a factory,
  so the field is optional
  ([#306](https://github.com/awslabs/stickler/issues/306))

  Both exporters were taught about factories at the same time, since nothing could
  reach them while the field itself refused to build. `to_stickler_config()` wrote
  `PydanticUndefined` through verbatim, so `json.dumps()` on the result raised and
  the in-process round trip rebuilt the field as required; `to_json_schema()` dropped
  the default instead, so `from_json_schema()` gave back `None` where the author
  wrote `default_factory=list` and the failure surfaced at the first `.append()`.
  Both now emit the value the factory produces, for `list`, `dict` and `set`, on a
  field exported as a list or a mapping. A field exported as a scalar (`Set[str]` is
  written as `"str"`) gets no default rather than one its rebuilt type rejects. Any
  other factory is left unexported rather than called during an export. A set
  default, from a factory or written literally, is emitted as a list, because JSON
  has no set type. `to_stickler_config()` also writes `required` on a
  `List[StructuredModel]` field now; without it a required list rebuilt as optional.
  On an `Optional` field `to_stickler_config()` writes no empty `[]` or `{}`
  default, since a config has no nullable flag and only a `None` default
  rebuilds the field as `Optional`. The rebuilt field defaults to `None` where
  the original had `[]` or `{}`; scores are identical, though `model_dump()`
  shows `null`. Only an empty list or mapping default is covered: any other
  default on an `Optional` field (`Optional[List[int]] = [1]`,
  `Optional[str] = ""`) is written and still rebuilds non-nullable, as before.
  `model_from_json()` now applies the widening to a `list_structured_model`
  field too, which rebuilt as `List[Model]` and rejected `None`; an empty
  literal `[]` on a non-Optional `List[Model]` is now exported, so that field
  stays non-nullable. A `List[Model]` default that is not written (a non-empty
  literal such as `[Sub(...)]`, a tuple, or a factory other than `list`,
  `dict` or `set`) rebuilds as `Optional` with a `None` default, so the
  rebuilt model now accepts `None` even where the original `List[Model]` was
  not `Optional`; `None` scores the same as `[]`.

- **`raw_similarity_score` on a primitive list node is now the unclipped
  score.** It carried the clipped, coverage-scaled mean, the same number as
  `threshold_applied_score`, so it contradicted its name and `compare()`, and
  the unclipped number could not be read from `compare_with()` output. It is now
  the same mean with no element clipped, `sum(pair scores) / max(len(gt),
  len(pred))`: `["apple", "banana"]` vs `["apple", "banxxx"]` at threshold 0.9
  reported `0.5` and now reports `0.75`, which is what `compare()` returns. On a
  `List[StructuredModel]` each pair's score is the item's own `overall_score`,
  whose fields are already clipped, so its raw score is still clipped inside
  each item and moves only where a pair's own score is below the list's 0.01
  floor: one pair scoring `0.005` reported `0.0` and now reports `0.005`.
  Report-only: `similarity_score`, `threshold_applied_score`, `field_scores`,
  `overall_score` and every confusion count are unchanged.
  `EvalResult.explain()` reads it, so a list field's `raw_similarity` moves the
  same way, and a primitive list whose paired elements were all clipped now gets
  a `verdict`, worded for a coverage-scaled mean
  ([#330](https://github.com/awslabs/stickler/issues/330))

- **`evaluator_format=True` precision and recall no longer swap when a value is
  missed.** Without `include_confusion_matrix=True`, `overall` was a conversion
  of the score that charged every lost point to precision once the score reached
  0.5, and each list field's `overall` always was. One TP and one FN, such as
  `[A, B]` vs `[A]`, reported precision `0.5` and recall `1.0`; they now report
  `1.0` and `0.5`, as `TP / (TP + FP)` and `TP / (TP + FN)` define them and as
  the same call already reported with the confusion matrix included. Both now
  read the node's confusion counts, honour `recall_with_fd`, and equal that
  node's `derived` block. Each `items[i]` of a `List[StructuredModel]` field is
  that pair's own evaluator-format result, so its `overall` moves the same way.
  A node with no TP, FP or FN (both sides empty) has no precision or recall to
  read and keeps its previous value. For a TN-only document that value still
  depends on the flag: the document's `overall` precision, recall and F1 are
  `1.0` without the confusion matrix and `0.0` with it
  ([#434](https://github.com/awslabs/stickler/issues/434)). A TN-only list
  field's `overall` is `1.0` either way. `anls_score`, and
  the metrics of a field that is not a list, are unchanged.
  Only evaluator-format output moves: scores and counts are unchanged

- **The HTML report accepts a non-string document id.** `evaluate_dataframe`
  reads `doc_id` straight off a DataFrame column, so an integer id, ordinary
  from CSV, parquet or a database, made `generate_report()` return
  `success=False` with no page written. The report now renders, and selecting
  such a document in the Report View shows that document's numbers instead of
  the aggregate. A `None` or missing id is left as is. A `document_files`
  mapping keyed by a non-string id still fails in the document gallery
  ([#454](https://github.com/awslabs/stickler/issues/454))

### Security

- **A document value can no longer run as script in the HTML report.** With
  `individual_results_jsonl_path`, the report embeds each document's values as
  JSON inside a `<script>` block, and `json.dumps` left `<` as is. A browser
  ends the block at the first `</script`, so a ground-truth or predicted value
  carrying `</script><script>...</script>` ran as its own script when the
  report was opened. Values are model output or third-party documents, so this
  needed no access to stickler or the host. A JSON Schema property name reached
  the same block through the field thresholds. `<`, `>`, `&`, U+2028 and U+2029
  are now written as `\uXXXX`, which the page's JavaScript reads as the same
  characters. Present since 0.1.3
  ([#431](https://github.com/awslabs/stickler/issues/431))

- **A PDF in `document_files` can no longer run script in the HTML report.**
  The report loads pdf.js 3.11.174, which is affected by CVE-2024-4367: with
  eval allowed, a crafted font runs JavaScript in the page's origin when the
  PDF is opened in the Report View. That needs the report served over HTTP(S),
  which the reporter README recommends for PDFs. The viewer now passes
  `isEvalSupported: false`, the upstream mitigation; pdf.js itself is not
  upgraded. Present since 0.3.0, the first wheel that ships the viewer

- **The field performance table escapes its confusion counts.**
  `generate_report()` accepts a plain dict, so a caller assembling its own
  metrics could put markup in the `tp`, `fd`, `fa` or `fn` cells and have a
  browser parse it. Not reachable from document data

### Performance

- **A report generated with `individual_results_jsonl_path` takes longer to
  write.** The escaping that keeps document data from ending the report's
  `<script>` block runs over the whole embedded blob and takes a slower path
  than the plain `json.dumps` it wraps: 467 ms against 42 ms at 1.0.0 for
  1,000 documents, a 13.3 MB blob. Evaluation results are unaffected; this is
  report-generation time only. A faster form with byte-identical output is
  tracked in [#457](https://github.com/awslabs/stickler/issues/457)

### Documentation

- Corrected which paths in `BulkStructuredModelEvaluator` `field_metrics` get a
  `mean_score`. The guides said `compare_with()` scores only the list parent of a
  `List[StructuredModel]`. A list element's own `StructuredModel` and
  `List[StructuredModel]` fields (`items.addr`, `items.parts`) are scored too,
  but each document's value is its first matched element pair's score, not a
  mean over pairs, so it depends on element order
  ([#428](https://github.com/awslabs/stickler/issues/428)). Every other path
  inside an element (`items.name`, `items.tags`, `items.addr.city`,
  `items.addr.geo`, a plain `BaseModel` field) carries confusion-matrix counts
  but no `mean_score`. All of them count only element pairs that met the
  match threshold: a pair below it emits no element fields at all. Scoring is
  unchanged ([#249](https://github.com/awslabs/stickler/issues/249))

- Corrected the last row of the 1.0.0 table under "The element gate judges a
  PAIR, not a list". Under its bare `Optional[List[Any]]` heading,
  `[Plain, NoteSM]` vs `[Plain, Note2SM]` scores `0.5`, not `1.0`, and scored
  `0.0`, not `0.5`, under the list-wide gate. The published `1.0`, `0.5`, `1.0`
  hold only with a comparator declared on `f`. The bare `0.5` is the refused
  `Plain` pair (`[Plain]` vs `[Plain]` scores `0.0` bare), not the cross-class
  rule. Scoring is unchanged
  ([#338](https://github.com/awslabs/stickler/issues/338))

## [1.0.0] - 2026-09-11

### Added

- Config-driven models can have their unspecified fields inferred, with
  `infer_unspecified_fields` on a Stickler config or
  `x-aws-stickler-infer-unspecified` on a JSON Schema object. A large extraction
  schema usually has a handful of fields whose comparison rules matter and a long
  tail where anything sensible will do; this covers the tail.

  Before, the paths gave three different answers to "no comparator named", none of
  them what `stickler.evaluate()` chooses for the same field:

  ```
  model_from_json()      raises
  from_json_schema()     number -> NumericComparator @ 0.50
  stickler.evaluate()    number -> NumericComparator @ 0.95
  ```

  Inference supplies **both** the comparator and the threshold, so an unspecified
  field now matches `stickler.evaluate()` exactly -- asserted against `auto`'s own
  output rather than against literals, so the two cannot drift:

  | field | without the flag | with it |
  |---|---|---|
  | `total: float` | NumericComparator @ 0.5 | NumericComparator @ 0.95 |
  | `paid: bool` | ExactComparator @ 0.5 | ExactComparator @ 1.0 |
  | `issued` (`format: date`) | DateComparator @ 1.0 | DateComparator @ 0.95 |
  | `vendor: str` | LevenshteinComparator @ 0.5 | LevenshteinComparator @ 0.85 |

  A field opts in on its own with `"comparator": "auto"`
  (`x-aws-stickler-comparator: "auto"` in a schema), and **precedence runs both
  ways**: `"auto"` infers one field in an otherwise explicit config, and naming a
  comparator pins one field in an otherwise inferred one. A nested model can scope
  inference to its own subtree in either direction, on both paths:
  `infer_unspecified_fields` on a `structured_model` field, or
  `x-aws-stickler-infer-unspecified` on a nested object.

  `"auto"` applies to a scalar or a list of scalars. A nested object is compared
  recursively and an array of objects by Hungarian matching, so neither has a
  comparator to infer, and `"auto"` on one raises an error naming
  `x-aws-stickler-infer-unspecified` instead.

  Naming a comparator pins the field's **threshold** as well, rather than inferring
  it. A threshold only means something beside the metric that produced the score, so
  inference's threshold belongs to the comparator inference would have chosen, not to
  one the caller named instead. Per-parameter filling covers `threshold`, `weight`,
  `clip_under_threshold` and `comparator_config` for a field that let inference pick
  the comparator. `comparator_config` is **merged** over the inferred one on **both
  paths**, so setting `absolute_tolerance` on an inferred `NumericComparator` keeps
  the `relative_tolerance` of `0.001` that inference chose, whether it arrives as
  `comparator_config` or as `x-aws-stickler-comparator-config`.

  A list is inferred from its **element** type, on every path, because that is what
  the comparator is applied to: `{"type": "List[float]"}`,
  `{"type": "array", "items": {"type": "number"}}` and a pydantic `List[float]` all
  resolve to `NumericComparator @ 0.95`. A bare `{"type": "list"}` declares no
  element type, so it falls to `ExactComparator @ 1.0` -- elements are still compared
  one by one, but without an element comparator, so `[1.0]` against `[1.0000001]`
  scores 0.0. Write the element type out.

  A mapping field takes the model's `match_threshold` as its field threshold, since
  a dict with undeclared keys is judged as an object. `match_threshold` now reaches
  inference on both config paths, so

  ```json
  {"match_threshold": 0.9, "infer_unspecified_fields": true,
   "fields": {"meta": {"type": "dict"}}}
  ```

  gives `ANLSStarComparator @ 0.9`, matching
  `stickler.eval_for(cls, match_threshold=0.9)`. The flag is part of the example
  because without it that config raises, this being a field with no comparator.

  **Partial configuration is filled in per parameter.** A field that names some
  parameters keeps them and infers only the rest, so
  `{"type": "float", "threshold": 0.99}` gets `NumericComparator` with the author's
  `0.99`. Treating any config as "fully configured" was what left that field on the
  type-blind Levenshtein default -- a threshold tuned against edit distance over
  `"1000.00"` and `"1000.0"`.

  **Off by default.** `model_from_json()` still refuses a primitive field with no
  comparator unless asked, and `from_json_schema()` keeps its comparator defaults.
  Enabling it changes reported metrics for any field left unspecified, so it is
  never implied. The refusal now names both ways to opt in rather than only saying a
  comparator is required.

  **Two things move with the flag off**, and both are silent-drop fixes rather than
  part of the feature.

  The FIRST: `x-aws-stickler-comparator-config` was read only in the branch
  that also named `x-aws-stickler-comparator`, so a schema that configured the type
  default without naming it had its config discarded:

  ```
  {"type": "number", "x-aws-stickler-comparator-config": {"relative_tolerance": 0.5}}
    before   NumericComparator()                          config dropped
    after    NumericComparator(relative_tolerance=0.5)
  ```

  The Stickler-config path honours the same key once the field is expressible there
  at all -- with no comparator and no flag it refuses the field outright rather than
  dropping the config -- so the schema side was silently losing a setting the author
  wrote where the config side would have told them. That is the class of defect
  [#210](https://github.com/awslabs/stickler/issues/210) is about. It is not gated
  behind `infer_unspecified_fields` because it has nothing to do with inference: the
  author named a config and it is now applied. **Scores move for any existing schema
  that carries `x-aws-stickler-comparator-config` with no comparator beside it.**

  The SECOND: `ComparatorRegistry.create_instance` no longer drops a whole
  `comparator_config` because ONE key in it is unknown. It used to retry with the
  config removed, so a single stale key silently discarded every valid setting
  beside it; it now applies the keys the comparator accepts, names the ones it does
  not in a `UserWarning`, and drops only those. Measured with the flag off, on the
  documented hand-edit-the-exported-comparator workflow:

  ```
  {"type": "str", "comparator": "ExactComparator",
   "comparator_config": {"case_sensitive": false, "ignore_whitespace": true}}

                'ACME Corp' vs 'acme corp'
    before        0.0     case_sensitive=True    whole config dropped, silently
    after         1.0     case_sensitive=False   'ignore_whitespace' named, ignored
  ```

  **Scores move for any config carrying one unknown key beside valid ones**, in the
  direction of honouring what the author wrote. Two consequences worth stating: the
  `UserWarning` is new output on a previously silent path, so a run under
  `python -W error::UserWarning` now raises where it used to build a model; and a
  `comparator_config` that is not a mapping at all is now refused with a
  `ValueError` naming the field, on both front doors, where the config path
  previously ignored it and one revision of this change let an `AttributeError`
  escape `model_from_json` against a docstring promising `ValueError`.

  `explain()` no longer reports an inferred field as `explicit`. It carries the
  inference trail instead, with the same `source` values `stickler.evaluate()` uses
  (`type`, `name-token`), which is the reporting half of
  [#210](https://github.com/awslabs/stickler/issues/210):

  ```
  invoice_id   ExactComparator        1.0    explicit
  total        NumericComparator      0.95   name-token
  paid         ExactComparator        1.0    type
  ```

  One limit worth knowing: `model_from_json()` has no `date` type, and inference
  will not apply a comparator the declared type cannot support. A field named
  `issued_date` declared as `str` keeps `LevenshteinComparator` and records why in
  `why`. Such a field reports `source: type`, because the type default is what
  shipped; the refused rule appears in `why` under a `name-token-unused:` prefix.
  Use `{"type": "string", "format": "date"}` on the schema path, or name
  `DateComparator` explicitly ([#239](https://github.com/awslabs/stickler/issues/239)).

- **`NormalizedComparator`** for explicit formatting-insensitive equality.
  Its independent case, whitespace, and punctuation options round-trip through
  JSON Schema. Punctuation follows Unicode `P*` categories, whitespace follows
  `str.isspace()`, and Unicode symbols and combining marks remain significant
  ([#223](https://github.com/awslabs/stickler/issues/223)).

- **`ANLSStarComparator`**, which scores a `dict` (or any nesting of dicts and
  lists) structurally instead of by whole-object equality, and is now what
  zero-config evaluation installs for a `dict` / `Dict[...]` / `Mapping[...]`
  field. Ground truth
  `{"vendor": "Acme Corporation", "terms": "Net 30", "po": "PO-88231"}`:

  | prediction | before | after |
  |---|---|---|
  | `vendor` abbreviated to `"Acme Corp"` | 0.0 | 0.8542 |
  | `po` key missing | 0.0 | 0.6667 |
  | extra `currency` key | 0.0 | 0.7500 |
  | all three values wrong | 0.0 | 0.0 |

  Before, the first three were indistinguishable, so a dict field could not rank
  two extractors, detect a regression, or say which document got worse. That is
  the `Equals` antipattern this library exists to replace, and dict fields were
  the one place it survived ([#277](https://github.com/awslabs/stickler/issues/277)).

  The per-leaf cutoff (tau) is the comparator's `leaf_threshold`, settable per
  field with `ComparableField(comparator=ANLSStarComparator(leaf_threshold=...))`.
  It is deliberately not called `threshold`, which means the same thing on this
  comparator as on every other: the score at which a field counts as a match. It
  defaults to `0.5`, the standard ANLS value, and the default is load-bearing:
  raising it to `0.85` makes an abbreviated value and a missing key both score
  `0.6667` on a three-key mapping, collapsing the distinction this comparator
  exists to provide. It is not safe at `0.0` either, since with no cutoff an
  unrelated string earns credit for incidental character overlap. A general
  per-field override for the zero-config path is
  [#263](https://github.com/awslabs/stickler/issues/263).

  ANLS* comes from the [`anls_star`](https://pypi.org/project/anls_star/)
  project (Apache-2.0); see `NOTICE`. Stickler's implementation was already
  present as `anls_score`, which now also accepts `threshold=`.

### Removed

- The deprecated `aggregate` parameter on `ComparableField`, along with its dead
  code path (`_is_aggregate_field`, `ConfigurationHelper.is_aggregate_field`, and
  the `parent_is_aggregate` plumbing in the confusion-matrix calculator). The
  flag had no effect once aggregation moved to the comparison layer in
  [#94](https://github.com/awslabs/stickler/issues/94): every node in
  `compare_with()` output already carries an `aggregate` block summing the
  primitive field metrics below it. Passing `aggregate=` now raises `TypeError`
  instead of emitting a `DeprecationWarning`. The comparison parameters after
  `default` (`clip_under_threshold`, `alias`, ...) are now keyword-only, so an
  old five-positional call raises `TypeError` rather than silently rebinding its
  fifth argument to `clip_under_threshold`. A JSON Schema carrying
  `x-aws-stickler-aggregate` still imports — the key is accepted but ignored — so
  existing schema files keep loading.
  ([#226](https://github.com/awslabs/stickler/issues/226))

- **Deprecation shim for `compare()` → `_compare()` rename**
  (`BaseComparator.__init_subclass__`), removed in 1.0 as the 0.7.0
  deprecation promised.

  A comparator that extends `BaseComparator` directly and implements only
  `compare()` is abstract again and raises `TypeError` at construction, naming
  `_compare`. The same applies to one that inherits `compare()` from a mixin
  over `BaseComparator`.

  A comparator that extends a *concrete* comparator and supplies `compare()`
  still constructs, because `_compare()` reaches it through the MRO. Its
  `compare()` shadows the template method, so it can bypass the `None` policy
  and score `None` as a present value. Python cannot prevent that shadowing,
  so `BaseComparator.__init_subclass__` now reports it instead: a
  `UserWarning` at class-definition time, pointing at the `class` statement.
  This replaces the shim's `DeprecationWarning` and is visible by default,
  which the `DeprecationWarning` was not.

  The warning cannot tell a faithful `super().compare()` pass-through — which
  keeps the policy intact and is correct — from one that transforms values
  first, so it fires on both.

  Migrate by renaming `compare()` to `_compare()` and removing any `None`
  handling -- `_compare()` is only called when both arguments are non-`None`.
  Grep your comparators for `def compare(` to find the overrides that need
  renaming. If you are overriding `compare()` deliberately to customise the
  `None` policy, define `_compare()` as well and the warning goes quiet
  ([#215](https://github.com/awslabs/stickler/issues/215)).

### Changed

- `ComparableField(clip_under_threshold=...)` now defaults to `None` meaning
  "not specified" rather than `True`. The effective default is unchanged; the
  sentinel lets a mapping-annotated field default to `False` (so partial credit
  is not zeroed) while an explicit `True` or `False` is always honoured.

- JSON Schema import now delegates standard types, local references, combiners,
  and constraint parsing to `json-schema-to-pydantic`. Stickler retains a narrow
  adapter for comparison metadata and nested `StructuredModel` creation. Parsed
  types still choose comparison behavior, but schema constraints do not reject
  imperfect predictions before scoring: malformed enum, date, and
  constraint-violating values remain constructible and reach their comparator.

  Unconfigured enum fields now use `ExactComparator` at threshold `1.0`, and
  `date` / `date-time` formats use `DateComparator` at threshold `1.0`; both used
  `LevenshteinComparator` at threshold `0.5` before this change, so default scores
  can move for those fields.
  This adds support for valid Draft 7 multi-type unions and multi-arm `allOf`,
  `anyOf`, and `oneOf` schemas; recursive models and `patternProperties` remain
  explicit unsupported boundaries ([#212](https://github.com/awslabs/stickler/issues/212)).

- Confidence AUROC and document-splitting statistics now use NumPy
  implementations with randomized scikit-learn and SciPy equivalence tests.
  `scikit-learn` is no longer a core dependency, and the `docsplit` extra now
  adds only pandas; SciPy remains isolated to the `semantic` extra
  ([#216](https://github.com/awslabs/stickler/issues/216)).

- **Breaking:** `EvalResult.matched` is now `overall_score >= match_threshold`,
  defined directly rather than read from the removed `all_fields_matched` key.
  This is the definition its docstring already claimed ("the `match_threshold`
  knob's model-level verdict"), and it cannot disagree with the `overall_score`
  sitting beside it. The two definitions do diverge: with one wrong field among
  six the score is `0.8333`, so the old key read `False` where
  `overall_score >= match_threshold` reads `True`.

- `EvalResult.matched` now honours a `StructuredModel` subclass's own declared
  `match_threshold` when the caller does not pass one to `evaluate` / `eval_for`.
  It previously always compared against the facade default of `0.7`, so a model
  declaring `match_threshold = 0.95` reported a `0.80` pair as matched. Passing
  `match_threshold=` explicitly still overrides the declaration, and a class that
  declares nothing is unaffected.

### Fixed

- **A model whose declared weights sum to zero no longer scores `1.0` for
  disagreeing values.** `compare()` returned `1.0` whenever its weighted
  denominator was zero, which conflated two causes: nothing was compared
  (identical empty objects, the intent of
  [#233](https://github.com/awslabs/stickler/issues/233)) and fields were
  compared but every declared weight was `0.0`. In the second case the values
  can disagree completely, and because `compare()` is the Hungarian cost
  function, a spurious `1.0` made every pairing in a list of such models free.
  `ComparableField(weight=0.0)` on `"aaa"` vs `"zzz"` scored `1.0`; it now
  scores `0.0`, matching both `compare_with()` and the 0.7.0 behaviour.
  Identical empty objects still score `1.0`.

- **Scores change for mapping fields explicitly using `NormalizedComparator`.**
  Both `compare` and `compare_with` now warn and count the pair as a false
  discovery with score `0.0`, even for identical dictionaries. For example,
  `Optional[Dict[str, Any]] = ComparableField(comparator=NormalizedComparator())`
  with `{"k": "v", "n": 1}` on both sides previously scored `1.0`; it now scores
  `0.0`. Reordering the prediction's keys previously scored `0.0` and still does,
  but now warns. Use `ANLSStarComparator()` for structural comparison or
  `ExactComparator()` for order-independent whole-mapping equality instead.
  The refusal is unconditional, including when case, whitespace and punctuation
  options disable those transforms. Scalar normalization is unchanged
  ([#315](https://github.com/awslabs/stickler/issues/315)).

- **Breaking:** a threshold set on a comparator now reaches the field that names
  it. `Comparator(threshold=...)` was accepted everywhere and read almost
  nowhere: the only functional reader outside ANLS\* is `binary_compare()`, which
  has no callers in `src/`, so

  ```python
  ComparableField(comparator=LevenshteinComparator(threshold=0.95))
  ```

  produced a field whose verdict threshold was `0.5`. The value was stored on the
  comparator and visible in its `repr`, and never consulted. A threshold is only
  meaningful beside the metric that produced the score, since `0.85` means one
  thing on edit distance and another on a semantic embedding, so discarding one
  the caller wrote was the wrong default.

  `ComparableField(threshold=...)` now defaults to `None` meaning "not
  specified". A threshold stated on the field always wins; otherwise one
  explicitly set on the comparator is adopted; otherwise `0.5` stands in until
  inference owns that case ([#239](https://github.com/awslabs/stickler/issues/239)).

  A comparator's own **default** threshold is deliberately not adopted. Those
  defaults were never audited as verdict thresholds and several are wrong for the
  job: `DateComparator` defaults to `1.0` while awarding `0.7` for a match with no
  year, so adopting it would clip that comparator's own feature to zero.

  An out-of-tree comparator that still declares a concrete default keeps its
  pre-0.8 behaviour and warns once. `threshold is not None` is exact only for a
  comparator that defaults its own parameter to `None`; one written to the pattern
  the docs taught until now --

  ```python
  def __init__(self, threshold: float = 1.0):
      super().__init__(threshold=threshold)
  ```

  -- forwards a number on a bare construction, so the marker would read as set and
  the field would adopt `1.0`, silently zeroing every imperfect score under
  `clip_under_threshold`. That is the outcome this change exists to prevent, and it
  would have landed on exactly the population that cannot have migrated yet. For
  such a subclass stickler falls back to comparing against the declared default,
  which carries the old flaw (a threshold equal to that default reads as unset) but
  changes nothing for them, and warns with the two-line migration. The comparator
  docs and `Custom_Comparator_Demo.ipynb` now teach `Optional[float] = None` plus
  `DEFAULT_THRESHOLD`.

  Telling the two apart required a change to `BaseComparator`, because it could
  not be done anywhere downstream. `threshold` on every comparator now defaults
  to `None`, meaning "use my `DEFAULT_THRESHOLD`", and `BaseComparator.__init__`
  records `threshold_was_set`. Previously each comparator resolved its own
  default before calling `super().__init__`, so `DateComparator()` and
  `DateComparator(threshold=1.0)` both arrived holding `1.0` and were
  indistinguishable. `.threshold` still reads back the same number it always
  did; what changes is that the signature default is `None` rather than a
  literal, and a comparator that forwards `**kwargs` to `super().__init__` now
  propagates the caller's threshold correctly.

  **What moves:**

  - Any field that named a comparator threshold and no field threshold. Its
    verdict threshold changes from `0.5` to that value, so a score between the
    two flips from true positive to false discovery.
  - **Scores move too, not just verdicts.** `clip_under_threshold` defaults to
    `True`, so an adopted threshold also zeroes a below-threshold field score.
    `ComparableField(comparator=LevenshteinComparator(threshold=0.95))` on
    `"abcdefghij"` against `"abcdefghiX"` reports `field_scores` of `0.0` and an
    `overall_score` of `0.0`, where both were `0.9` before. Aggregate metrics
    move with them.
  - `to_json_schema()` no longer emits `x-aws-stickler-threshold` for a
    `List[StructuredModel]` field. `to_stickler_config()` still does; that is
    inert only because `field_converter` forces `threshold=None` for the type, and
    is left standing rather than changed in a PR about thresholds. It was never read there (Hungarian matching
    uses the element class's `match_threshold`, which the exported `items`
    schema already carries), and re-importing it now raises, so a model exported
    before this change round-trips where it previously could not.

  - **`List[StructuredModel]` now refuses a field threshold at every value.**
    `__init_subclass__` has always refused one, but detected it by comparing
    against the literal `0.5`, so `ComparableField(threshold=0.5)` on such a field
    was accepted while `threshold=0.9` raised -- legal at exactly one value. It now
    reads the explicitness marker and refuses both. The remediation advice is
    unchanged: set `match_threshold` on the element class.
  - A JSON Schema that names `x-aws-stickler-threshold` on an array-of-model
    property has it **ignored** rather than forwarded. Every `to_json_schema()` on
    a released version emitted that key, so forwarding it made the explicitness
    marker refuse the class and no previously exported schema containing a list of
    models could be read back. Ignored rather than raised because refusing would
    break persisted artifacts to flag a key whose only cost is being ignored.

    A warning is emitted only where the author can act on it. `0.5` is the only
    value a released export could write there, since a named threshold on that
    shape is refused at class definition, so a value equal to it carries no
    authorial intent and passes silently -- warning on it would fire on every
    artifact this change exists to rescue. Any other value is the author's, and
    warns. The message names `x-aws-stickler-match-threshold` inside `items` as the
    key to write, but not the discarded number as its value: the element class's
    gate is a different number, and echoing the ignored one would have a reader
    overwrite a working configuration.

  - A threshold set on the **comparator** of a `List[StructuredModel]` field is
    now **reported** rather than swallowed. Adopting comparator thresholds makes
    the value reachable on a shape that cannot use it: it resolves, is never read
    (Hungarian matching pairs items with the element class's `match_threshold`),
    and said nothing, while the identical number written as `threshold=` raises
    with remediation. Warned rather than raised because a comparator instance can
    be bound to several fields, so refusing the class would reject a construction
    that is legitimate wherever else it appears; a field-level `threshold=` cannot
    be shared that way, which is why that one stays an error.

  Unchanged: `threshold=0.0` remains a value rather than an omission, and a bare
  comparator with no threshold named.

  **`clip_under_threshold` now works on a list field, and that moves two scores.**
  The flag was documented as applying to every field and was silently inert on
  every list: `PrimitiveListComparator` sets `threshold_applied_score =
  raw_similarity` under a comment saying lists never clip, but `raw_similarity`
  arrives from `ComparisonHelper.unordered_list_metrics`, which had already zeroed
  each sub-threshold pair before averaging, regardless of the field's setting. So
  the line preserving partial credit was preserving a score already thrown away,
  and a list field could not opt out while a scalar field could:

  ```
  raw 0.5625, threshold 0.9, clip_under_threshold=False
    scalar field   0.5625
    list field     0.0000    <- opted out, still clipped
  ```

  It is now applied per ELEMENT, so the flag means one thing on a scalar and on a
  list. The default is `True`, so any list that did not ask to keep partial credit
  is byte-identical to before. Classification is deliberately untouched: a
  sub-threshold pair is still one `fd`, so no confusion-matrix count moves.

  **Scores move for list-of-mapping fields, including ones that configure nothing.**
  A `List[Dict[...]]` / `List[Mapping[...]]` field resolves
  `clip_under_threshold=False` because a mapping is a container, so it was asking
  to keep partial credit all along and the list path was discarding it. With one of
  two values wrong, `{"a": "Acme Corporation"}` against `{"a": "Acme Corp"}`:

  ```
                                          d: Dict    ld: List[Dict]
  dev, bare annotation                    0.5625     0.0
  dev, ComparableField(threshold=0.9)     0.5625     0.0
  now, both spellings                     0.5625     0.5625
  ```

  Expect list-of-mapping field scores to RISE where an element is partly correct,
  whether or not the model configures anything. The singular form was always the
  correct one and the list form now agrees with it.

  Note both `dev` rows: the `Dict` / `List[Dict]` split is **pre-existing `dev`
  behaviour**, in a bare annotation and in an explicit field threshold alike. This
  change did not introduce it. Honouring comparator thresholds is what made it
  reachable from a third spelling, which is how it was found.

  Also moving, and unrelated to comparator thresholds: any list field that
  **explicitly declared `clip_under_threshold=False`** now gets what it asked for,
  so a `List[str]` with a sub-threshold element scores its partial similarity
  instead of `0.0`. Disclosed here because nothing else would have.

  Two limits worth stating rather than discovering. `List[StructuredModel]` still
  ignores the flag, because its pairs are scored by each item's own `compare_with`
  before they reach the mean, so clipping has already happened per item and the
  field-level flag has nothing left to apply. And `raw_similarity_score` on a list
  node is not raw: it is the clipped mean, which contradicts the name and
  `compare_field_raw()`. Both, and the doc inconsistency behind them, are tracked
  in [#330](https://github.com/awslabs/stickler/issues/330).

  Also records a `_threshold_explicit` marker alongside the existing
  `_comparator_explicit` and `_clip_explicit` ones. Its only reader today is the
  `List[StructuredModel]` guard in `StructuredModel.__init_subclass__`, which
  refuses a threshold on a list-of-model field and used to detect one by
  comparing the resolved value against the literal `0.5`. That proxy would now
  reject `ComparableField(comparator=Lev(threshold=0.9))` on such a field,
  blaming a `threshold` parameter absent from the call site. Wiring the marker
  into `explain()` provenance is left to
  [#210](https://github.com/awslabs/stickler/issues/210)
  ([#246](https://github.com/awslabs/stickler/issues/246)).

- `explain()` no longer reports `source: name-token` for a field whose name-token
  rule was **refused**. A rule that matched but could not be applied -- a
  `DateComparator` rule on a `str` field named `issued_date` -- left the type
  default in place, so `type` is what produced the comparator. Naming the token
  told a reader the name had been honoured in exactly the case where it was not,
  on the one signal `explain()` exists to give. The refusal is still in `why`, now
  prefixed `name-token-unused:` rather than `name-token:` so the two outcomes are
  distinguishable ([#239](https://github.com/awslabs/stickler/issues/239)).

- The JSON Schema defaults table in the dynamic-models guide is corrected. It
  published `boolean` as `ExactComparator @ 1.0`; the measured value is `0.5`. It
  also omitted rows that exist: `format: date`, `format: date-time`,
  `format: time`, `format: uri`, `format: uuid`, `enum`, `const` and an `object`
  with no `properties`, all at `1.0`, plus primitive arrays, which take the
  element's row.

  A note is ADDED beside it saying which `format` values are special-cased and
  which are not, because the table alone invited the reader to assume every
  `format` falls to the `string` row, and three of them do not. A `format` is
  special-cased exactly when the schema parser maps it to a distinct Python type.
  Five do: `date` and `date-time` get `DateComparator @ 0.95`, while `time`, `uri`
  and `uuid` get the no-row fallback of `ExactComparator @ 1.0` rather than
  `LevenshteinComparator @ 0.5`. `email`, `ipv4` and `hostname` are parsed as plain
  `str` and do fall to the `string` row. Measured for all eight.
- **Breaking:** `x-aws-stickler-threshold` is no longer dropped on an object-typed
  property, so a schema that declared one now scores differently.
  `from_json_schema` read `x-aws-stickler-weight` and
  `x-aws-stickler-clip-under-threshold` from such a node's extensions but used a
  hardcoded literal for the threshold, so one node honoured two of the field-level
  keys it was given and discarded this one, with no error and no warning:

  ```
  declared threshold=0.88  ->  0.7    (the default)
  declared weight=3.0      ->  3.0    (honoured)
  ```

  Measured on a four-leaf child with one leaf wrong, the schema declaring
  `x-aws-stickler-threshold: 0.88` and nothing else:

  ```
             resolved threshold    field score
  dev                      0.70           0.75
  here                     0.88           0.00
  ```

  The drop needs no `clip_under_threshold` declaration to appear: the importer
  defaults that key to `true` in every position, so a subtree mean below the
  declared threshold is zeroed. Marked breaking on the same grounds as the
  comparator-threshold entry above, which moves scores through the same knob.

  `x-aws-stickler-comparator` on that same node is still discarded, and that is
  NOT fixed here. It is parsed and validated -- a bogus name still raises -- and
  then dropped without being stored or exported, because the object branch passes a
  fixed `comparator_name` rather than the node's extensions. It is score-inert for
  a nested model, which is scored by recursion rather than by the field's
  comparator, which is why it is recorded rather than carried:
  `x-aws-stickler-comparator: ExactComparator` on an object property resolves to
  `LevenshteinComparator` on `dev` and here alike. Tracked separately.

  The key is not inert in that position, which is why it is carried rather than
  refused the way [#312](https://github.com/awslabs/stickler/issues/312) refuses a
  genuinely misplaced key. A nested-model field's threshold gates the subtree mean,
  measured on a two-leaf child scoring `0.5`: at `0.6` with clipping on the field
  reports `0.0`, at `0.0` it keeps the `0.5`. It worked when set through a
  `StructuredModel` class and not when set in a schema, so the two configuration
  paths disagreed about what is configurable.

  Scores move only where the key was DECLARED. A schema that declared nothing is
  unaffected end to end: `to_json_schema()` writes `0.7` on a nested object
  property, and re-importing that export resolves `0.7` and scores identically on
  `dev` and here, so the export/import cycle moves nothing by itself. A round-trip
  of a DECLARED value now preserves it (`0.88` in, `0.88` out) where it previously
  came back as `0.7`.

  **Known gap: the key is still dropped when the object lives in `$defs`.** The
  same child node reached through `{"$ref": "#/$defs/R"}` resolves `0.7`, with no
  warning, while the inline spelling now resolves `0.88`. A misspelling is not
  caught there either, where inline it raises:

  ```
  child node inline          ->  0.88
  same node via $defs        ->  0.70   (silently)
  typo inline                ->  ValueError, "Did you mean ...?"
  typo inside $defs          ->  accepted silently
  ```

  Both halves are pre-existing on `dev` -- the extension walk does not descend into
  `$defs` -- but `$ref` is how a generated schema expresses a reusable nested
  object, so this release makes the loss score-relevant for the one key it ships.
  Fixing it means deciding whether an extension on a `$defs` node belongs to the
  definition or to each referencing site, which is a schema-semantics question
  rather than a threshold one. Declared and pinned by a test rather than guessed at.

  The same key one position over, on an array-of-MODELS property -- an array whose
  `items` declare `properties` -- is **ignored**. It genuinely has no effect there
  -- array pairing is gated by the element class's `match_threshold` -- and every
  `to_json_schema()` on a released version emitted it, so refusing it would stop
  previously exported schemas from importing in order to flag a key whose only cost
  is being ignored.

  "Models", not "objects": an array of free-form `{"type": "object"}` items becomes
  `List[dict]`, which READS the declared threshold and warns about nothing. Only
  the declared-`properties` spelling ignores it.

  A warning is emitted only where the author can act on it. Every released
  `to_json_schema()` wrote `0.5` there and could write nothing else, since a named
  threshold on a `List[StructuredModel]` field is refused at class definition, so a
  value equal to `0.5` carries no intent and passes silently. This release stops
  emitting the key on that shape altogether, so only legacy artifacts reach the
  sentinel. Any other value is the author's, and warns:

  ```
  'x-aws-stickler-threshold': 0.88 has no effect on array property 'f' and is
  ignored. Pairing of array elements is gated by the element class's own
  'x-aws-stickler-match-threshold', declared inside that property's 'items'; set it
  there if that is what you meant.
  ```

  The message names the key to write but not the discarded value as its value: the
  element class's gate is a different number, so echoing `0.88` there would tell a
  reader to overwrite a working configuration with the value being thrown
  away ([#317](https://github.com/awslabs/stickler/issues/317)).
- A nested plain pydantic `BaseModel` field no longer scores `0.0` against an
  identical object, and is now judged as an object rather than as its rendered
  string. `ComparisonDispatcher` routed on `isinstance(value, StructuredModel)`,
  and a plain `BaseModel` is not one, so a nested one fell to the
  mismatched-types branch: two equal objects were reported as `overall_score 0.0`
  with `fd=1`, a perfect match that is also a failure. That is the contradiction
  [#287](https://github.com/awslabs/stickler/issues/287) removed elsewhere.

  The asymmetry is what identified it as a defect rather than an unsupported
  shape, since the list form of the same type was already correct:

  ```
  Optional[Plain]        identical -> 0.0   and fd=1
  Optional[List[Plain]]  identical -> 1.0
  ```

  because the list branch already sent any non-`StructuredModel` element to the
  primitive list comparator.

  **A plain `BaseModel` field now gets the same configuration a `Dict[...]` field
  gets**: `ANLSStarComparator` at object grade and `clip_under_threshold=False`.
  Routing it to the dict code path without also adopting the dict configuration
  was not enough. The field kept the primitive default, Levenshtein at 0.5, which
  is edit distance over `str(model)` -- and because the field names are identical
  on both sides, that put a floor under every score:

  ```
  LineItem(quantity=2, unit_price=10.5, currency='USD')
    vs LineItem(quantity=9, unit_price=99.9, currency='EUR')
                                     before  0.8293  tp=1   <- every value wrong
                                      after  0.0000  fd=1
  half of the values wrong             before  0.9268  tp=1
                                      after  0.6667  fd=1
  identical                            before  1.0000  tp=1
                                      after  1.0000  tp=1
  ```

  The same keying applies to `List[plain BaseModel]`, so the singular and list
  forms read one configuration rather than two. Declaring a comparator on the
  field overrides the default, exactly as it does for a `dict`.

  A `pydantic.RootModel` field is included, because it is a plain `BaseModel` by
  every test that matters here. That is the same fix rather than a separate
  behaviour change: `dev` scored an IDENTICAL `Money(root=5)` pair `0.0` with
  `fd=1`, the #318 symptom exactly, and it now scores `1.0` with `tp=1`.

  The THRESHOLD is unchanged and follows the same rule a `dict` field has always
  followed: a bare annotation gets the class's `match_threshold` (`0.7` by
  default), while writing `ComparableField(...)` with no `threshold=` gets that
  function's own default of `0.5`. One annotation, two thresholds, according to
  whether a `ComparableField` is present -- inherited from the dict case rather
  than introduced here, which is why it is stated rather than fixed. It matters
  when reading the table above: `0.6667` is a false discovery at `0.7` and a true
  positive at `0.5`.

  `Annotated` is stripped before any of this is decided. Pydantic removes
  `Annotated` when it wraps a whole annotation but leaves it on a union arm, so
  `Annotated[List[LineItem], Field(description=...)] | None` -- the shape any
  documented optional field has -- is stored as
  `Optional[Annotated[List[LineItem], FieldInfo]]`, whose origin is `Annotated`
  rather than `list`. Every object-grade predicate read that as "not an object",
  the field kept the scalar default, and because the element comparator is still
  wrapped by the class gate, the refusal below turned two IDENTICAL elements into
  two false discoveries: `1.0`/`tp=2` on `dev` against `0.0`/`fd=2`. The singular
  `Optional[Annotated[Plain, Field(...)]]` was wrong on `dev` too and is fixed
  with it. `_annotation_is_list` already documented this trap for list null
  semantics; `ConfigurationHelper.strip_annotation_wrappers` applies it to the
  four object-grade predicates.

  **Breaking: two plain `BaseModel` objects of different classes are a false
  discovery**, whatever their field names and values. `Cat(name="rex")` against
  `Dog(name="rex")` scores `0.0` with `fd=1`, not `1.0`; so does `Base(a="x")`
  against `Sub(a="x")`.

  The RULE is not limited to plain models: two objects of different classes are a
  false discovery, and that is now written down in
  [Classification Logic](https://awslabs.github.io/stickler/Advanced/classification-logic/#objects-of-different-classes),
  where it had never been stated. This release enforces it for a plain
  `BaseModel` and for the elements of a list of them. It is NOT yet enforced for
  two `StructuredModel` classes, which are still scored field by field and can
  report a true positive:

  ```
  Pet(name="rex") vs Cat(name="rex")     plain BaseModel    0.0   fd=1
                                         StructuredModel    1.0   tp=1
  ```

  That second row is the pre-existing behaviour on `dev` rather than a deliberate
  exception, and it is the larger half, since `StructuredModel` is the documented
  way to declare a nested object. It is called out in the docs and tracked in
  [#327](https://github.com/awslabs/stickler/issues/327), left to its own change
  because closing it touches `ComparisonDispatcher` CASE 3 and the
  `List[StructuredModel]` Hungarian pairing that every existing user depends on.

  The class is part of a value's identity. A correctly
  annotated field never reaches this, because pydantic refuses a `Dog` for an
  `Optional[Cat]` field at construction; it applies where the annotation
  permitted both (`Union[Cat, Dog]`, `Any`, `object`) or where a subclass arrived
  for its base, which `Optional[Base]` accepts. Stickler warns once per field
  rather than raising, on the same reasoning as `can_score_object`: which class
  arrives is prediction data, so raising would end a corpus run on document N
  after succeeding on N-1.

  **A `StructuredModel` against a plain `BaseModel` is a mismatch too.** The two
  are different classes and one is not even the same kind of model, so it scores
  `0.0` with `fd=1`, which is what `dev` reported. An intermediate revision of
  this change waved that pair through, on the reasoning that a pair involving a
  `StructuredModel` is left to the caller's own type dispatch -- but the caller is
  `ComparisonDispatcher` CASE 5, and it has no further dispatch for the pair,
  because CASE 3 requires *both* sides to be a `StructuredModel`. So the pair was
  scored as one object and reported `1.0` and a true positive, with no warning,
  and the shape was reachable by following the advice the refusal warning gives.
  Two `StructuredModel` instances of the same class are unaffected: CASE 3 takes
  them first and they keep their per-field breakdown.

  **Both rules are composed in one place**,
  `ConfigurationHelper.can_compare_object_pair`: the two values must describe the
  same shape, and the field's comparator must be able to score an object at all.
  Five readers ask the question -- `ComparisonDispatcher` CASE 4 and CASE 5,
  `StructuredModel.compare_field_raw`, `ComparisonHelper.compare_field_raw`, and a
  list element arriving through the Hungarian cost matrix -- and each rule was
  added to the dispatcher first and to `compare_field_raw` second. Both times the
  gap produced the same defect: `compare()` returned `1.0` for `Cat`/`Dog` and
  `0.4167` for `Base`/`Sub`, then `1.0` for two *identical* models on an `Any`
  field and `0.7857` for a wholly wrong pair, where `compare_with()` returned
  `0.0` and `fd=1` every time. A plain model against a bare `dict` of the same
  content was the third instance, scoring `1.0` where `compare_with()` reports a
  type mismatch, and it raised `TypeError` on `dev`. That breaks the invariant
  [#233](https://github.com/awslabs/stickler/issues/233) states, and it is not
  merely a reporting difference: `compare()` is what the Hungarian cost matrix
  reads, so a list paired those items at zero cost and then called the field a
  mismatch. Composing the rules rather than spelling either at a call site is
  what makes that class of drift unspellable.

  In a list, a wrong-class element is **one** false discovery. It still pairs, and
  scores `0.0`:

  ```
  pets: Optional[List[Union[Cat, Dog]]] = ComparableField(comparator=ANLSStarComparator())

  [Cat(a), Cat(b)]  vs  [Cat(a), Dog(b)]    before  1.0000  tp=2
                                             after  0.5000  tp=1 fd=1
  ```

  The comparator is declared in that example on purpose. `Union[Cat, Dog]` names
  no single model type, so with no comparator declared the field also trips the
  refusal below and the whole list reads `0.0` with `fd=2`: both elements refused,
  not one class mismatch. Declaring it is what isolates the class rule.

  A `StructuredModel` element is NOT refused by the comparator rule, only by the
  class rule. The element gate wraps the whole list's comparator as soon as one
  element anywhere in either list is a plain model, so reading the refusal as
  "any pydantic model" made `[Cat(plain), Note(StructuredModel), Note(...)]`
  against an identical copy score `0.0` with `fd=3`, where `dev` scored `1.0` with
  `tp=3`. A `StructuredModel` is scored by recursion, so the field's comparator is
  not what judges it; the plain `Cat` is still refused, giving `tp=2 fd=1`.

  Whether a refused element should be allowed to pair at all, or should instead be
  `fn` plus `fa`, is tracked in
  [#321](https://github.com/awslabs/stickler/issues/321).

  **The annotation has to name the model.** The object-grade configuration is
  keyed on the annotation, so a field declaring no model type -- `Any`, `object`,
  a multi-arm `Union`, `List[Any]` -- keeps the scalar default and is now
  **refused**: `0.0`, `fd=1`, and a warning naming both remedies. This is the
  treatment a mapping in the same position has always had: `dev` scores two
  IDENTICAL dicts in an `Any` field `0.0` with `fd=1`, and a plain model in that
  position now does the same.

  The two shapes agree for a SINGULAR undeclared annotation. They do not agree
  inside `List[Any]`, where a dict element is not refused at all -- it scores
  `1.0` identical, and a wholly wrong pair scores whatever the scalar default
  makes of the rendered dict, byte for byte the same number `dev` produces --
  while a plain-model element is refused. That asymmetry is a pre-existing gap in
  the mapping side rather than something this change introduces, and it is stated
  here because an earlier draft of this entry claimed the two shapes agree "in
  every case measured", which is not true of that one.

  **The element gate judges a PAIR, not a list.** `_ClassGatedComparator` wraps
  the whole list's comparator as soon as one element anywhere in either list is a
  plain model, and it used to then apply both rules to every pair the cost matrix
  evaluated. That made an element's score depend on what ELSE the list held:

  ```
  f: Optional[List[Any]]                        dev    list-wide    now
  [{'a':1},{'b':2},{'c':3}]                     1.0    1.0          1.0
  [{'a':1},{'b':2},{'c':3}, Plain('p')]         1.0    0.0          0.75
  ['x','y','z', Plain('p')]                     1.0    0.75         0.75
  [NoteSM]        vs [Note2SM]                  1.0    1.0          1.0
  [Plain, NoteSM] vs [Plain, Note2SM]           1.0    0.5          1.0
  ```

  The dict row zeroed three elements that score `1.0` on their own, in the same
  list, on `dev`, and on this branch the moment the plain model is removed -- and
  drew a "holds a mapping" warning on a field whose annotation says nothing about
  mappings. The last row is worse than wrong-looking: it enforced the cross-class
  rule that #327 is deliberately holding open, so a user got the #327 answer or
  the documented one according to whether an unrelated plain model shared the
  list. Both rules now apply to a pair with a plain model on at least one side,
  which is the population the wrapper is installed for. `or`, not `and`: a plain
  model against a `StructuredModel` stays the mismatch it is on `dev`.

  **The gate no longer warns about pairs the matcher discarded.** It is asked once
  per cell of the cost matrix and one cell per row survives, so warning from
  inside the cost function announced an outcome that did not happen -- an
  identical `[Plain('aaa'), Note('bbb')]` pair scored `1.0` with `tp=2` and still
  reported that a `Plain` had been compared against a `Note`. Because `warn_once`
  spends one message per field for the life of the process, that discarded cell
  then silenced the genuine wrong-class prediction later in the same corpus. The
  gate takes a `warn` flag, probing is silent, and the warnings are replayed on
  the pairs the matcher selected.

  **Known gap: a refused list element is counted but not reported.** There is a
  sixth reader of the pair question and it is the one that cannot consult the
  gate. The confusion-matrix counts come through the wrapped comparator; the
  item-level report comes through `ComparisonHelperBase.get_optimal_assignments`,
  which runs its own `HungarianHelper.get_complete_matching_info(gt_list,
  pred_list)` with no comparator argument at all. It therefore scores a refused
  pair as a match and emits nothing, so the counts and the report disagree:

  ```
  f: Optional[List[Any]] = ComparableField(comparator=ANLSStarComparator())
  [Plain(sku='a')]  vs  [Cat(sku='a')]

                        dev            here
  field_scores          {'f': 1.0}     {'f': 0.0}
  f counts              tp=1 fd=0      tp=0 fd=1
  non_matches           []             []          <- an fd with no record
  ```

  An ordinary below-threshold element IS documented, so the omission is specific
  to a refusal, and a user has no way to find out why the field lost a point.
  Widening the `isinstance(gt_list[0], StructuredModel)` guard that skips
  item-level collection for plain-model lists is not sufficient -- verified -- and
  the actual fix is to thread the field's comparator into
  `get_optimal_assignments`, a shared template-method base with two subclasses and
  two collectors whose `non_matches` output would change for every list of plain
  models. That is a reporting change with its own blast radius, so it is declared
  and tracked in [#332](https://github.com/awslabs/stickler/issues/332) rather
  than smuggled in here. Tests pin the disagreement so it cannot widen unnoticed,
  including one asserting an ordinary below-threshold element IS still reported,
  so the gap cannot read as larger than it is.

  Refusing is deliberate rather than conservative. The scalar default is edit
  distance over the rendered form, and because the field names are identical on
  both sides it cannot score low: the `LineItem` pair above scored `0.8293`,
  which clears the default threshold, so every value being wrong was reported as
  a true positive. A refusal that names the remedy beats a number that confident
  and that wrong. `ConfigurationHelper.can_score_mapping` has been folded into
  `can_score_object`, which takes the shape as an argument, so the mapping and
  model cases cannot drift.

  An explicit `clip_under_threshold=True` on such a field is honoured. The
  object-grade default turns clipping off, because a container keeps its partial
  score, but only as a DEFAULT: the substitution used to overwrite the setting
  outright. The class-definition-time pass already gated the same amendment on
  `_clip_explicit`, so a `dict` field carrying an explicit `True` was never
  clobbered while a plain-model field was -- the same declared setting honoured on
  one shape and dropped on the other, which is the divergence this entry exists to
  remove. Both now read the one answer `ConfigurationHelper.object_grade_clip`
  gives. Measured on a half-right nested model at threshold `0.9`: `0.0` with the
  setting honoured, against `0.5` when it was discarded.

  **The exported schema now reports the configuration the engine runs.** Four
  annotations are scored as one object -- a mapping, a plain `BaseModel`, and a
  list of either -- and only the singular mapping had its comparator substituted at
  class-definition time, where `json_schema_extra` can see it. The other three
  were substituted at read time alone, so `to_json_schema()` advertised
  `LevenshteinComparator` with clipping on for fields the engine scored with ANLS*
  and clipping off:

  ```
                            engine                    to_json_schema()
  item   Optional[LineItem]        ANLS*  clip=False   Levenshtein  clip=True
  items  Optional[List[LineItem]]  ANLS*  clip=False   Levenshtein  clip=True
  metas  Optional[List[Dict]]      ANLS*  clip=False   Levenshtein  clip=True
  meta   Optional[Dict]            ANLS*  clip=False   ANLS*        clip=False
  ```

  All four now take the class-definition-time path, so every reader of a field's
  configuration -- the exported schema, `explain()`, the HTML reports and the
  engine -- gives one answer. The two plain-model rows were introduced by this
  change; the `List[Dict[...]]` row is a pre-existing divergence on `dev` that is
  fixed here rather than left in place, which means **the schema exported for a
  `List[Dict[...]]` field carrying a `ComparableField` changes**, from
  `x-aws-stickler-comparator: LevenshteinComparator` with
  `x-aws-stickler-clip-under-threshold: true` to `ANLSStarComparator` and `false`.
  Scoring is unchanged; the export now matches it. An explicit `comparator=` or
  `clip_under_threshold=` is still never overridden.

  One shape is still exported wrongly, and it is the pre-existing cost of deciding
  at class-definition time: a FORWARD-REFERENCED annotation is a `ForwardRef` while
  the class is being built, so the field's metadata is never amended, and after
  pydantic resolves it the engine scores with ANLS* while `to_json_schema()` still
  reports the scalar default. `dev` behaves identically for a forward-referenced
  mapping, so this is not new; what is new is that all four object-grade shapes
  share it, instead of three of them also disagreeing in the ordinary resolved
  case. Scoring is correct either way, via the read-time fallback in
  `get_comparison_info`, and a test pins the divergence so it cannot widen
  unnoticed. Fixing it means re-running the pass after `model_rebuild()`, which
  requires compensating pydantic's private `_parent_namespace_depth` for the extra
  stack frame or LOCAL forward references stop resolving at all -- verified, so it
  is left for its own change rather than smuggled in here.

  **Performance: faster than `dev`, not slower.** `get_comparison_info` runs at
  least once per field per pairwise comparison -- a 60x60 Hungarian cost matrix
  over 20-field objects is well over 100,000 calls -- and the annotation predicates
  that pick the object-grade path destructure the annotation on every one. The
  classification is therefore memoised per (class, field) in `cls.__dict__`. Two
  benchmarks, best of three, measured on this branch against `dev` at `1c4b28f`:

  ```
                                                    dev      here
  60x60 list of 20-field objects, compare_with     0.840s    0.519s   38% faster
  4000 x compare() over 20 scalar fields           1.385s    1.010s   27% faster
  ```

  The second benchmark is the one to watch, because
  `ComparisonHelper.compare_field_raw` now consults the object-pair gate for every
  non-list pair, and that function's own comment records a 23% regression from
  adding work there. Measured against the same branch with only the gate change
  reverted, it costs `1.005s -> 1.010s`, i.e. nothing.

  Only the annotation is cached; the comparator, threshold and weight are not,
  because `match_threshold` is a plain class attribute a caller can reassign and
  `evaluate(match_threshold=...)` overrides it per call. Each entry also remembers
  the annotation it was computed from, because an annotation is NOT fixed for the
  life of a class: a forward reference stays a `ForwardRef` until pydantic
  resolves it on `model_rebuild()`. Caching by field name alone made the answer
  depend on call order -- anything that read the configuration first, and both
  `explain()` and `to_json_schema()` do, froze the unresolved answer, so two
  structurally identical models scored `1.0`/`tp=1` or `0.0`/`fd=1` according to
  what had touched the class.

  A nested `StructuredModel` is unaffected and keeps its per-field detail; the new
  branch sits after that one, which matters because `StructuredModel` subclasses
  `BaseModel`. A plain `BaseModel` still reports no per-field breakdown, because
  it carries no per-field comparison configuration; declaring it as a
  `StructuredModel` is how to get that, and `stickler.evaluate()` does exactly
  that for you -- it wraps the plain model in a generated `StructuredModel` with
  inferred comparators, so `confusion_matrix["fields"]["address"]["fields"]["city"]`
  is populated on the zero-config path with nothing declared.

  Two of the three limitations recorded under
  [#320](https://github.com/awslabs/stickler/issues/320) are resolved by moving
  off the rendered string: a custom `__str__` and a `repr=False` field no longer
  hide data from scoring, and dict key ordering inside a plain model no longer
  drops the score below `1.0`. One remains, and it is not specific to this change:
  `pydantic_core.to_jsonable_python` masks a `SecretStr` to a constant, so any two
  differing secrets compare equal at `1.0`. A bare `Dict[str, SecretStr]` field
  already behaved that way on `dev`; this extends the reach of that behaviour to
  plain-model fields rather than introducing it
  ([#318](https://github.com/awslabs/stickler/issues/318)).

- **Breaking:** `HungarianMatcher.calculate_metrics` no longer reports a paired
  item as missing. It derived `fn` and `fp` as `len(list) - tp`, so a pair the
  algorithm produced, and that the method returns inside `matched_pairs`, was
  also counted as a false negative when its score fell below `match_threshold`.
  The same pair was reported as matched and as missing at once, which fixes
  [#231](https://github.com/awslabs/stickler/issues/231).

  The assignment now decides what is paired and the threshold only splits the
  paired items into `tp` and `fd`. Two keys join the returned dict: `fd` counts
  pairs below the threshold and `fa` counts predictions with no partner. `fn`
  keeps its name and counts only ground truth items with no partner.

  **What moves:** `fn` is lower by `fd` for any input with a pair below the
  threshold. If you read `fn` from this method directly, the old value is
  `fn + fd`:

  ```python
  metrics = matcher.calculate_metrics(gt, pred)
  old_fn = metrics["fn"] + metrics["fd"]
  ```

  **What does not move:** `fp` is still the rollup `fd + fa`, which still equals
  the number of predictions that are not true positives, and `precision`,
  `recall`, `f1` and `matched_pairs` are unchanged for every input. No evaluator
  score changes either, because both internal callers
  (`HungarianHelper.get_complete_matching_info` and
  `ComparisonHelper.compare_unordered_lists`) read only `matched_pairs` and
  classify the scores themselves. Both are on the traditional path; ANLS Star
  matches lists with its own `munkres` call in
  `structured_object_evaluator/trees/list_tree.py` and is
  untouched. The counts now agree with what
  `ComparisonHelper.unordered_list_metrics` already produced and with the rule
  that [Hungarian Matching](https://awslabs.github.io/stickler/Advanced/hungarian-matching/)
  documents.

- The worked list example in
  [Classification Logic](https://awslabs.github.io/stickler/Advanced/classification-logic/)
  reported `TP=2, FA=2, FN=1, FD=0` for a three item ground truth against a four
  item prediction. The assignment pairs three of them, so the correct counts are
  `TP=2, FD=1, FA=1, FN=0`. The `FP` total was right, which is why the error went
  unnoticed.

- The comparator gate for objects (`ConfigurationHelper.can_score_object`, which
  arrived in this same unreleased block as `can_score_mapping` and was widened to
  cover plain models) is a denylist, not an allowlist. It gated on a new
  `handles_mappings` attribute, which no comparator outside this repo could carry,
  so a user who wrote a mapping comparator and asked for it by name had their
  score silently replaced with `0.0`. An explicit `comparator=` is consent by
  definition. `LevenshteinComparator` (raises on a dict),
  `FuzzyComparator` (scores a changed value `0.944`, above a mere key reordering
  at `0.667`) and `NormalizedComparator` (depends on key order) are refused on
  measured evidence. `handles_mappings` is
  removed entirely rather than documented, since nothing reads it now.

- `List[Dict[...]]` is routed on the explicit path too, keyed on the element type.
  The element kept `LevenshteinComparator`, whose canonical-JSON fallback compared
  edit distance over a serialised blob: one path scored `0.7667` and cleared a
  `0.7` threshold while the zero-config path scored the same annotation `0.0`. Both
  now compute the same raw score.

- Documented that ANLS* compares every leaf as text, and pinned it with tests.
  This is canonical ANLS* and is deliberate: the metric generalises the
  *structure* of a comparison (key alignment, union normalisation, Hungarian
  pairing of list elements), not the leaf metric, which came from scene-text VQA
  where every answer is a string.

  The consequence is stated rather than patched. Incidental character overlap on
  a long numeric or identifier value scores high, and scores above a genuine text
  near-miss: a one-character error in a 22-character account number is `0.9545`
  and a 2x-wrong amount
  `0.8571`, where `"Acme Corporation"` against `"Acme Corp"` is `0.5625`. No
  `leaf_threshold` separates those, so a field whose values matter should be
  declared, where it gets a comparator chosen for its type.

  An earlier revision of this branch made leaves type-aware. That was reverted:
  it amounted to a second inference table contradicting the zero-config one
  (`amount: float` gets `NumericComparator@0.95` with tolerance when declared, and
  would have got exact equality as a dict leaf), which is the divergence
  [#239](https://github.com/awslabs/stickler/issues/239) exists to remove. A
  future `infer_types=True` must delegate to `stickler.auto.inference` instead,
  and needs [#49](https://github.com/awslabs/stickler/issues/49) settled first
  because the two sides of a comparison can disagree about their type.

- The `Mapping` family is routed on the zero-config path. `Mapping[str, str]`,
  `MutableMapping`, `OrderedDict`, `DefaultDict` and `Counter` fell through to
  the exotic branch and were canonicalised to a JSON string, so the auto path
  disagreed with the explicit path about the same annotation, and with the
  CHANGELOG, `auto/README.md` and the comparators guide. Both the wire type and
  the inferred comparator now use `ConfigurationHelper.is_mapping_annotation`.

- The mapping substitution works under `from __future__ import annotations`. It
  read the raw `__annotations__`, which hold the STRING `"Dict[str, Any]"` under
  PEP 563, decided that was not a mapping, and skipped every field. The engine
  still scored with ANLS* via the read-time fallback while `to_json_schema()` and
  `explain()` reported `LevenshteinComparator`, reintroducing exactly the
  schema/engine divergence the substitution exists to prevent. It now runs in
  `__pydantic_init_subclass__` over `model_fields`, whose annotations are already
  resolved. An explicit `clip_under_threshold=True` is honoured again as a result.

- `ExactComparator` and `StructuredModelComparator` can score a mapping, and are
  no longer zeroed for trying. `ExactComparator` now canonicalises a mapping
  first, so identical content scores `1.0` regardless of key order; it previously
  used `str(dict)`, which made key order significant and returned `0.0` or `1.0`
  depending only on how the JSON arrived. `LevenshteinComparator`,
  `FuzzyComparator` and `NormalizedComparator` stay excluded: the first raises
  on a dict, the second scores a changed value (`0.944`) higher than a mere
  reordering (`0.667`), and the third depends on key order. Canonicalization is
  not a general fix for `NormalizedComparator`: with its default whitespace
  and punctuation removal, canonical JSON for `{"a": "bc"}` and `{"ab": "c"}`
  both normalize to `abc`, manufacturing an exact match between different
  mappings.

- The mapping substitution copies the field descriptor instead of mutating it.
  Pydantic does not clone the `json_schema_extra` closure, so one
  `ComparableField(...)` bound to both a `str` field and a `Dict` field had ANLS*
  and `clip=False` written onto the string field, order-dependently on which class
  was defined first.

- A dict field scored `0.0` against an identical copy of itself on the explicit
  path, and its configured comparator was never called.
  `ComparisonDispatcher` handled `str`/`int`/`float`, `list` and
  `StructuredModel` only, so a mapping fell through to the mismatched-types
  branch. A comparator hardcoded to return `1.0` still produced `0.0`
  ([#297](https://github.com/awslabs/stickler/issues/297)).

- A mapping-annotated field with no explicit comparator no longer gets the
  type-blind `LevenshteinComparator`, which rejects mappings outright. The
  substitution happens at class definition, so `to_json_schema()`, `explain()`,
  the HTML reports and the comparison engine all report the same comparator; a
  schema round-trip previously exported `LevenshteinComparator` for a field the
  engine scored with something else, and the reimported model then raised.

- A dict field whose value is a mapping but whose comparator scores scalars
  (reachable through `Any` or `Union[str, Dict[...]]`, where no annotation
  declares the shape) is now counted as a false discovery with a warning naming
  the remedies, instead of raising. Value shape can be data-dependent, so
  raising ended a corpus run on document N after succeeding on N-1.

- A `dict`-typed field is no longer exempt from a `match_threshold` the caller
  or the model class declared; it previously used a hardcoded `0.7` while sibling
  fields honoured the declared value.

- **Breaking:** `all_fields_matched` is no longer returned by `compare_with()`,
  and no longer appears on `confusion_matrix.overall`. It quantified over
  **top-level** fields only and did not recurse, so a nested field "matched" when
  its own subtree mean cleared its own threshold and a failing leaf underneath was
  invisible. Two external reports read it the way its name and the documentation
  implied, as a quantifier over every leaf, and expected opposite behaviours from
  each other, so no single implementation satisfied both
  ([#23](https://github.com/awslabs/stickler/issues/23),
  [#275](https://github.com/awslabs/stickler/issues/275),
  [#287](https://github.com/awslabs/stickler/issues/287)).

  Replacements, all of which already existed: `overall_score` for the scalar
  summary, `EvalResult.matched` for a single object-level verdict, and
  `field_comparisons` for the individual failures. To ask whether anything failed
  at all, both rollup nodes have to be read, because each is blind to the other's
  failures. A list item scoring below `match_threshold` is recorded as one `fd` on
  `confusion_matrix.overall` and is not descended into, so its leaves never appear
  under `confusion_matrix.aggregate`; conversely a value invented where the ground
  truth is null is `fa` at that leaf and rolls into `confusion_matrix.aggregate`,
  while `overall` stays clean because the item still paired:

  ```python
  clean = (
      cm['aggregate']['fp'] + cm['aggregate']['fn'] == 0
      and cm['overall']['fp'] + cm['overall']['fn'] == 0
  )
  ```

  A below-threshold **list item** is a spurious non-match, so not descending into it
  is deliberate: on the list field, `overall` classifies the item pairings, and
  `aggregate` carries leaf detail for the items that were comparable. Read that on
  the list field rather than at the root, whose direct children are the root's own
  fields, so a document with three header fields beside a five-item list reads
  `tp = 8` -- 3 leaves plus 5 pairings, two units in one count. A caller wanting
  leaf detail for a marginal list item lowers `match_threshold` until it qualifies.

  That gating is a property of `List[StructuredModel]` pairing, not of nested
  objects generally, and the pages now say so. `StructuredListComparator` pairs
  items and then accepts or rejects; a single nested `StructuredModel` field goes
  through `FieldComparator`, which has no such stage. So for a nested object field
  the leaves are **always** reported on `aggregate`, and the verdict comes from the
  field's own `threshold` -- `match_threshold` is never consulted, which made the
  published "lower `match_threshold`" remedy a no-op for that shape. Measured on a
  three-leaf nested object with one leaf wrong:

  ```
  field threshold=0.9   overall tp=1 fd=1   aggregate tp=3 fd=1
  field threshold=0.5   overall tp=2 fd=0   aggregate tp=3 fd=1
  match_threshold  0.9 / 0.7 / 0.5 / 0.1 -> identical at every value
  ```

  Also documented: on a list whose items were **all** rejected, `aggregate` stops
  counting leaves. A rejected item is not descended into, so such a node has no
  child fields at all, and `AggregateMetricsCalculator` decides leaf versus parent on
  exactly that -- so the node is treated as a leaf and its `aggregate` is a copy of
  its own `overall`. The unit of the count changes with the data: two rejected items
  of six fields report `aggregate tp=0 fd=2`, two object rows where twelve leaves
  exist. It fires per node, so it can happen for one list while the document is
  plainly not all-rejected, and an `aggregate` count is therefore not a safe
  denominator for a leaf total.

  The unit **cannot be derived from the confusion matrix**, which is why the
  published snippet takes the answer from the model. A list of primitives with one
  element wrong and an object list whose only item was rejected are identical in the
  matrix -- both `fields == {}` with non-zero `aggregate` counts -- and yet the first
  counts element comparisons, which are leaves. Two derived conditions were tried
  and both were wrong, in opposite directions: `overall['tp'] == 0` is also true of a
  primitive field that simply failed, and `'fields' in node and not node['fields']`
  is also true of that primitive list and of a scalar null on both sides. The
  documented form names the `List[StructuredModel]` fields explicitly:

  ```python
  counts_objects = section in OBJECT_LISTS and node['overall']['tp'] == 0
  ```

  See [#288](https://github.com/awslabs/stickler/issues/288) for the naming.

- An unrecognized `x-aws-stickler-*` extension key in a JSON Schema now raises
  instead of being silently dropped. The sharpest shape was a typo beside a
  correctly-spelled sibling, which produced a configuration nobody would choose:

  ```
  x-aws-stickler-comparitor: ExactComparator   (typo, dropped)
  x-aws-stickler-threshold:  1.0               (honoured)
  -> LevenshteinComparator at threshold 1.0
  ```

  A wrong prefix (`x-stickler-*`) is caught too, and the error names the offending
  key, the field, and the closest valid key. Suggestions compare the suffix after
  the prefix rather than the whole key, because every valid key shares
  `x-aws-stickler-` and whole-string similarity returned a confident match for
  anything at all. A key with no plausible correction raises without inventing
  one. Unrelated `x-*` extensions from other tooling are left alone, and
  `x-aws-stickler-aggregate` is still accepted so schemas exported by older
  versions keep importing.

  Raising rather than warning is safe here in a way it is not elsewhere: a schema
  is read deterministically at import, so there is no risk of failing on document
  N of a corpus after succeeding on N-1. The author is present and the mistake is
  in a file they can edit, and the alternative is a model that builds and reports
  a wrong number.

  The check runs over the raw schema, so it reaches every position an extension
  can be written in, not only the ones that produce a field: the root object,
  `items`, and a list-form `["object", "null"]` node were all silently dropping
  keys while the same typo one level down raised.

  Position is part of validity, because the two key sets are not interchangeable.
  `x-aws-stickler-match-threshold` and `-model-name` are read on the root object
  and on any object-typed property, and dropped on a scalar field; the field keys
  are the other way round. Accepting both everywhere let the suggester answer a
  field-position typo of `-match-threshold` with "did you mean
  `x-aws-stickler-match-threshold`", where taking that advice imported cleanly
  and did nothing. A valid key in a position that does not read it now says so
  and names the position it belongs in.

  This also corrects two places that taught the wrong prefix: the
  `structured_object_evaluator/README.md` extension section and
  `examples/scripts/json_schema_demo.py`. Both used `x-stickler-*` and lowercase
  comparator names (`"fuzzy"`, `"exact"`), neither of which works, so the
  README's own example applied none of its settings. It now applies all of them,
  which a test asserts verbatim. Correcting the prefix without correcting the
  values would have turned a double no-op into a hard error for anyone copying
  the page, so both moved together. The README now also separates the field-level
  keys from the object-level ones and gives the real `clip-under-threshold`
  default, which it had recorded as `false` rather than `true`.
  ([#210](https://github.com/awslabs/stickler/issues/210))

- `overall_score` and the confusion matrix no longer disagree about a field that
  is absent on both sides. The two read different scores for the same object
  pair: `overall_score` takes the threshold-corrected score, while object
  classification against `match_threshold` takes the raw pairwise similarity.
  The raw path tested absence with a bare `is None`, so it scored `[]` against
  `None` on a list field, `""` against `None` on a string field, and two empty
  lists against each other all as `0.0` -- while `ComparisonDispatcher` scored
  every one of those as a true negative worth `1.0`.

  The result was a pair reported as `overall_score == 1.0` and `fd == 1` at once:
  a perfect match that is also a false discovery. Two **identical** objects were
  enough to trigger it. Any `List[Model]` whose element model declares an
  optional list or string field reaches this whenever that field is left absent
  on both sides, which for a document-extraction schema is the common case, not
  an edge one -- and the contradiction is invisible unless you read both numbers
  together, so it silently deflated precision on object-level metrics.

  Both readers now define absence the same way the dispatcher does, per field
  kind: `None` and `[]` for a list field, `None`, `""` and `{}` for everything
  else. This is the rule the docs already
  [documented](https://awslabs.github.io/stickler/Advanced/classification-logic/)
  ([#233](https://github.com/awslabs/stickler/issues/233))

- An empty dict is now read as absent, the third case that documented rule
  names. `NullHelper.is_effectively_null_for_primitives` covered `None` and `""`
  but not `{}`, so the #233 contradiction survived for a `Dict` field in the
  opposite direction: two **identical** objects each holding `{}` classified as
  a false discovery instead of a match, and `{}` against `None` recorded an FN
  while `None` against `{}` recorded an FA, where the rule calls for a TN in all
  three.

  A populated dict field was worse than misclassified, it was unscoreable. No
  comparator accepts a dict -- `LevenshteinComparator` raises `TypeError`
  pointing at `StructuredModel` instead -- so `{}` against `{"k": "v"}` fell
  through to the comparator and *raised*, taking out Hungarian matching for any
  `List[Model]` whose element model had a populated dict field. That pair is now
  an ordinary false alarm.

  Two **populated** dicts still reach the comparator and still raise. Giving
  dicts a comparator is a separate change; this one only closes the absence
  cases.

- A field annotated `Optional[Annotated[List[str], ...]]` is now recognized as a
  list field. Pydantic strips `Annotated` when it wraps a whole annotation, so
  `Annotated[Optional[List[str]], ...]` always worked, but it leaves the wrapper
  on a union arm -- and `get_origin` reports `Annotated` there rather than the
  type inside. `Annotated[List[str], ...] | None` normalises to exactly that
  spelling, so both PEP 604 and subscript forms were affected.

  This is the annotation a `Field(description=...)` produces, which makes it
  common in extraction schemas rather than exotic. The cost landed three
  different ways on one field, all silent: `[]` against `[]` recorded **no
  counter at all** and the field vanished from the confusion matrix, `[]`
  against `None` recorded an FN, and `None` against `[]` recorded an FA -- while
  a sibling `Optional[List[str]]` recorded a TN for all three.

  Union arms are unwrapped through a new shared
  `optional_annotation.unwrap_annotated`, alongside the existing helpers for
  destructuring a union, rather than a fourth hand-rolled check. Routing is
  unaffected: `List[Model]` on this spelling already reached
  `StructuredListComparator` through the dispatcher's runtime type check, so
  only the null and empty cases move.

- A field annotated `list`, `list | None`, or `Optional[list]` is now recognized
  as a list field. `_is_list_field` tested `get_origin(...) is list`, which
  matches only a *parameterized* spelling, so the three unparameterized ones
  answered `False` while `List`, `list[str] | None`, and `Optional[List[str]]`
  answered `True`. `list | None` is the incongruous case: it is a PEP 604
  optional list, and `list[str] | None` was already handled.

  An unrecognized spelling skips list null handling and falls into the primitive
  null check, where `[]` is not "effectively null". Such a field scored `1.0`
  when empty on both sides but recorded **no classification evidence at all** --
  no TN, no TP, no row. Because the score was right, the missing count was easy
  to miss; it understated `tn` and every metric derived from it. Comparing a
  six-field model against itself with every field `[]` reported `tn == 3` where
  the docs call for `6`.

  Recognition is now spelling-independent within a union: bare and parameterized
  members answer alike. Only the null and empty cases move -- a populated list
  reached `PrimitiveListComparator` before and still does, and no raw score
  changes.

  One spelling is still not a list field, deliberately: `Any` holding a list.
  Inferring list-ness from a runtime value rather than an annotation is a
  different question from reading a spelling correctly, and every caller here
  has only the annotation.

- Raw object similarity used by Hungarian matching no longer treats a true
  negative as evidence that two objects match. Fields absent on both sides are
  excluded from the weighted-average numerator and denominator. If every field
  is absent, the score is defined as `1.0`, preserving the #233 fix; otherwise,
  empty optional fields can no longer hide a missed value or make an empty
  candidate tie one that extracted real content.

- Threshold-gated recursion now applies consistently to nested metrics,
  `non_matches`, and `field_comparisons` for `List[StructuredModel]`. An
  assigned pair below the element model's `match_threshold` produces one atomic
  FD, while unmatched GT and prediction objects produce one atomic FN and FA.
  None of these objects contributes leaf-level metrics or report entries.
  Lower the element model's `match_threshold` to inspect leaf comparisons for
  weaker pairs.

- The pretty printers accept the `EvalResult` that `stickler.evaluate()` returns,
  and report its failures. They handled the comparison `dict` and nothing else, so
  passing the object the public API actually hands back printed
  `✅ No non-matches found - all fields matched successfully!` over a document with
  a wrong field -- a false success on the most direct path through the library.

  Two halves. `_normalize_results_format` and `_extract_non_matches` now unwrap
  `EvalResult.raw`; and the records themselves are available, which they previously
  were not at any price, because `evaluate()` never asked `compare_with` for them.

  `EvalResult.non_matches` computes them on first access rather than during
  `evaluate()`. Requesting them eagerly costs roughly 2x on a 40-item document
  (~25ms to ~50ms), flat whether one field fails or all of them, and the callers
  who want the records are printing a report rather than scoring a corpus. The
  value is cached, and an `EvalResult` built directly from a raw dict keeps working:
  a carried `non_matches` key is used as-is, and one with neither a key nor a
  comparable pair returns `[]` instead of raising.

  Unrecognized input no longer prints the success message either. It prints
  nothing, which is the honest answer for data the printer could not read.

### Performance

- Restored the fast path in `ComparisonHelper.compare_field_raw`. Reading a
  field's absence rule requires knowing whether the field is a list, and
  `_is_list_field` re-reads `model_fields` and destructures the annotation on
  every call. The bare `is None` check it replaced short-circuited before doing
  any of that, so consulting the annotation unconditionally cost about 23% on a
  60x60 Hungarian cost matrix of 20-field models -- 72,000 calls for one list
  comparison (0.531s to 0.651s; measured best-of-three).

  The lookup is now guarded by a cheap value test that is the union of both
  `NullHelper` rules, so anything either one calls absent still reaches the full
  check and no outcome changes, while the common case of both sides being
  populated skips the annotation entirely (0.537s, within noise of the original).
  A test pins the superset property so adding a case to either rule without
  widening the guard fails loudly rather than silently skipping the check.

### Documentation

- Documented what the two confusion-matrix rollup nodes answer. `overall`
  classifies a node's direct children, so on a list field it reads as a per-item
  verdict (was this pairing genuine or spurious) while at the root it classifies
  the root's own fields; `aggregate` gives leaf detail for the objects that were
  comparable. `match_threshold` is the line between them for a **list item**: an
  item below it is a single FD, a spurious non-match, and is not descended into,
  so a caller wanting leaf detail for a marginal item lowers `match_threshold`
  until the item qualifies as comparable. A single nested `StructuredModel` field
  is not gated this way; its leaves are always reported, and the field's own
  `threshold` decides its verdict.

  Both nodes were previously described only in terms of their own mechanics -- one
  as a classification the node makes directly, the other as a sum of the primitive
  fields beneath it -- which said nothing about which to read for which question,
  or that they diverge on any model with nesting. They coincide whenever every
  child contributes the same number of rows to each: a flat model, a list whose
  items were all rejected, and also a nested object holding exactly one leaf, where
  the object is one row and its leaf is one row. That last case is an accepted,
  expanded subtree, so "they coincide only where there is nothing left to expand"
  is not the rule. One rejected subtree among several usually makes them diverge
  further rather than converge, because `aggregate` then reports a flawless
  precision over the accepted items only.

  Coinciding is not evidence that nothing was hidden, and the pages say so. With
  three header fields beside a two-item list whose items were both rejected, the
  root reads `overall tp=3 fd=2` and `aggregate tp=3 fd=2` -- equal, while 15
  leaves exist in the document and `aggregate` counted 5 rows, because the list
  contributed object rows to both.

  Older sections of the same pages were brought into line, since a page that
  disagrees with itself about this is the defect being fixed. `Calculation Logic`
  and `Key Features` in `aggregate-metrics.md` stated the parent-node rule as an
  unconditional sum of child `aggregate` values, which is the model the new
  warning corrects, and `Field-Level Aggregate Metrics` in
  `understanding-results.md` repeated it 350 lines below the corrected bullet --
  with a worked snippet that ranked sections by `aggregate` error counts, mixing
  leaf rows and object rows in one ranking. That snippet now reports which unit it
  got. The "lower `match_threshold` to get a marginal object's leaves" remedy also
  survived in `threshold-gated-evaluation.md` and in two headings, where
  `test_match_threshold_is_inert_for_this_shape` pins it as a no-op; those now say
  **list item**.

  Both pages carry the same two-stage framing as mean Average Precision, and now
  also name where the analogy stops: a below-threshold bounding box counts as both
  FP and FN so mAP recall falls, while a below-threshold object is `fd` only, so
  `overall` recall reads `1.0` on a document with a spurious pairing unless
  `recall_with_fd=True` is passed.

  Also documents that `EvalResult.precision`, `.recall`, `.f1` and `.accuracy` are
  read from `confusion_matrix.overall.derived` at the **root**, so they inherit the
  root's unit and classify the root's direct children. That is an object rate only
  where the list is the model's sole field; with header fields beside it the same
  numbers are a rate over header leaves and item pairings mixed. On a list-only
  five-item model, `precision` of `1.0` beside an `overall_score` of `0.9667` is two
  correct answers to two different questions rather than a contradiction. The naming
  is under review for 1.0 in
  [#288](https://github.com/awslabs/stickler/issues/288).

## [0.7.0] - 2026-08-18

### Added

- `DateComparator` and `BBoxIoUComparator` are now exported from the top-level
  `stickler` namespace, alongside every other comparator. Both were reachable
  only as `from stickler.comparators import DateComparator`, so the obvious
  import failed with an `ImportError` that gave no hint the name existed one
  level down. Neither had ever been exported from the package root, dating from
  when each was added ([#141](https://github.com/awslabs/stickler/pull/141) and
  [#151](https://github.com/awslabs/stickler/pull/151)).

  Purely additive: both are core and were already imported eagerly by
  `stickler.comparators`, so `import stickler` is unchanged at 523 modules.
  `tests/test_top_level_exports.py` now derives the expected set from
  `stickler.comparators` rather than a hand-maintained list, which is what let
  the gap survive ([#252](https://github.com/awslabs/stickler/issues/252))

- `PhoneComparator`, which compares phone numbers by the number they dial rather
  than as strings. `"206-555-0100"`, `"(206) 555-0100"`, `"+1-206-555-0100"` and
  `"2065550100"` all compare equal; extensions are reconciled
  (`"+1 (206) 555-0100 ext. 89"` matches `"+12065550100x89"`); a one-digit
  difference does not match. Pass `region=` for numbers written without an
  international prefix (default `"US"`).

  Zero-config evaluation routes `phone`-shaped field names here automatically.

  No string comparator can do this. `ExactComparator` scores a reformatted
  number `0.0`, `NumericComparator` strips non-digits and also reports `0.0`,
  and edit distance ranks the cases backwards -- a *different* number
  (`206-555-0101`) scores `0.917` while the same number reformatted scores
  `0.786`, so no threshold separates them.

  When **neither** side is a usable number, the comparison falls back to exact
  string equality, so two identical values are never reported as maximally
  different. Not every correctly extracted phone number is dialable under the
  configured region: a UK national format read as `"US"`, an extension fragment
  such as `"ext 4021"`, and any 555-area-code documentation number are all
  unusable *as numbers* while being exactly what the document said. The fallback
  is equality, not leniency -- `"N/A"` against `"unknown"` scores `0.0`, and when
  exactly **one** side is a usable number the score is `0.0`, because one side
  found a number and the other did not.

  Validity is still checked with `is_valid_number` rather than parseability.
  libphonenumber parses `"0000000000"` and renders it as E164, so a parse-only
  check would report a placeholder pair as a *canonical phone match* and would
  match two different placeholders that canonicalize alike. Under the fallback
  such a pair matches itself as a string instead: the score is the same and the
  claim behind it is honest. Genuinely absent values are unaffected, since the
  shared `None` policy resolves those before any comparator runs.

  Fixtures still want a real area code with the `555` **exchange** rather than
  555 in the area-code position: `"206-555-0100"` is fictional by convention
  (555-01xx is set aside for fiction) while being structurally valid, so it
  compares as a number rather than as a string.

  Extensions are compared separately, because E164 omits them:
  `"+12065550100x89"` and `"+12065550100x90"` reach different people and do not
  match.

  An unrecognised `region` raises `ValueError` at construction. `region="UK"`
  (the ISO code is `"GB"`) would otherwise leave every national-format number
  comparing as a string rather than as a number, with no error -- quieter than a
  typo has any right to be.

  This adds `phonenumberslite` to the core dependencies: the metadata-only build
  of the libphonenumber port, 450 KB, zero dependencies, Apache-2.0
  ([#242](https://github.com/awslabs/stickler/issues/242))

- A `UserWarning` when a field `threshold` or a model `match_threshold` is set
  to exactly `0.0`. The threshold test is `>=`, so `0.0` is satisfied by every
  score including `0.0` itself: every compared pair counts as a true positive,
  and a wholly incorrect prediction reports perfect precision. Nothing errors
  and the numbers look ideal, which makes it the hardest misconfiguration to
  notice.

  The warning names what is invariant -- no false discovery can be reported,
  since FD means "compared and scored below threshold" and nothing scores below
  `0.0` -- rather than claiming a metric outcome. Perfect precision and perfect
  recall are both false in reachable cases, symmetrically: an unmatched
  prediction is still an FA (2 ground-truth objects vs 3 predictions gives
  precision `0.667`) and an unmatched ground-truth item is still an FN (2 vs 1
  gives recall `0.5`), because unmatched items are not subject to any
  threshold.

  `match_threshold=0.0` warns unconditionally, because the value reaches the
  comparison two ways: as the object-matching threshold for a
  `List[StructuredModel]` element, *and* as the default field threshold for any
  field with no explicit config of its own. A plainly annotated `name: str`
  inherits it, so a standalone model at `0.0` reports precision and recall
  `1.0` for a wholly incorrect prediction with no list involved. (Declaring the
  field with `ComparableField()` takes an earlier branch and gets a hardcoded
  `0.5`, which is why the value can look inert when probed that way -- see
  [#237](https://github.com/awslabs/stickler/issues/237).)

  Only exactly `0.0` warns. `0.01` already classifies correctly, so this is a
  single misbehaving value rather than a "low thresholds are risky" heuristic.
  The warning names the site, suggests a small positive value, and links to the
  threshold documentation. It fires once per configured site, so a bulk run
  does not emit one per document.

  Covers hand-written classes and config-driven models, including
  `match_threshold` supplied through `model_from_json()`, which the factory
  assigns after class creation. Stickler's own internal use of
  `match_threshold=0.0` as a capture-all sentinel does not warn
  ([#234](https://github.com/awslabs/stickler/issues/234))

- Support for Python 3.10 and 3.11, and testing through 3.14. `requires-python`
  moves from `>=3.12` to `>=3.10`, with trove classifiers for 3.10-3.14 and a
  CI matrix covering every version claimed, so the floor is enforced rather
  than asserted ([#201](https://github.com/awslabs/stickler/issues/201))
- New extras that scope the peripheral modules: `semantic` (Bedrock
  embeddings), `docsplit` (document packet splitting), `reporting` (HTML report
  tables). `all` aggregates every extra except `bert`, whose ML stack is large
  enough that installing it unasked is a surprise

### Changed

- **Breaking:** `ExactComparator` is now truly exact. The default is
  `case_sensitive=True` (was `False`), and punctuation/whitespace stripping
  has been removed entirely. This fixes
  [#199](https://github.com/awslabs/stickler/issues/199), where
  `"SHP-2024-001"` incorrectly matched `"shp 2024 001"`.

  **This lowers scores** on existing evaluation sets, and it reaches you even if
  you never named `ExactComparator`. The zero-config path (`stickler.evaluate()`,
  `eval_for()`, `from_pydantic()`) infers `ExactComparator` for id-shaped,
  code-shaped, email, zip and boolean fields, so on a typical extraction model
  it covers roughly half the fields:

  ```python
  class Invoice(BaseModel):           # plain pydantic, no stickler config
      invoice_id: str                 # inferred -> ExactComparator
      sku: str                        # inferred -> ExactComparator
      email: str                      # inferred -> ExactComparator
      zip_code: str                   # inferred -> ExactComparator
      vendor_name: str                # inferred -> LevenshteinComparator
  ```

  With predictions differing only in case and punctuation
  (`"SHP-2024-001"` vs `"shp 2024 001"`, `"98101-1234"` vs `"98101 1234"`):

  | | before | after |
  |---|---|---|
  | the four inferred-Exact fields | 1.0 each | **0.0 each** |
  | `overall_score` | 1.0 | **0.20** |

  That is the intended correction -- those pairs are not equal, and reporting
  them as perfect matches is the bug -- but if you track a metric across
  releases, expect a step change at this version rather than a drift.

  | what changed | before | after |
  |---|---|---|
  | `ExactComparator().compare("Hello", "hello")` | 1.0 | **0.0** |
  | `ExactComparator().compare("ID-123", "ID 123")` | 1.0 | **0.0** |
  | `ExactComparator().compare("SHP-2024-001", "shp 2024 001")` | 1.0 | **0.0** |

  **Migration:** For case-insensitive matching, pass `case_sensitive=False`.

  For punctuation or whitespace differences, `ExactComparator` is the wrong
  tool. Use a similarity comparator with a threshold tuned to your data:

  ```python
  vendor: str = ComparableField(comparator=LevenshteinComparator(), threshold=0.8)
  ```

  Note that a threshold of `1.0` will **not** work here: `"ID-123"` vs
  `"ID 123"` scores `0.833`, so requiring a perfect score still rejects it. Pick
  a threshold below the score your real data produces, or write a comparator
  that normalizes the way your domain requires.

  The `case_sensitive=False` path now uses `str.casefold()` (Unicode case
  folding) instead of `str.lower()`, correctly handling cases like
  `"STRASSE"` vs `"straße"` ([#199](https://github.com/awslabs/stickler/issues/199))

- `model_json_schema()` now describes the model's shape the way an equivalent
  plain `BaseModel` would, so a configured `StructuredModel` can drive a
  Strands agent's structured output without degrading the schema the LLM sees:
  `required` is derived from the annotation (`shipment_id: str` renders
  required even though `ComparableField` assigns a `None` default for
  construction tolerance), required fields no longer widen to
  `["type", "null"]` or carry a contradictory `default: null`, and comparison
  configuration (`x-comparison`) is no longer emitted. Verified through
  Strands' `convert_pydantic_to_tool_spec`: a configured `StructuredModel` and
  its plain-`BaseModel` twin now produce the same tool spec.

  Field-level `description`, `examples`, and `alias` still reach the rendered
  schema, and the deliberate export path `to_json_schema()` still carries the
  comparison configuration as `x-aws-stickler-*` extensions. Runtime behavior
  is unchanged: predictions that omit fields still construct and score.

  Code that read `x-comparison` out of `model_json_schema()` output should
  read the field's `json_schema_extra` (as the engine does) or use
  `to_json_schema()`.

  Note a side effect: dropping the internal `extra_fields` property means
  `from_json_schema(M.model_json_schema())` now parses where it previously
  raised `ValueError`. It still does **not** round-trip -- the rebuilt model
  carries default thresholds, weights and comparators, because a shape-only
  schema does not describe them. `model_json_schema()` remains documented as not
  round-trip-capable; use `to_json_schema()` or `to_stickler_config()` to
  preserve configuration.

  A model rebuilt this way enforces the schema's `required` list at construction
  time, so it rejects a prediction that omits a required field -- unlike a
  hand-written `ComparableField` model, where every field tolerates omission so
  the engine can score a miss. That affects **any** model with a required field,
  not just some: a model with no `Optional` field at all is precisely the case,
  since `Optional` fields are the ones that were never required to begin with.
  Model an evaluation target by hand, or via `to_json_schema()` /
  `to_stickler_config()`, until this is resolved. Tracked in
  [#214](https://github.com/awslabs/stickler/issues/214)
  ([#188](https://github.com/awslabs/stickler/issues/188))

- Optional fields built from a JSON Schema are now annotated `Optional[T]`
  rather than `T`, so `to_json_schema()` exports them with a nullable type:

  | | before | after |
  |---|---|---|
  | `to_json_schema()` | `{"type": "string"}` | `{"type": ["string", "null"]}` |
  | `model_json_schema()` | `{"type": "string"}` | `{"anyOf": [{"type": "string"}, {"type": "null"}]}` |

  The two spellings differ because `model_json_schema()` is Pydantic's own
  rendering of `Optional[T]`, while `to_json_schema()` uses the list form.
  Meaning is preserved and re-import is idempotent, but the exported bytes
  differ from the input schema, which matters when feeding our output into a
  validator or a codegen tool. `required` membership is unchanged
  ([#159](https://github.com/awslabs/stickler/pull/159))

- **Breaking:** the peripheral modules now require their extra. `pandas`,
  `scipy`, `scikit-learn`, and `jinja2` are no longer core dependencies, so
  `pip install stickler-eval` installs the comparison engine and nothing else.
  Code that used these without installing an extra now raises `ImportError`
  naming the extra to install:

  | what you were using | now needs |
  |---|---|
  | `stickler.doc_split` (raises at import) | `stickler-eval[docsplit]` |
  | `MarkdownUtil.table_df()` | `stickler-eval[reporting]` |
  | `LLMComparator(...)` | `stickler-eval[llm]` |
  | `SemanticComparator` cosine similarity | `stickler-eval[semantic]` |

  Confidence calibration metrics are **not** affected: `scikit-learn` stays in
  the core dependency set because calibration is core functionality, not an
  add-on. The `confidence` extra is now empty and kept only so existing pins
  keep resolving.

  `pip install "stickler-eval[all]"` restores everything except `bert`.

  Only `stickler.doc_split` fails at import time; the rest fail at first use.
  `SemanticComparator` still constructs on a core install and raises when the
  similarity function runs
  ([#201](https://github.com/awslabs/stickler/issues/201))

- Optional comparators are now imported lazily. `import stickler` no longer
  pulls a scientific-computing stack: 421 modules on a core install, down from
  1664, with none of pandas, scipy, scikit-learn, jinja2, torch, transformers,
  strands, or boto3 on the path. `scikit-learn` is a core dependency but its
  import stays inside `AUROCMetric.compute()`, so it costs nothing at import
  time. `BERTComparator` no longer loads its model at import time. Accessing an
  optional comparator whose extra is missing raises `AttributeError`, so
  `hasattr()` gating keeps working
  ([#187](https://github.com/awslabs/stickler/issues/187))

- Relaxed the `scikit-learn` floor from `>=1.8.0` to `>=1.7.2`. 1.8.0 requires
  Python 3.11+, so the old floor made the 3.10 support above unresolvable. The
  lock pins 1.7.2 below 3.11 and 1.8.0 above

### Deprecated

- **Custom comparators:** the extension point for comparators is now
  `_compare()` instead of `compare()`. `BaseComparator.compare()` is a
  template method that applies the shared `None` policy and then delegates
  to `_compare()`, so the policy is defined once and cannot drift between
  comparators. Callers are unaffected -- `compare()`, `__call__`, and
  `binary_compare()` are unchanged.

  Custom comparators must rename their `compare()` to `_compare()` and can
  delete any `None` handling it contains, since `_compare()` only ever
  receives present values.

  This is not a hard break. A deprecation shim keeps pre-rename comparators
  working: one that implements `compare()` still constructs and behaves
  exactly as written, and emits a `DeprecationWarning` naming the rename.
  That holds whether it extends `BaseComparator` directly, extends a
  concrete comparator, or inherits `compare()` from a mixin.

  An un-migrated comparator does **not** receive the `None` policy, because
  its `compare()` shadows the template method, so the rename is still
  required. The shim is removed in 0.8.0, after which such a comparator
  raises `TypeError` at construction
  ([#215](https://github.com/awslabs/stickler/issues/215)).
  <br>*Correction: the 0.8.0 milestone was renamed to 1.0 after this entry shipped.
  The shim is removed in 1.0, and removal is narrower than stated here: only a
  comparator with no `_compare()` raises `TypeError`. One extending a concrete
  comparator inherits `_compare()`, so it constructs and warns instead.*

  Note that the pre-fix `(None, "") -> 1.0` result cannot be inherited: the
  coercion was removed from Levenshtein's algorithm rather than guarded, so
  an un-migrated subclass that delegates upward gets the corrected score.
  Only a subclass that reimplemented the coercion in its own `compare()`
  still returns the old value
  ([#200](https://github.com/awslabs/stickler/issues/200))

- `ComparableField(aggregate=...)` now emits a `DeprecationWarning` for *any*
  explicit use, where previously only `aggregate=True` warned and
  `aggregate=False` was silent. The parameter has no effect: aggregation is
  applied at the comparison layer, and every node in `compare_with()` output
  already carries an `aggregate` block summing the primitive field metrics
  below it.

  Callers passing `aggregate=False` had no signal the parameter was going away
  and would have met a bare `TypeError` on removal. Remove the argument; there
  is no replacement to adopt. Scheduled for removal in 0.8.0.
  <br>*Correction: the 0.8.0 milestone was renamed to 1.0 after this entry shipped.
  The parameter is removed in 1.0.*

  Reading a config does **not** count as explicit use: `to_stickler_config()`
  writes the `aggregate` key for every field, so `model_from_json()` restores
  the value without warning. Otherwise every exported-config round trip would
  warn once per field, blaming stickler's own frame for a key the caller never
  wrote, and would fail outright under `-W error::DeprecationWarning`. The
  export format is unchanged and stays idempotent: `export -> import -> export`
  reproduces the original, including for `aggregate=True`.

  Also removed a dead branch in `ConfusionMatrixCalculator` that zeroed and
  re-summed a list field's confusion matrix when the flag was set. It was
  unreachable by construction -- guarded on the argument *not* being a list, in
  a method only ever called with one (instrumented the whole suite: 0 calls) --
  and left a live-looking code path keyed on a parameter that is going away
  ([#226](https://github.com/awslabs/stickler/issues/226))

### Fixed

- A `List[Dict[...]]` field no longer raises `TypeError` out of `compare_with()`,
  and key order no longer affects its score. `LevenshteinComparator` raises for a
  dict, and the comparators that accept one do so only via `str(dict)`, which
  preserves insertion order -- which is why 0.6.0 scored two dicts with identical
  content `0.5556`. Until the list-item normalization fix, that raise could not
  reach the list path; afterwards it escaped to the caller, so a field that scored
  in 0.6.0 crashed instead. A list item whose comparator refuses it with
  `TypeError` is now retried as sorted-key JSON, so identical content scores `1.0`
  regardless of key order. The retry is a fallback, not a pre-filter: the
  comparator is offered the raw item first, so a mapping-aware comparator still
  receives a `dict`, and anything but a `dict` re-raises -- a comparator bug stays
  loud instead of becoming a silent `0.0`, and `List[bbox]` still parses. The
  canonical form is the one `stickler.auto` already applies to a dict field, now
  shared from `stickler.utils.canonical`, so the explicit and zero-config paths
  cannot drift apart; it also no longer raises `PydanticSerializationError` on a
  payload pydantic cannot serialize, such as a NumPy scalar under
  `Dict[str, Any]`. A scalar `Dict` field still raises, and `Set`/`FrozenSet`
  items are unchanged. Whether a dict deserves per-key comparison rather than
  JSON-string similarity is [#277](https://github.com/awslabs/stickler/issues/277).

- A list-typed field's items now reach its comparator exactly as supplied.
  `ComparisonHelper.compare_unordered_lists` built its `HungarianMatcher` with
  `normalize_values` left at the default `True`, so every item was `str()`-coerced,
  lowercased and whitespace-collapsed *before the comparator saw it* -- silently
  overriding whatever comparator the field declared. Three distinct defects fall
  out of that one line, and they have different histories:

  - **`ExactComparator`'s strictness now applies to list fields.** This is the
    other half of the `#199` fix below, and is new in 0.7.0: on 0.6.0 the
    comparator folded case itself, so the matcher's normalization was redundant
    and list and scalar fields agreed. Making the comparator strict without
    removing the normalization split them. A `List[str]` scored
    `"SHP-2024-001"` against `"shp-2024-001"` as `1.0` while an otherwise
    identical `str` field scored it `0.0` -- so a confusion matrix depended on
    whether a field happened to be a list. Same for `"A  B"` against `"A B"`.
    Reachable with no configuration: the `id`, `code` and `zip` name tokens
    route to `ExactComparator(case_sensitive=True)`, so `order_ids` and
    `zip_codes` got none of the strictness their scalar siblings got.

    Scores move **down** for list fields whose values differ only by case or
    whitespace. The pre-0.7.0 leniency is available as
    `ExactComparator(case_sensitive=False)` -- the same knob a scalar field
    uses, since the opt-out is a property of the comparator, not of being a list.

  - **`List[bbox]` fields could not score a match at all.** Pre-existing, and
    shipped in 0.6.0 and earlier. `BBoxIoUComparator._normalize_bbox` rejects
    anything that is not a `list`/`tuple`, so a box arriving as
    `"[0, 0, 10, 10]"` was unparseable and IoU fell to `0.0` -- for **identical**
    input, in both the flat `[x1, y1, x2, y2]` and two-point
    `[[x1, y1], [x2, y2]]` forms. Such fields now score real IoU.

  - **`List[dict]` under `LevenshteinComparator` scored `1.0` by comparing
    `str(dict)`.** Also pre-existing. It now raises `TypeError`, whose message
    names modelling the dict as a `StructuredModel` as the fix. Stringifying
    makes key order significant and the comparison meaningless, so raising is
    the correction.

    This one is **not** parity with the scalar spelling, and is the one place
    where a value scores differently for being in a list. The scalar spelling
    already raises under `compare()` and `compare_field_raw()`; it returns `0.0`
    only under `compare_recursive()`, where the dispatcher's type-mismatch case
    intercepts a scalar dict before the comparator sees it and has no equivalent
    for a dict item inside a list. Keeping the raise is deliberate: refusing a
    shape stickler cannot compare beats a silently wrong score, and the scalar
    `0.0` is the outlier. Two things to know: this is stricter than pre-0.7.0,
    which returned `1.0`; and `BulkStructuredModelEvaluator` catches per-document
    exceptions, so an affected document becomes an error entry plus an overall
    `fn` rather than halting a run. Model the dict as a `StructuredModel` to
    score it.

  For the first two shapes the new value is what the field's own comparator
  already returned for the same pair as a scalar, so the fix removes a
  divergence rather than introducing a rule.
  `HungarianMatcher(normalize_values=...)` is unchanged and still defaults to
  `True` for direct callers -- including `HungarianHelper`, which matches
  `List[StructuredModel]` and still substitutes `""` for `None` when scoring
  candidate pairs.

  One asymmetry is deliberate and remains: `NullHelper.is_effectively_null_for_primitives`
  treats `""` as equivalent to `None` for a scalar primitive field, so a scalar
  scores `None` against `""` as `1.0`. The list path applies the comparator's
  `None` policy instead and scores `0.0`. The old normalization reproduced the
  scalar answer only incidentally, by mapping `None` to `""`.

  If you are diffing 0.7.0 metrics against a stored 0.6.0 baseline, expect
  movement on list-of-bbox fields in addition to the list-of-identifier movement
  `#199` implies ([#199](https://github.com/awslabs/stickler/issues/199))

- `PhoneComparator` no longer scores two identical values `0.0`. When **neither**
  side is a usable number the comparison falls back to exact string equality, so
  a correctly extracted number that is not dialable under the configured region
  is not reported as a total mismatch against a byte-identical copy of itself. A
  UK national format read as `"US"`, an extension fragment like `"ext 4021"`, and
  any 555-area-code documentation number were all affected.

  This was reachable with no configuration at all. The `phone` name token routes
  every `phone`-shaped `str` field to `PhoneComparator(region="US")` at threshold
  `1.0`, and `evaluate()`/`eval_for()` take no region override, so a non-US or
  extension-bearing corpus had its precision and recall deflated with no signal
  why -- while `explain()` reported the routing as a deliberate choice.

  The fallback is equality, not leniency. `"N/A"` against `"unknown"` scores
  `0.0`, and when exactly **one** side is a usable number the score is `0.0`,
  because one side found a number and the other did not. Validity is still
  checked rather than mere parseability, so a placeholder pair matches itself as
  a *string* rather than canonicalizing into a plausible E164 and being reported
  as a phone-number match.

  Scores move **up** for affected corpora; nothing that scored `1.0` before
  changes. A region or per-field comparator override on the zero-config entry
  points is deferred to 1.0: it would widen the public API inside a release
  candidate, and it would not have fixed these cases on its own -- `"ext 4021"`
  is invalid under every region, and no single region works for a mixed corpus
  ([#258](https://github.com/awslabs/stickler/issues/258))

- `import stickler` no longer fails in environments carrying a boto3 stand-in
  module. `comparators/utils.py` ran `importlib.util.find_spec("boto3")` at
  module scope, and that module is on the import path via
  `comparators/semantic.py`. `find_spec` raises `ValueError` -- rather than
  returning `None` -- for an installed module whose `__spec__` is `None`, which
  is what a hand-rolled shim looks like, so the package became unimportable
  outright. The probe's result had no readers anywhere in the codebase, so it
  bought nothing; boto3 is still imported inside
  `generate_bedrock_embedding`, which is what keeps it off the import path
  ([#257](https://github.com/awslabs/stickler/issues/257))

- `LLMComparator` now resolves the same way from both import paths. Without the
  `llm` extra, `stickler.comparators.LLMComparator` returned a class that raised
  at instantiation while `stickler.LLMComparator` raised `AttributeError`, and
  neither module's `__all__` advertised the name -- so which import worked was a
  matter of luck. Both now gate on the `strands` probe, matching what `__all__`
  already did in both modules. Without the extra, both raise `AttributeError` and
  `hasattr()` is `False`; with it installed, nothing changes
  ([#259](https://github.com/awslabs/stickler/issues/259))

- A failed import no longer deregisters a built-in comparator.
  `ComparatorRegistry` removed a pending entry *before* attempting its import, so
  a broken-but-installed extra was dropped permanently by the first failed
  lookup: `is_registered()` returned `True` before the first `get()` and `False`
  after, and `list_available()` shrank as a side effect of a *failed* call. More
  quietly, `register()` rejects a name only when it is already known, so a failed
  resolve freed the built-in's name and let a later registration silently shadow
  it. A broken extra is still reported as unavailable rather than raising
  `ImportError` at the caller; only the bookkeeping changed
  ([#260](https://github.com/awslabs/stickler/issues/260))

- A field's behavior no longer depends on which equivalent spelling of "optional"
  was used to declare it. `Optional[X]`, `Union[X, None]` and `X | None` are the
  same type, but ten places tested `get_origin(annotation) is Union`, which is
  `True` only for the `typing` spellings: on Python 3.10 through 3.13 a PEP 604
  union's origin is `types.UnionType`. (Python 3.14 unifies the two, which is why
  the widened check has an arm that cannot fail there.) An `X | None` field
  therefore took a different code path from an identical `Optional[X]` field, in
  three separate ways:

  - **HTML reports dropped nested thresholds.** Threshold extraction never
    unwrapped the annotation, so the nested-model and list branches never fired.

  - **`to_json_schema()` exported a nested model as `{"type": "string"}`.** The
    model, its fields, its comparators and its thresholds were all replaced by a
    bare string, with no error and no warning — so
    `from_json_schema(M.to_json_schema())` rebuilt a *structurally different*
    model. A nested list of models collapsed the same way, losing its item schema
    and match threshold, and a nullable scalar exported as `"string"` rather than
    `["string", "null"]`. Exporting a nested model as a scalar now raises instead
    of succeeding quietly.

  - **Hierarchical metric breakdowns were silently flattened.** This is the one
    to check if you have `X | None` models: `is_structured_field_type` is the
    gate #149 added, and when it says "not structured" a nested-object field is
    routed to flat counts. For an optional nested object inside a list element,
    the reported field lost its nested per-field rows, its derived metrics
    (`cm_precision`, `cm_recall`, `cm_f1`, `cm_accuracy`) and its similarity
    scores — while the top-level `tp`/`fd`/`fp` counts stayed correct, so the
    confusion matrix looked right and the detail underneath it was missing.

  The union check now lives in one place rather than being hand-copied. Note that
  the ten sites were asking two different questions: two of them need *the* single
  inner type in order to export it, while the other eight only ask "does any arm
  of this union look like a list, or a model?" — the latter keep their permissive
  behavior, so a wider annotation such as `Optional[List[str]] | Any` still
  resolves as it did. A genuine multi-arm union is still never unwrapped to an
  arbitrary arm.

  Models written with `Optional[...]` are unaffected. Models written with
  `X | None` will see corrected schema exports and *additional* nested rows in
  hierarchical metrics, so expect movement when diffing against a stored baseline
  ([#162](https://github.com/awslabs/stickler/issues/162))

- A field annotated `List[Optional[Model]]` (or `List[Model | None]`) can now be
  exported. Both `to_json_schema()` and `to_stickler_config()` raised
  `AttributeError: to_json_schema` on it: the predicate deciding whether the list
  holds models unwraps the optional wrapper, but the export call it guards did
  not, so it ran against the `Optional[...]` object itself. Pre-existing and
  shipped for the `Optional` spelling; the `X | None` spelling reached it only
  once `#162` made such a field resolve as a list of models at all, having
  previously exported as an array of strings.

  The element is now exported as the model, offered as nullable. Relatedly,
  `List[Optional[T]]` for a primitive `T` had its item type exported as
  `"string"` regardless of `T`, because `Optional[int]` is not a key in the
  python-to-JSON type table; it now exports `["integer", "null"]` and
  round-trips ([#256](https://github.com/awslabs/stickler/pull/256))

- Zero-config evaluation no longer scores formatting-only differences in
  `email`, `url` and `phone` fields as complete mismatches. The name-token
  inference rules route those fields to comparators chosen for them, and when
  `ExactComparator` became strict the rules silently inherited the change:
  `A.Buyer@Example.COM` vs `a.buyer@example.com`, and `206-555-0100` vs
  `(206) 555-0100`, went from `1.0` to `0.0` through plain
  `stickler.evaluate()` with no configuration involved.

  `email`, `url` and `uri` now pass `case_sensitive=False` explicitly, since
  both are case-insensitive by specification. They stay otherwise exact:
  `a@b.com` vs `a@c.com` is still `0.0`, where a similarity comparator reports
  `0.857`.

  Every rule that selects `ExactComparator` now states its case sensitivity
  rather than inheriting it, so a future change to a comparator default cannot
  silently redefine what inference means. Identifier tokens (`id`, `sku`,
  `code`, `ref`, `uuid`, `isbn`, `ssn`) remain deliberately case-sensitive.

  **Postal codes stay exact, deliberately.** `98101-1234` does not match
  `98101 1234`. A generic normalizer would be right for the US and wrong
  elsewhere -- a UK postcode's internal space is significant (`SW1A 1AA`), and
  Dutch codes mix letters and digits -- so applying US rules everywhere would
  produce failures that look like successes. A similarity comparator is not a
  fallback either: `98101-1234` scores `0.9` against both `98101 1234` (same
  code) and `98102-1234` (different code), so no threshold separates them. The
  new [Postal Codes and Addresses](https://awslabs.github.io/stickler/Guides/Comparators/postal-codes/)
  guide covers how to handle this for a specific country, including a worked
  US and UK comparator and an assessment of the available third-party libraries
  ([#242](https://github.com/awslabs/stickler/issues/242))

- Accept an explicit `null` for an optional field built from a JSON Schema.
  `from_json({"note": None})` raised `ValidationError` for a `{"type":
  "string"}` property absent from `required`; it now constructs and scores.
  Required fields are unaffected and still reject `None`. Only reproduced for
  fields nested at least one level down, and only on the
  `process_rich_values=True` path, which is why plain `ModelClass(**data)`
  appeared to work ([#159](https://github.com/awslabs/stickler/pull/159))

- `ConfigurationHelper.is_structured_field_type()` now recognises
  `Optional[SomeStructuredModel]`, where it previously returned `False`. This
  affects hand-written `StructuredModel` classes as well as schema-built ones,
  so a nullable nested model is now dispatched as a structured field rather
  than a primitive ([#159](https://github.com/awslabs/stickler/pull/159))

- The Hungarian single-item shortcut now classifies pairs the same way the
  general multi-item path does, so a confusion-matrix result no longer depends
  on how many items happen to be in a list. Previously a 1-vs-1 comparison at
  zero similarity was reported as FN + FA where a 2-vs-2 reported FD, and the
  shortcut gated on `score > 0` instead of `match_threshold`, so any non-zero
  similarity counted as a true positive however far below threshold it was.

  This makes the 1-vs-1 case follow the two documented rules it was the sole
  violator of: a pair the algorithm assigns is a match, and `match_threshold`
  splits matched pairs into TP and FD without un-matching them
  ([Hungarian matching](https://awslabs.github.io/stickler/Advanced/hungarian-matching/));
  and a below-threshold pair is treated as atomic, with no field-by-field
  breakdown
  ([Threshold-gated evaluation](https://awslabs.github.io/stickler/Advanced/threshold-gated-evaluation/)).

  **This moves metrics, and the default moves them upward.** A 1-vs-1 list
  that is completely wrong now reports FD where it previously reported
  FN + FA. `recall_with_fd` defaults to `False`, which excludes FD from the
  recall denominator, so reclassifying FN as FD *raises* reported recall for
  an unchanged prediction:

  | three single-item list fields, one wholly wrong | before | after |
  |---|---|---|
  | `tp` / `fa` / `fd` / `fn` | 2 / 1 / 0 / 1 | 2 / 0 / 1 / 0 |
  | `cm_recall` | 0.667 | **1.000** |
  | `cm_f1` | 0.667 | 0.800 |
  | `cm_accuracy` | 0.500 | 0.667 |

  Multi-item lists already behaved this way, so this is the 1-vs-1 case
  becoming consistent rather than a new policy. Set `recall_with_fd=True` to
  count false discoveries against recall.

  **Two result shapes change for a below-threshold 1-vs-1 list**, both to
  match what multi-item lists already produced:

  `confusion_matrix.fields.<list>.fields` is now empty, where it previously
  carried an entry per sub-field. Reading a sub-field key directly raises
  `KeyError`:

  ```python
  cm["fields"]["lines"]["fields"]["sku"]   # KeyError: 'sku'
  ```

  Use `.get()`, or read the object-level counts at
  `cm["fields"]["lines"]["overall"]`, which record the FD. This follows the
  documented threshold-gating rule: below the threshold the pairing is
  spurious, so no field-by-field breakdown is generated
  ([Threshold-gated evaluation](https://awslabs.github.io/stickler/Advanced/threshold-gated-evaluation/)).

  `non_matches` (from `document_non_matches=True`) changes in the opposite
  direction, from two object-level records to one field-level record per
  sub-field:

  | | before | after |
  |---|---|---|
  | `field_path` | `lines[0]`, `lines[0]` | `lines[0].sku`, `lines[0].desc` |
  | `non_match_type` | `false_negative`, `false_alarm` | `false_discovery` (both) |
  | `ground_truth_value` | the whole object dict | the scalar field value |
  | `similarity_score` | `None` | the pair's score |

  Code that groups non-matches by `non_match_type` to count misses, or that
  parses `field_path` expecting an object-level path for FN/FA records, needs
  updating: a single-line-item document that previously produced one FN and
  one FA now produces false discoveries at the field level
  ([#224](https://github.com/awslabs/stickler/issues/224))

- Handle `None` consistently across all comparators. `None` is a missing
  value and no longer compares equal to an empty string: `(None, "")` now
  scores `0.0` everywhere, and `(None, None)` scores `1.0` everywhere.
  Previously `LevenshteinComparator` coerced `None` to `""` and scored
  `(None, "")` as `1.0`, while `SemanticComparator` and `BERTComparator`
  scored `(None, None)` as `0.0`.

  **This changes results for code calling comparators directly** --
  `LevenshteinComparator().compare(None, "")` goes from `1.0` to `0.0`.
  `compare_with()` is largely unaffected for string fields:
  `NullHelper.is_effectively_null_for_primitives` treats both `None` and
  `""` as null and the dispatcher resolves that pair as a true negative
  before any comparator runs
  ([#200](https://github.com/awslabs/stickler/issues/200))

- Restore per-comparator method documentation on the published API reference.
  mkdocstrings hides single-underscore members by default, so moving the
  extension point to `_compare()` dropped every comparator's `Args`, `Returns`
  and `Raises` detail from the site, leaving only the base class. The
  comparator page now renders all 12 `_compare` entries again
  ([#228](https://github.com/awslabs/stickler/issues/228))

- Fix the documentation build, which failed on `mkdocs build` with
  `Could not collect 'stickler.comparators.BERTComparator'`. `BERTComparator`
  and `LLMComparator` are exposed lazily through the package `__getattr__` so
  that `import stickler` does not pull `torch`/`transformers` or
  `strands`/`boto3`; griffe resolves identifiers statically and cannot see a
  name that exists only at attribute-access time. The API reference now
  addresses both by their defining module. This broke the docs deploy for any
  push to `main` touching `src/` or `docs/`
  ([#228](https://github.com/awslabs/stickler/issues/228))

- Clear three `non-literal-import` findings from the ASH security scan, at the
  two package `__getattr__` hooks and `ComparatorRegistry._resolve`. All three
  are false positives: the imported path is a literal from a module-level
  allowlist and the caller's string is only ever a dict key, so an
  unrecognized name is rejected before any import is attempted. Annotated with
  `# nosemgrep` plus the reasoning, and pinned by
  `tests/test_lazy_import_allowlists.py`, which imports a canary module to
  assert nothing is imported for a rejected name, whatever spelling the call
  site uses. No behavior change

- `ComparatorRegistry` construction no longer raises when an optional
  dependency is present in `sys.modules` without a `__spec__`, which
  `importlib.util.find_spec` reports as `ValueError` rather than a missing
  module. A test that injects a mock for an optional extra could take registry
  construction down with it. The availability probe now consults `sys.modules`
  before the filesystem, mirroring the package-level `_dependency_available`
  helpers, so a mocked dependency counts as available in both places rather
  than having `stickler.LLMComparator` resolve while
  `registry.get("LLMComparator")` reports it missing

- Import Pydantic v2 JSON Schemas whose `Optional` fields use nullable
  two-branch `anyOf`, and infer nested object schemas when `type: object` is
  omitted ([#198](https://github.com/awslabs/stickler/pull/198))

- The zero-threshold `UserWarning` now links to documentation instead of to an
  issue tracker. Its target was
  `github.com/awslabs/stickler/issues/234`, an interim placeholder chosen
  because no docs section explained the cliff; the warning now points at
  [The Zero-Threshold Trap](https://awslabs.github.io/stickler/Getting-Started/thresholds-and-metrics/#the-zero-threshold-trap),
  written for it.

  That section also records what is and is not invariant at `0.0`, since the
  distinction is easy to overstate: no false discovery can ever be reported,
  because FD means "compared and scored below threshold" and nothing scores
  below `0.0`, but precision and recall are *not* both `1.0` in general, because
  unmatched items are not subject to any threshold.

  Two further threshold gaps are closed. `recall_with_fd` now documents that
  **TP → FD and FN → FD move recall in opposite directions**, so raising
  `match_threshold` does not reliably lower reported recall (checked
  exhaustively: 0 cases raised, 6 equal, 34 fell). And
  `Advanced/threshold-gated-evaluation.md` is retitled "How Below-Threshold
  Pairs Are Classified", since it covers classification rather than only
  recursion, and now defers to the Getting-Started explainer instead of
  restating threshold semantics. The page URL is unchanged
  ([#235](https://github.com/awslabs/stickler/issues/235))

## [0.6.0] - 2026-07-30

### Added

- Zero-config evaluation of vanilla Pydantic models: `stickler.evaluate()`,
  `stickler.eval_for()`, `EvalSpec`, `EvalResult`, and
  `StructuredModel.from_pydantic()`. Scores a plain `BaseModel` (for example a
  Strands agent `response_model`) with no `StructuredModel` subclass,
  comparators, thresholds, or schema, inferring a comparator per field from the
  live Python type plus field-name hints. `EvalResult.explain()` reports the
  comparator, threshold, weight, and provenance behind every field decision
  ([#176](https://github.com/awslabs/stickler/pull/176))

### Fixed

- Support JSON Schema list-form nullable types (`"type": ["string", "null"]`)
  ([#127](https://github.com/awslabs/stickler/pull/127))
- Guard `None` elements in nullable object list comparison paths, which
  previously raised `AttributeError` on `List[Optional[Model]]`
  ([#181](https://github.com/awslabs/stickler/pull/181))
- Register `BERTComparator` under the correct name in the comparator registry
  ([#157](https://github.com/awslabs/stickler/pull/157))
- Guard non-finite values in `NumericComparator` tolerance comparisons, which
  previously raised `decimal.InvalidOperation` on NaN and infinite inputs
  ([#176](https://github.com/awslabs/stickler/pull/176))
- Resolve ASH security scan findings: top-level workflow permissions, bandit
  exec suppression ([#156](https://github.com/awslabs/stickler/pull/156))

### Changed

- Pin GitHub Actions to commit SHAs and add a uv dependency cooldown
  ([#170](https://github.com/awslabs/stickler/pull/170))
- Raise the `[llm]` extra floor to `strands-agents>=1.14.0`: the documented
  `structured_output_model=` keyword landed in 1.14.0, and on 1.0 to 1.13 it is
  silently swallowed by `**kwargs`
  ([#176](https://github.com/awslabs/stickler/pull/176))
- Dependency bumps via dependabot
  ([#167](https://github.com/awslabs/stickler/pull/167),
  [#168](https://github.com/awslabs/stickler/pull/168))

### Documentation

- Add maintainer handoff artifacts: `MAINTAINERS`, `CODEOWNERS`, `RELEASING`,
  `CHANGELOG`, and a maintainer's guide
  ([#175](https://github.com/awslabs/stickler/pull/175))
- Add the Ultra Quick Start page and an "Evaluating a Strands Agent" guide for
  the zero-config path ([#176](https://github.com/awslabs/stickler/pull/176))
- Add `CLAUDE.md` importing `AGENTS.md` for Claude Code
  ([#169](https://github.com/awslabs/stickler/pull/169))

## [0.5.0] - 2026-06-26

### Added

- `DateComparator` with year/range awareness, configurable tolerance, and
  JSON-config instantiation ([#141](https://github.com/awslabs/stickler/pull/141))
- Mean Average Precision (mAP) scoring for bounding-box evaluation:
  `MAPCalculator`, `BBoxMAPAccumulator`
  ([#151](https://github.com/awslabs/stickler/pull/151))
- Core comparators importable from the top-level package
  (`from stickler import ExactComparator`)
  ([#121](https://github.com/awslabs/stickler/pull/121))

### Fixed

- HTML report rendering and semantic-comparator fallback fixes
- Script injection hardening in the security workflow
  ([#154](https://github.com/awslabs/stickler/pull/154))

## [0.4.0] - 2026-05-20

### Added

- Confidence evaluation tooling: calibration metrics (ECE, Brier score,
  AUROC), `ConfidenceCalculator`, rich-value pattern for carrying confidence
  through the pipeline ([#98](https://github.com/awslabs/stickler/pull/98))
- Weight-aware aggregation in `BulkStructuredModelEvaluator`
  ([#124](https://github.com/awslabs/stickler/pull/124))
- `SemanticComparator` accepts `model_id` as a plain string
  ([#116](https://github.com/awslabs/stickler/pull/116))

### Fixed

- Bulk evaluator aggregation fixes ([#124](https://github.com/awslabs/stickler/pull/124))
- Example notebook repairs ([#98](https://github.com/awslabs/stickler/pull/98))

## [0.3.0] - 2026-04-17

### Added

- DocSplit metrics for packet-splitting evaluation
  ([#82](https://github.com/awslabs/stickler/pull/82))
- `StructuredModel` export helpers
  ([#56](https://github.com/awslabs/stickler/pull/56),
  [#107](https://github.com/awslabs/stickler/pull/107))

### Fixed

- Single-page group ordering metric
  ([#95](https://github.com/awslabs/stickler/pull/95))
- Packaging and distribution fixes for PyPI installs
  ([#91](https://github.com/awslabs/stickler/pull/91),
  [#100](https://github.com/awslabs/stickler/pull/100),
  [#101](https://github.com/awslabs/stickler/pull/101))
- `ComparableField` None-default regression
  ([#84](https://github.com/awslabs/stickler/pull/84))

### Changed

- Migrated from conda to [uv](https://docs.astral.sh/uv/) for dependency
  management ([#97](https://github.com/awslabs/stickler/pull/97))

## [0.2.0] - 2026-03-16

### Added

- Document packet splitting metrics
  ([#82](https://github.com/awslabs/stickler/pull/82))
- JSON/model export and import
  ([#56](https://github.com/awslabs/stickler/pull/56))

### Fixed

- Numeric and structured list comparator fix
  ([#83](https://github.com/awslabs/stickler/pull/83))

### Changed

- Major documentation restructure
  ([#86](https://github.com/awslabs/stickler/pull/86))

## [0.1.5] - 2026-02-17

### Added

- Confidence-aware evaluation with AUROC metrics
  ([#54](https://github.com/awslabs/stickler/pull/54))
- LLM-powered semantic comparator via AWS Bedrock
  ([#15](https://github.com/awslabs/stickler/pull/15))
- Bulk evaluator aggregations with streaming support
  ([#74](https://github.com/awslabs/stickler/pull/74))

### Fixed

- Security fixes ([#80](https://github.com/awslabs/stickler/pull/80))

## [0.1.4] - 2025-12-23

### Added

- `field_comparisons` parameter for matches and non-matches

### Removed

- `StructuredModelEvaluator.evaluate()` API

## [0.1.3] - 2025-11-18

Initial public release: structured JSON comparison with configurable
comparators, Hungarian-algorithm list matching, confusion-matrix metrics, and
HTML reporting.

[Unreleased]: https://github.com/awslabs/stickler/compare/v1.1.0...dev
[1.1.0]: https://github.com/awslabs/stickler/compare/v1.0.2...v1.1.0
[1.0.2]: https://github.com/awslabs/stickler/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/awslabs/stickler/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/awslabs/stickler/compare/v0.7.0...v1.0.0
[0.7.0]: https://github.com/awslabs/stickler/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/awslabs/stickler/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/awslabs/stickler/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/awslabs/stickler/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/awslabs/stickler/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/awslabs/stickler/compare/v0.1.5...v0.2.0
[0.1.5]: https://github.com/awslabs/stickler/compare/v.0.1.4...v0.1.5
[0.1.4]: https://github.com/awslabs/stickler/compare/v.0.1.3...v.0.1.4
[0.1.3]: https://github.com/awslabs/stickler/releases/tag/v.0.1.3
