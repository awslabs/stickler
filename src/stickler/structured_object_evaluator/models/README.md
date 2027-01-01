# Structured Object Evaluator — Models

Core building blocks for defining evaluatable schemas and comparing two
`StructuredModel` instances field-by-field. `StructuredModel` (a Pydantic
`BaseModel` subclass) is the public entry point; everything else here supports
its `from_json()` ingestion and `compare_with()` comparison pipeline.

## Orientation

**Schema definition**
- `structured_model.py` — `StructuredModel`, the base class users subclass. Owns
  `from_json()` (rich-value unwrapping) and `compare_with()` (delegates to the engine).
- `comparable_field.py`, `field.py`, `comparison_info.py` — field declaration
  (`ComparableField`), per-field comparator/threshold/weight metadata.
- `threshold_rule.py`: the rule a threshold or `match_threshold` must meet
  (a number from 0.0 to 1.0; `as_threshold` converts a `Decimal`, `Fraction`,
  numpy number or 0-d array with `float()`) and the one `ValueError` message
  all three paths raise for it, spelled per path (`PYTHON`, `CONFIG`,
  `SCHEMA`), with where it was set (`location`). The config importer's
  wrappers re-raise it unprefixed (`is_threshold_error`).
- `model_factory.py`, `field_converter.py`, `type_resolver.py` — building models
  from Stickler's compact JSON config.
- `configuration_helper.py` — configuration helpers for comparison and ingestion.
  An unset `clip_under_threshold` on a list of models is resolved when the
  field is read (`model_list_clip`), not stored on the class. That covers a
  forward reference once pydantic has resolved it, and `List[Union[A, B]]`,
  `Sequence[A]`, `List[Optional[A]]` and `List[Annotated[A, ...]]`.
  `explain()`, `to_json_schema()`, `to_stickler_config()` and the list scorer
  all ask that function.
- `json_schema_importer.py`, `json_schema_field_converter.py` — two-stage JSON
  Schema import. The maintained `json-schema-to-pydantic` library resolves
  standard schema types, references, combiners, and constraints.
  `_prepare_schema` first rewrites what that library cannot read, such as
  `["object", "null"]`. It rewrites schemas only, never a map of fields or a
  value such as a default. `JsonSchemaImporter` then uses the parsed types to
  choose comparators and adapts nested models to `StructuredModel`. Evaluation
  annotations stay permissive so malformed predictions reach the comparator
  instead of raising during model construction. The converter retains the
  public compatibility entry point and the inverse field-export helpers. A
  field type those helpers cannot map is written as a string, with a
  `UserWarning` naming the model, field and type when a string field rejects
  some of its values (`string_accepts_every_value`).
- `scoreable_number.py`: the validator that keeps a non-numeric string in a
  numeric field of a schema- or config-built class, so `"N/A"` is scored rather
  than rejected, and the serializer that dumps it as a string.
  `FieldInfo.annotation` stays `float` or `int`, or `Optional` of one; the
  serializer sits in `FieldInfo.metadata`.
- `optional_annotation.py` — the single source for destructuring a type
  annotation: union arms in every spelling (`Optional[T]`, `Union[T, None]`,
  `T | None`) and `Annotated` unwrapping. Ask through it rather than rebuilding
  the checks; `get_origin` answers differently per spelling and each hand-rolled
  copy has gotten one wrong.

**Comparison pipeline**
- `comparison_engine.py` — `ComparisonEngine`, the orchestrator behind
  `compare_with()`. Runs a single recursive traversal, then layers on confusion
  matrix, non-matches, field comparisons, and optional metrics. Structured-list
  reporting reuses accepted child traversals from the standard `compare_with`
  implementation. `reporting_context.py` keeps pairings and scorer verdicts in
  operation-local side maps, separate from public results; child traversals are
  retained only when a report needs them. Both collectors share the model's
  fallback matching settings for direct calls and custom overrides, which keep
  their existing call signatures. Helper hooks receive new optional metadata
  only when they declare the parameter by name; a forwarding `**kwargs` wrapper
  keeps its original arguments. Legacy hooks and custom non-match formatters
  retain their own matching/formatting behavior rather than the built-in cache
  guarantees. Nested field rows use the scored metrics to
  classify matches instead of applying an element threshold to a list average.
- `comparison_dispatcher.py`, `field_comparator.py`,
  `primitive_list_comparator.py`, `structured_list_comparator.py`,
  `hungarian_helper.py` — dispatch and per-type comparison, including Hungarian
  matching for lists. A `None` (or NaN) element is absent
  (`NullHelper.is_absent_element`): the comparators drop it before matching
  (`NullHelper.present`), `HungarianHelper` matches only present elements and
  returns original indices, and the reporting helpers skip it. Whether a list
  holds models is read from its first present element
  (`NullHelper.first_present`), not from `[0]` of the raw list (#386, #322). The rule is in
  `docs/docs/Advanced/classification-logic.md`, "`None` elements in a list".
  Two elements that can never match, such as models of different classes, are
  named by `is_refused_pair` (`hungarian_helper.py`): the matcher scores them 0.0
  and every reader counts one FD, whatever the threshold. A list holding plain
  models or scalars beside `StructuredModel`s (`mixes_model_kinds`, #685) goes
  to `structured_list_comparator.py` in any element order.
  A new pair-level warning must go through `warn_if_kept()`
  (`stickler/utils/pair_warnings.py`), so the matcher emits it only for a pair it
  keeps.
- `field_comparison_collector.py` / `field_comparison_helper.py` — produce the
  `field_comparisons` rows (each carries a GT-side `expected_key` and a
  prediction-side `actual_key`, which diverge for reordered list items). For
  accepted `List[StructuredModel]` pairs on the standard `compare_with` path,
  `field_comparison_helper.py` delegates to `FieldComparisonCollector` so raw
  scores and nested lists or objects expand the same way as at top level.
- `non_match_collector.py`, `null_helper.py`, `result_helper.py`,
  `evaluator_format_helper.py` — result shaping. Evaluator-format output
  carries `non_matches` only with `document_non_matches=True`, as the default
  dict does, so a missing key means "not collected" and `[]` "none found".
  An FD field record honors the dispatcher's `not_comparable` verdict in its
  reason; only a compared pair gets a threshold-comparison reason.

**Metrics**
- `derived_metrics_calculator.py`, `aggregate_metrics_calculator.py`,
  `metrics_helper.py`, `threshold_helper.py` — confusion-matrix and derived/
  aggregate metric rollups.
- `unopened_counts.py`: the values of list items and objects whose fields were
  not compared (missing, extra or rejected). A node carries them as `unopened`
  until `AggregateMetricsCalculator` adds them to `aggregate` and drops the key.
- `rich_value_helper.py` — unwraps the Rich Value Pattern
  (`{"_value": ..., "_confidence": ..., "_bbox": ...}`) during `from_json()`,
  returning `(data, confidences, extras)`.
- `post_comparison_accumulator.py` — `PostComparisonAccumulator`, the interface
  for bulk metric accumulators consumed by `BulkStructuredModelEvaluator`.
- `_keyed_pairs_accumulator.py` — `_KeyedPairsAccumulator`, the shared state
  handling (reset, serialization, load, merge) for accumulators keyed by field
  path. Private: the two metric sub-packages below both subclass it.

## Metric sub-packages

Pluggable post-comparison metrics live in their own packages, each with a
calculator (the math) and a `PostComparisonAccumulator` (bulk aggregation):

- `confidence/` — confidence calibration metrics (AUROC, Brier, ECE, ...).
- `bbox/` — bounding-box localization via mean Average Precision (mAP).

Both consume metadata extracted by `rich_value_helper.py` and plug into bulk
evaluation through `post_comparison_accumulator.py`.
