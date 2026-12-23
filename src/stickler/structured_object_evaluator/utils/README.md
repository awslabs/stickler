# Evaluation utilities

`pretty_print.py` renders evaluation summaries, confusion matrices and non-matches.
File output disables terminal colors and uses the same rendering path as stdout.
Output-file open errors are reported to the caller's stdout; rendering errors
propagate after stdout is restored.

```python
from stickler.structured_object_evaluator.utils.pretty_print import print_confusion_matrix

results = ground_truth.compare_with(
    prediction, include_confusion_matrix=True, evaluator_format=True
)
print_confusion_matrix(
    results,
    field_filter="transactions",      # regex on top-level field names
    sort_by="f1",
    nested_detail="detailed",          # "minimal", "standard" (default) or "detailed"
    output_file="metrics.txt",
)
```

`include_confusion_matrix=True` is required: without it the printer reports that
the results hold no confusion matrix.

The remaining utilities calculate ANLS and key scores, compare JSON data and
validate JSON schemas.
