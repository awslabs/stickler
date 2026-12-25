# Promptfoo

Compare an invoice to a reference and chart one metric per top-level field.
The echo provider runs offline. No Python code or API key is needed.

From the Stickler checkout, activate a Python 3.10+ environment and run
`python -m pip install . ./integrations/promptfoo`. The adapter is a separate
distribution. With Promptfoo installed, run the remaining commands from the
directory containing both files below.

## Share one schema

Save as `invoice.schema.json`. The ID must match exactly and carries three
times the vendor's weight. Vendor similarities below 0.9 score zero.

```json
{
  "type": "object",
  "required": ["invoice_id", "vendor"],
  "properties": {
    "invoice_id": {"type": "string", "x-aws-stickler-comparator": "ExactComparator", "x-aws-stickler-weight": 3},
    "vendor": {"type": "string", "x-aws-stickler-threshold": 0.9}
  }
}
```

Save as `promptfooconfig.yaml`. Replace `echo` and the prompt for a real provider.
Keep the reference in `vars.expected`. The assertion accepts a JSON object or
JSON text for both the reference and the provider response. Quote dates in
YAML, for example `expected: {d: "2024-03-15"}`. An unquoted date can reach
Python as an empty object.

```yaml
providers: [echo]
prompts:
  - '{{payload}}'
tests:
  - vars:
      payload: '{"invoice_id":"A1","vendor":"Beta"}'
      expected: {invoice_id: A1, vendor: Acme}
    assert:
      - type: is-json
        value: file://invoice.schema.json
      - type: python
        value: file://stickler_assert.py
        config:
          schema: file://invoice.schema.json
```

Promptfoo 0.123.1 rejects unknown schema keywords by default. For this run,
allow extension keywords so `is-json` can validate the standard constraints
while Stickler reads the [comparison settings](../../Advanced/dynamic-models.md).
This also relaxes unknown-keyword checks for other schemas in the run.

```bash
cp "$(python -m stickler_assert)" ./stickler_assert.py
PROMPTFOO_PYTHON="$(command -v python)" PROMPTFOO_DISABLE_AJV_STRICT_MODE=true promptfoo eval
promptfoo view
```

Look for `invoice_id` (1) and `vendor` (0) in the viewer's named metrics.
Stickler returns 0.75 and passes at the default 0.7 threshold. Promptfoo
averages this with the passing schema check (1), giving 0.875. Remove the
`is-json` assertion for just the Stickler score. The adapter uses Stickler's
model validation, which does not enforce every JSON Schema constraint.

## How a row passes

Both similarity and recall must reach the model's match threshold (default
0.7). When the reference has no values to find, the similarity check still
applies and any false alarm fails the row.

For example, with ten optional fields and two populated reference values,
an empty prediction can score 0.8 from the eight fields absent on both sides.
Recall is zero, so the assertion fails even though the score stays 0.8.
A missing value lowers recall. A wrong value lowers similarity but does
not count as missing. For example, with 20 optional fields and five expected
values, one correct and four completely wrong values can still pass with
similarity 0.8 and recall 1.0. Check the named scores for critical fields.
See [sparse objects](../../Getting-Started/thresholds-and-metrics.md#sparse-objects).

`namedScoreWeights` carries the field weights into Promptfoo. Promptfoo stores
the assertion's field scores and F1 in its component metadata automatically.
Invalid JSON or an output that fails model validation gives every field zero
with its configured weight. This keeps failed rows in metric averages.
Literal field names such as `_id` and `customer.name` remain separate metrics.

Relative schema paths resolve beside `stickler_assert.py`. Keep the script
next to the YAML file when sharing a relative path with `is-json`, or use
an absolute path.
A missing schema or malformed reference raises an error so configuration
mistakes are distinguishable from model failures.

## Cost per row

Prefer deterministic comparators. Promptfoo 0.123.1 starts Python for each
assertion, so a local embedding model could reload on every row. On macOS
arm64 with Python 3.12.15, ten sequential fresh processes per case gave
median wall times of 22 ms for Python alone, 327 ms with `import stickler`,
and 458 ms for Promptfoo's `wrapper.py` calling `get_assert` on this invoice
(including JSON file I/O, excluding Node and provider time). These are
separate measurements. Model-based comparators were not benchmarked.
