---
title: Promptfoo
---

# Promptfoo

[Promptfoo](https://www.promptfoo.dev/) runs your prompts against test cases. This integration grades their JSON
output field by field, so you can see which field a prompt gets wrong and not only that a row failed.

```bash
pip install stickler-eval
```

## Set it up

You need two files. The first is a JSON Schema for the output. This one says that the invoice ID must match
exactly and counts three times as much as the vendor. A vendor with a similarity below 0.9 scores zero.
[Dynamic models](../../Advanced/dynamic-models.md) lists every setting you can add. Save it as `invoice.schema.json`:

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

The second is the Promptfoo config. `defaultTest` applies the assertion to every test, and each test puts its
reference in `expected`. The `echo` provider returns the prompt as the output, so this example runs offline.
Replace the provider and the prompt with your own. Save it as `promptfooconfig.yaml`:

```yaml
providers: [echo]
prompts: ['{{payload}}']

defaultTest:
  assert:
    - type: python
      value: |
        from stickler.integrations.promptfoo import get_assert
        return get_assert(output, context)
      config:
        schema: invoice.schema.json

tests:
  - vars:
      payload: '{"invoice_id": "A1", "vendor": "Beta"}'
      expected: {invoice_id: A1, vendor: Acme}
  - vars:
      payload: '{"invoice_id": "A1"}'
      expected: {invoice_id: A1, vendor: Acme}
```

Run it from the directory that holds both files:

```bash
promptfoo eval
promptfoo view
```

Both outputs have the right ID and no right vendor, so both score 0.75. The first one passes at the default
threshold of 0.7. The second one fails, because the schema requires a vendor. Its reason says so:

```text
`vendor` is missing; similarity 0.750, recall 0.500, pass at 0.7
```

Promptfoo shows `invoice_id` and `vendor` as metrics, averaged over all the tests with your weights.

## When a row passes

A row passes when all three of these are true:

- The output fits the schema. A missing required field or a value of the wrong type always fails the row.
- The similarity, which is the weighted average of the field scores, reaches the threshold.
- The recall, which is the share of the reference's values that the output filled in, reaches the threshold.

When the reference has no values at all, any value in the output fails the row.

A field that is missing or has the wrong type scores zero, and the other fields keep their own scores. If the
output is not a JSON object, every field scores zero.

A wrong value lowers the similarity but not the recall. In a schema with many optional fields, a few wrong values
can still pass, because the fields that are correctly blank count as matches. Give important fields more weight,
raise the threshold, or watch their metrics. See [Sparse Objects](../Best-Practices/README.md#sparse-objects).

To change the threshold, add it beside the schema:

```text
config:
  schema: invoice.schema.json
  threshold: 0.9
```

## Good to know

- **Python environment.** Promptfoo runs the `python` on your `PATH`. If Stickler is installed somewhere else, set
  `PROMPTFOO_PYTHON` to that interpreter.
- **Schema path.** A relative path starts from the directory where you run `promptfoo`. You can also write the
  schema directly under `schema`.
- **Dates in YAML.** Quote them, as in `expected: {date: "2024-03-15"}`. An unquoted date does not reach Python as
  text.
- **Configuration mistakes.** A missing schema, or a reference that does not fit it, raises an error that says what
  to fix.
- **Formats.** The schema's `format` keyword is not checked.
- **Recursive schemas.** A schema that refers to itself is not supported.
- **Speed.** Promptfoo starts Python again for every row, which takes about half a second. A comparator that loads a
  model, such as `SemanticComparator`, loads it again each time.
