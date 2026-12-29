# stickler.integrations.promptfoo

`get_assert(output, context)`, a Promptfoo Python assertion that grades JSON output
field by field. `assertion.py` holds the whole adapter. It needs no extra: Promptfoo
is a Node tool that starts Python, and `jsonschema` is already a core dependency.

- Two checks run on the user's one schema. `_problems` validates the output with
  `jsonschema` and decides whether it is valid. The Stickler model scores it, and is
  built with every `required` removed (`_schema`), so a missing field scores as missing
  instead of stopping the comparison.
- `_usable` removes values the model cannot hold and scores the rest. A top-level field
  removed whole is set to 0, because a reference that is blank there would score it 1.
- `_key` encodes field names that contain a dot (Stickler's path separator) or start
  with an underscore (reserved by Pydantic). `_values` applies the same names to the
  data, through every `$ref` and union branch. Results use the original names.
- A bad output returns a failing grade. A bad schema, threshold or reference raises.
- Reasons never repeat a value from the output or the reference.
- `namedScoreWeights` must be camelCase: Promptfoo does not map its snake_case name.

Contract tests: `tests/integrations/test_promptfoo.py`. Guide:
`docs/docs/Guides/Integrations/promptfoo.md`.
