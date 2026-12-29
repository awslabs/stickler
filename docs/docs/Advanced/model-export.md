---
title: Model Export
description: "Export a model to JSON Schema or Stickler configuration, and load it again."
---

# Model Export

Stickler provides three methods for exporting model schemas. Two support round-trip serialization (export then re-import); the third is for runtime introspection only.

## Export Methods at a Glance

| Method | Format | Round-trip | Import via | Best for |
|--------|--------|-----------|------------|----------|
| `to_json_schema()` | JSON Schema + `x-aws-stickler-*` | Yes | `from_json_schema()` | Interoperability, OpenAPI |
| `to_stickler_config()` | Custom Stickler JSON | Yes | `model_from_json()` | Hand-editing, version control |
| `model_json_schema()` | Pydantic JSON Schema | No | N/A | API docs, LLM tool specs, runtime inspection |

!!! warning "Round-trip limitation for `from_pydantic()` models"
    The exported config carries each field's comparator, threshold, and weight,
    but not the wire-normalizers that let the in-memory class accept
    `model_dump()` output directly. Feed a rebuilt class JSON-form values
    (`model_dump(mode="json", by_alias=False)`), and note that `dict` and `set` fields do not
    survive the round-trip at all: re-declare those explicitly on the rebuilt
    class, or edit inference by hand-authoring the field instead.

## Common Workflow: Export, Customize, Re-import

```python
from stickler import (
    ComparableField,
    LevenshteinComparator,
    NumericComparator,
    StructuredModel,
)

class Product(StructuredModel):
    name: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.8, weight=2.0, default=...
    )
    price: float = ComparableField(
        comparator=NumericComparator(), threshold=0.95, default=...
    )

# Export the configuration as written
config = Product.to_stickler_config()

# Customize
config["fields"]["name"]["threshold"] = 0.9
config["fields"]["name"]["weight"] = 3.0

# Re-import
CustomProduct = StructuredModel.model_from_json(config)
```

This is useful for starting with sensible defaults and then tuning thresholds, sharing configurations across teams, or A/B testing comparison strategies.

Both round-trip methods are also reachable from a plain Pydantic `BaseModel` by converting first with `StructuredModel.from_pydantic(Model).to_json_schema()`. `from_pydantic()` infers a comparator and threshold per field from the Python type and field name, whereas `Model.model_json_schema()` gives you the shape with none of the `x-aws-stickler-*` extensions. See [Choosing a Configuration Path](../Getting-Started/choosing-a-configuration-path.md).

## to_json_schema()

Exports a standard JSON Schema document with `x-aws-stickler-*` extensions. Compatible with JSON Schema tooling and validators.

```python
schema = Product.to_json_schema()
```

**Output:**

```json
{
  "type": "object",
  "x-aws-stickler-model-name": "Product",
  "properties": {
    "name": {
      "type": "string",
      "x-aws-stickler-comparator": "LevenshteinComparator",
      "x-aws-stickler-comparator-config": {"normalize": true},
      "x-aws-stickler-threshold": 0.8,
      "x-aws-stickler-weight": 2.0,
      "x-aws-stickler-clip-under-threshold": true
    },
    "price": {
      "type": "number",
      "x-aws-stickler-comparator": "NumericComparator",
      "x-aws-stickler-threshold": 0.95,
      "x-aws-stickler-weight": 1.0,
      "x-aws-stickler-clip-under-threshold": true
    }
  },
  "required": ["name", "price"],
  "x-aws-stickler-match-threshold": 0.7
}
```

The export is complete, not minimal: every field carries its weight, clip flag, and comparator
configuration even where those were left at their defaults, and the root carries its match
threshold. `price` has no `x-aws-stickler-comparator-config` only because
`NumericComparator()` was constructed with no arguments to record. See
[Optional fields and `null`](dynamic-models.md#optional-fields-and-null) for how `Optional` and
required fields export and re-import.

### Which fields are required

Pass `default=...` to make a `ComparableField()` required. With no default, a missing field is `None`
and scores as missing, and `to_json_schema()` leaves the field out of `required`:

```python
class Doc(StructuredModel):
    a: str = ComparableField()
    b: str = ComparableField(default=...)

Doc.to_json_schema()["required"]      # ['b']
Doc.model_json_schema()["required"]   # ['a', 'b']
```

`model_json_schema()`, the schema an agent framework sends to a model, goes by the annotation
instead: every field that is not `Optional` and has no default other than `None` is required. A bare
annotation such as `name: str` is required in both schemas.

## to_stickler_config()

Exports a concise Stickler-specific format that is easy to read and edit by hand.

```python
config = Product.to_stickler_config()
```

**Output:**

```json
{
  "model_name": "Product",
  "fields": {
    "name": {
      "type": "str",
      "comparator": "LevenshteinComparator",
      "comparator_config": {"normalize": true},
      "threshold": 0.8,
      "weight": 2.0,
      "clip_under_threshold": true,
      "required": true
    },
    "price": {
      "type": "float",
      "comparator": "NumericComparator",
      "threshold": 0.95,
      "weight": 1.0,
      "clip_under_threshold": true,
      "required": true
    }
  },
  "match_threshold": 0.7
}
```

The same completeness applies here, and `required` is explicit per field rather than collected into a list as JSON Schema does.

## model_json_schema()

Inherited from Pydantic. Describes the model's *shape* only: no comparison configuration is emitted, so the output matches what an equivalent plain `BaseModel` would produce. That is what makes a configured `StructuredModel` usable directly as an LLM structured-output schema.

This method is **not** round-trip compatible. Use `to_json_schema()` or `to_stickler_config()` when you need the configuration back.

Feeding its output to `from_json_schema()` parses without error, but the rebuilt model is named `DynamicModel` and every field carries default comparators, thresholds, and weights because the shape alone does not describe them. A field configured with `ExactComparator` at threshold `1.0` and weight `3.0` comes back as `LevenshteinComparator` at `0.5` and `1.0`, so it scores differently while raising nothing to tell you.

```python
schema = Product.model_json_schema()
# schema["properties"]["name"]["type"]  -> "string"

# For comparison configuration, read the field or use the export methods:
Product.model_fields["name"].json_schema_extra  # carries the config
Product.to_json_schema()                        # x-aws-stickler-* extensions
```

## Nested Models and Lists

Both round-trip methods handle nested `StructuredModel` classes and `List[StructuredModel]` fields recursively:

```python
from typing import List

class LineItem(StructuredModel):
    match_threshold = 0.8
    product: str = ComparableField(default=...)
    quantity: int = ComparableField(default=...)

class Order(StructuredModel):
    order_id: str = ComparableField(threshold=1.0, default=...)
    items: List[LineItem] = ComparableField(default=...)

# JSON Schema export includes the LineItem schema under "items"
schema = Order.to_json_schema()

# Stickler config includes LineItem fields under items.fields
config = Order.to_stickler_config()
```

A `ComparableField()` with no comparator is `LevenshteinComparator` at `0.5` on any scalar type, so `config["fields"]["items"]["fields"]["quantity"]` exports as:

```json
{
  "type": "int",
  "comparator": "LevenshteinComparator",
  "comparator_config": {"normalize": true},
  "threshold": 0.5,
  "weight": 1.0,
  "clip_under_threshold": true,
  "required": true
}
```

## What Does Not Round-Trip

Not every Python type or field option survives export and re-import unchanged:

| Field type or option | JSON Schema export | Config export | Re-imports as | Scores the same? |
|---|---|---|---|---|
| Plain `BaseModel` or `List[BaseModel]` | `{"type": "object"}` | `"dict"` or `"List[dict]"` | `dict` or `List[dict]` without field coercion | Yes, except inside a nested list |
| `List[Dict[str, T]]` / `List[Mapping[...]]` | `{"type": "object"}` items | `"List[Dict]"` (from `from_pydantic()`: `"List[Any]"`) | `List[dict]` / `List[Dict]` (JSON Schema rejects non-mappings) | Yes, when inputs are mappings |
| `Dict[K, V]` | `{"type": "object"}` with `additionalProperties` | `"Dict[K, V]"` or `"dict"` | `dict` (JSON Schema) or `Dict` (config) | Yes, without value coercion in JSON Schema |
| Fixed-length `Tuple[...]` (e.g. `Tuple[float, float]`) | `array` with `prefixItems`, `minItems`, `maxItems` | Typing string for scalar/nested tuples, else `"tuple"` | `Tuple` (models/mappings inside become `dict`) | Yes |
| Variable-length `Tuple[int, ...]`, bare `tuple`, or `Tuple[Decimal, int]` | `"string"` (warns) | `"Tuple[int, ...]"` or `"tuple"` | `str` (JSON Schema) or `Tuple` (config; `...` only as 2nd of 2 args) | Config: yes. JSON Schema: rejects tuples |
| `List[List[T]]` | Nested arrays (warns when `T` holds a model) | `"List[List]"` (warns when `T` holds a model) | Nested list without inner element type | Yes for primitives; models (directly or inside a mapping) rebuild as `dict` and may score differently |
| `Union` with a model arm, or `List[List[StructuredModel]]` | Raises `ValueError` | Raises `ValueError` | Cannot export (declare one model type, wrap the inner list in its own `StructuredModel`, or omit the field) | N/A |
| `Union` / `List[Union[int, str]]` (built-in scalars) | `type` list or `anyOf` (e.g. `["integer", "string"]`) | `"List[Union[int, str]]"` (scalar `Union[int, str]` exports as `"str"`, warns) | `Union[int, str]` / `List[Union[int, str]]` (`union_mode` resets to smart) | Yes (except scalar `Union` in config) |
| `Union[Dict, str]` / `List[Union[Dict, str]]` (with mapping or list arm) | `anyOf` (no warning) | `"str"` (warns); in a list, `"List[Union]"` (warns; re-import rejects) | JSON Schema: same union. Config: `str` | JSON Schema: yes. Config: no |
| `Union` with tuple arm, unmapped arm, or `List[Model]` arm (`Union[List[Card], str]`) | `"string"` (warns) | `"str"` (warns); in a list, `"List[Union]"` (warns; re-import rejects) | `str` / `List[str]` (JSON Schema); `str` (config) | No |
| Unmapped scalar types (`Decimal`, `UUID`, `date`, `datetime`, `Set`, `bytes`, `IntEnum`, `Any`) | `"string"` (warns) | `"str"` (warns; `List[Decimal]` etc. warn and fail on re-import) | `str` (rejects values that are not strings) | No: non-strings are rejected; `Union` of string enums compares values instead of enum names |
| `Optional` with empty `[]` or `{}` default | Dict: nullable; List: `{"type": "array", "default": []}` (no `null`) | Omits empty default | JSON Schema list: `[]`; Config: nullable with `None` default (`model_dump(mode="json")` shows `null`) | Yes (`None` scores like `[]` or `{}`) |
| `Optional` with non-empty default (`[1]`, `""`) or required `Optional` | Preserves `null` (list/mapping keeps default; scalar drops default) | Writes `Optional[...]` or `optional_structured_model` (required `Optional[List[Model]]` exports `list_structured_model` with `required: true` and warns) | Nullable (`None` accepted), except required `Optional[List[Model]]` in config | Yes (except required `Optional[List[Model]]` in config) |
| Non-`Optional` scalar with literal default (`count: int = 3`) | Drops default | Writes default | JSON Schema: `None` default; Config: keeps default | Depends on whether `None` is expected |
| `Model`, `List[Model]`, or mapping field with a default or custom `default_factory` holding a model (e.g. `Sub(v="a")`, `[Sub(v="a")]`, `lambda: [Sub(v="a")]`) | Omits default (warns) | Omits default (warns; plain-model and mapping literal defaults currently keep the instance and fail `json.dumps()`) | `Optional` with `None` default | No: omitting the field scores differently against a non-`None` ground truth |
| `List[Model]` with non-empty tuple holding a model (e.g. `(Sub(v="a"),)`) | Omits default (warns) | Omits default (warns) | `Optional` with `None` default | Yes |
| `default_factory` other than `list`, `dict`, or `set` (or on scalar-exported `Set`) | Omits default | Omits default | `None` default | Depends on whether `None` is expected |

- **String enums and `Literal` of strings:** `str`-valued `Enum` and `Literal` fields re-import as `str` without warning, though `Union[A, B]` of two string enums scores `A.X` vs `B.X` as `1.0` after re-import instead of `0.0` (because the original `ExactComparator` compares `"A.X"` vs `"B.X"`).
- **`Optional` inside `Annotated`:** Both `List[Annotated[Optional[Dict], ...]]` and `Optional[Annotated[...]]` preserve their `null` (`["object", "null"]` in JSON Schema and `List[Optional[...]]` in Stickler config).

## Round-Trip Check

Exporting and re-importing preserves the schema and field configuration:

```python
FromSchema = StructuredModel.from_json_schema(Product.to_json_schema())
FromConfig = StructuredModel.model_from_json(Product.to_stickler_config())

assert FromSchema.to_json_schema()["properties"] == Product.to_json_schema()["properties"]
assert FromConfig.to_stickler_config()["fields"] == Product.to_stickler_config()["fields"]
```

A field that sets `required_match` exports it as `"x-aws-stickler-required-match": true` or `"required_match": true`. Other fields leave the key out.

## Saving and Loading

```python
import json

# Save
with open("product_schema.json", "w") as f:
    json.dump(Product.to_json_schema(), f, indent=2)

# Load
with open("product_schema.json") as f:
    schema = json.load(f)
LoadedProduct = StructuredModel.from_json_schema(schema)
```

## See Also

- [Dynamic Model Creation](dynamic-models.md) -- the import side (`from_json_schema`, `model_from_json`)
