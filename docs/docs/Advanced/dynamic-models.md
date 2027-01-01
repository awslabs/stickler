---
title: Dynamic Model Creation
description: "Create models at runtime from JSON Schema, Stickler configuration or a Pydantic model."
---

# Dynamic Model Creation

Stickler can create `StructuredModel` classes at runtime from JSON configuration, enabling model definition without writing Python class code. This is useful for configuration-driven evaluation, A/B testing of comparison strategies, and integration with external systems that produce JSON Schema.

## Three Creation Methods

| Method | Input Format | Infers comparators? | Best For |
|--------|-------------|---------------------|----------|
| `from_pydantic()` | A Pydantic `BaseModel` class | Yes, from the Python type *and* the field name | You already have a model and want sensible defaults |
| `from_json_schema()` | Standard JSON Schema with `x-aws-stickler-*` extensions | From structure, never names (a plain `string` becomes Levenshtein at `0.5`) | Interoperability, external tooling, config files |
| `model_from_json()` | Custom Stickler JSON configuration | Only on request (a primitive field without a `comparator` is an error unless you set `infer_unspecified_fields` or `"comparator": "auto"`) | Concise hand-edited configs |

All three produce fully functional `StructuredModel` classes with comparison capabilities, nested hierarchies, custom comparators, and Hungarian matching for lists. They differ only in how much you have to say.

The two inferring methods do not agree with each other, and the gap is wide enough to change a score: see [How the defaults diverge from inference](#how-the-defaults-diverge-from-inference) before picking one.

## Method 1: From a Pydantic Class

When the model already exists in Python, `from_pydantic()` builds the evaluator from it (no schema, no config, no comparators named anywhere):

```python
from typing import Optional
from pydantic import BaseModel
from stickler import StructuredModel

class Product(BaseModel):
    sku: str
    name: str
    price: float
    notes: Optional[str] = None

Model = StructuredModel.from_pydantic(Product)   # class is named ProductEval
```

Each field is given a comparator and threshold from its type and its name:

| Field | Inferred | Why |
|-------|----------|-----|
| `sku` | `ExactComparator` @ 1.0 | identifier token: a SKU differing in case may be a different SKU |
| `name` | `LevenshteinComparator` @ 0.85 | name token: tolerates typos, not substitutions |
| `price` | `NumericComparator` @ 0.95 | `float` with a relative tolerance |
| `notes` | `FuzzyComparator` @ 0.6 | free-text token: word order should not matter |

Instances compare like any other `StructuredModel`, and `stickler.evaluate(gt, pred)` reaches the same inference without building the class yourself. Use `to_json_schema()` on the result to export those decisions as a schema (the bridge between this method and Method 2):

```python
Model.to_json_schema()   # comparators, thresholds, ["string", "null"] for Optional
```

---

## Method 2: JSON Schema

Recommended when your configuration lives outside Python: a file under version control, a value fetched at runtime, or a schema produced by another system. If your starting point is a Pydantic class already in the codebase, use `from_pydantic()` (Method 1) and skip writing a schema at all.

### Basic Example

```python
import stickler
from stickler import StructuredModel

product_schema = {
    "type": "object",
    "x-aws-stickler-model-name": "Product",
    "properties": {
        "name": {
            "type": "string",
            "x-aws-stickler-comparator": "LevenshteinComparator",
            "x-aws-stickler-threshold": 0.8,
            "x-aws-stickler-weight": 2.0
        },
        "price": {
            "type": "number",
            "x-aws-stickler-comparator": "NumericComparator",
            "x-aws-stickler-threshold": 0.95
        },
        "in_stock": {
            "type": "boolean"
        }
    },
    "required": ["name", "price"]
}

Product = StructuredModel.from_json_schema(product_schema)

gt = Product(name="Laptop", price=999.99, in_stock=True)
pred = Product(name="Laptop Pro", price=999.99, in_stock=True)

result = stickler.evaluate(gt, pred)
```

### Nested Objects and Arrays

Nested JSON Schema objects become nested `StructuredModel` classes automatically. Arrays of objects use Hungarian matching:

```python
order_schema = {
    "type": "object",
    "x-aws-stickler-model-name": "Order",
    "properties": {
        "order_id": {
            "type": "string",
            "x-aws-stickler-comparator": "ExactComparator"
        },
        "customer": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "x-aws-stickler-threshold": 0.8},
                "email": {"type": "string", "x-aws-stickler-comparator": "ExactComparator"}
            }
        },
        "line_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "product": {"type": "string", "x-aws-stickler-threshold": 0.8},
                    "quantity": {"type": "integer"},
                    "price": {"type": "number", "x-aws-stickler-threshold": 0.95}
                },
                "required": ["product", "quantity", "price"]
            }
        }
    },
    "required": ["order_id"]
}

Order = StructuredModel.from_json_schema(order_schema)
```

### Complete example

This invoice schema sets a comparator, a threshold and a weight for each field. Save it as `invoice_schema.json`:

```json
{
  "type": "object",
  "x-aws-stickler-model-name": "Invoice",
  "x-aws-stickler-match-threshold": 0.75,
  "description": "Invoice extraction schema with business-aligned comparison",
  "properties": {
    "invoice_id": {
      "type": "string",
      "description": "Unique invoice identifier - must be exact",
      "examples": ["INV-2024-001", "INV-2024-002"],
      "x-aws-stickler-comparator": "ExactComparator",
      "x-aws-stickler-threshold": 1.0,
      "x-aws-stickler-weight": 3.0,
      "x-aws-stickler-clip-under-threshold": true
    },
    "customer_name": {
      "type": "string",
      "description": "Customer's full name - allow minor typos",
      "examples": ["John Smith", "Acme Corporation"],
      "x-aws-stickler-comparator": "LevenshteinComparator",
      "x-aws-stickler-threshold": 0.8,
      "x-aws-stickler-weight": 1.5,
      "x-aws-stickler-clip-under-threshold": false
    },
    "total_amount": {
      "type": "number",
      "description": "Total invoice amount in USD - critical for billing",
      "examples": [1234.56, 99.99],
      "x-aws-stickler-comparator": "NumericComparator",
      "x-aws-stickler-comparator-config": {"absolute_tolerance": 0.01},
      "x-aws-stickler-weight": 2.5,
      "x-aws-stickler-clip-under-threshold": false
    },
    "line_items": {
      "type": "array",
      "description": "Individual line items - uses Hungarian matching",
      "items": {
        "type": "object",
        "properties": {
          "description": {
            "type": "string",
            "description": "Item description",
            "x-aws-stickler-comparator": "FuzzyComparator",
            "x-aws-stickler-threshold": 0.7,
            "x-aws-stickler-weight": 1.0
          },
          "quantity": {
            "type": "integer",
            "description": "Item quantity",
            "x-aws-stickler-comparator": "NumericComparator",
            "x-aws-stickler-threshold": 1.0,
            "x-aws-stickler-weight": 1.2
          },
          "unit_price": {
            "type": "number",
            "description": "Price per unit",
            "x-aws-stickler-comparator": "NumericComparator",
            "x-aws-stickler-comparator-config": {"absolute_tolerance": 0.01},
            "x-aws-stickler-weight": 1.5
          }
        },
        "required": ["description", "quantity", "unit_price"]
      }
    },
    "internal_notes": {
      "type": "string",
      "description": "Internal processing notes - low priority",
      "x-aws-stickler-comparator": "FuzzyComparator",
      "x-aws-stickler-threshold": 0.5,
      "x-aws-stickler-weight": 0.2,
      "x-aws-stickler-clip-under-threshold": false
    }
  },
  "required": ["invoice_id", "customer_name", "total_amount", "line_items"]
}
```

Then build the model from it and score a prediction:

```python
import json
import stickler
from stickler import StructuredModel

# Load schema
with open('invoice_schema.json') as f:
    schema = json.load(f)

# Create model class
Invoice = StructuredModel.from_json_schema(schema)

# Load test data
ground_truth = Invoice(**{
    "invoice_id": "INV-2024-001",
    "customer_name": "Acme Corporation",
    "total_amount": 1250.00,
    "line_items": [
        {"description": "Widget A", "quantity": 10, "unit_price": 50.00},
        {"description": "Widget B", "quantity": 5, "unit_price": 100.00}
    ],
    "internal_notes": "Processed by system A"
})

prediction = Invoice(**{
    "invoice_id": "INV-2024-001",
    "customer_name": "ACME Corp",  # Variation
    "total_amount": 1250.00,
    "line_items": [
        {"description": "Widget B", "quantity": 5, "unit_price": 100.00},  # Reordered
        {"description": "Widget A", "quantity": 10, "unit_price": 50.00}   # Reordered
    ],
    "internal_notes": "Processed by system B"  # Different
})

# Compare
result = stickler.evaluate(ground_truth, prediction)

print(f"Overall Score: {result.overall_score:.3f}")  # 0.919
print(f"Invoice ID: {result.field_scores['invoice_id']:.3f}")  # 1.000 - exact
print(f"Customer: {result.field_scores['customer_name']:.3f}")  # 0.562 - below its 0.8 threshold, unclipped because clip is false
print(f"Line Items: {result.field_scores['line_items']:.3f}")  # 1.000 - reordered, still matched
```

### JSON Schema Extension Reference

The `x-aws-stickler-*` extensions control comparison behavior on each property:

| Extension | Type | Default | Purpose | Example |
|-----------|------|---------|---------|---------|
| `x-aws-stickler-comparator` | string | Type-dependent | Comparison algorithm. On an object with `properties`, which is scored field by field, it has no effect except for a threshold it names, and warns; set it on the properties inside | `"LevenshteinComparator"` |
| `x-aws-stickler-comparator-config` | object | `{}` | Keyword arguments for the comparator. On an object with `properties` only its `threshold` is read; on an array of models nothing is. Every key not read warns. A `threshold` the field adopts must be a number from 0.0 to 1.0, or the import raises | `{"threshold": 0.9}` |
| `x-aws-stickler-threshold` | number (0.0--1.0) | see below | Match threshold (0.0--1.0). Ignored on an array of objects with `properties`; set the element's `x-aws-stickler-match-threshold`. | `0.8` |
| `x-aws-stickler-weight` | number (> 0.0) | 1.0 | Field importance weight | `2.0` |
| `x-aws-stickler-clip-under-threshold` | boolean | `true`; `false` on a free-form object, an array of them, or an array of models | Zero out scores below threshold. Defaults to `false` on a free-form object or an array of them, so a comparator such as `ANLSStarComparator` keeps its partial credit; the default `ExactComparator` scores each object `0.0` or `1.0`, so clipping does not change them. Also defaults to `false` on an array of models, where `true` scores an item below the element class's `x-aws-stickler-match-threshold` `0.0` | `true` |
| `x-aws-stickler-required-match` | boolean | `false` | Veto the pair when objects in an array are matched and this property does not meet its threshold. See [`required_match`](../Guides/Evaluation/README.md#how-each-parameter-affects-scoring) | `true` |
| `x-aws-stickler-model-name` | string | `"DynamicModel"` | Class name (object-level). A nested object typed `"object"` that does not set it takes its `title` or definition name, made a valid class name: `Box 12 entry` gives `Box12Entry` | `"Invoice"` |
| `x-aws-stickler-match-threshold` | number (0.0--1.0) | 0.7 | Hungarian match threshold (object-level) | `0.75` |
| `x-aws-stickler-infer-unspecified` | boolean | `false` | Infer comparators for properties that name none (object-level). See [Inferring unspecified fields](#inferring-unspecified-fields) | `true` |

The object-level keys configure the class an object with `properties` generates. On anything
else, such as a free-form `{"type": "object"}`, a mapping, a scalar or an `allOf`, on a property,
`items` or an `anyOf`/`oneOf` arm, they raise.

A nested object typed `["object", "null"]` or `["object"]` reads the same keys as one
typed `"object"`.
Beside a `$ref`, `["object", "null"]` or `["array", "null"]` builds what `"object"` or
`"array"` builds there, and fails to import where that does. The root must be
`"object"`: it is the document being scored, so a nullable root (or a root
`anyOf`/`oneOf`, or a root `$ref` to either) raises.

A `$defs` (or `definitions`) entry is a type, not a property. A definition with
`properties` generates a class, and its object-level keys configure that class for every
property, `items` or `anyOf`/`oneOf` arm that `$ref`s it. Field-level keys describe one
use of that type, so they go on the referencing property: beside the `$ref`, or beside the
`anyOf`/`oneOf`/`allOf` when the `$ref` is one of its arms (for `allOf`, only an object
with `properties`, directly or through an alias, where it and each alias hop to it are typed
`"object"` or untyped: a one-arm `allOf` of anything else fails to import). Inside a
definition they raise, as a misspelled key does. When the definition is an array's `items`, or an arm of them, they go
on the array property, which for an array of objects reads only `x-aws-stickler-weight`;
the elements pair by the definition's `x-aws-stickler-match-threshold`. The root is not a
field, so a definition used as the root reads none. Any other definition (a scalar, an array, a
combiner, an alias, a mapping) generates no class, so it accepts neither set. For example:

```python
{
    "type": "object",
    "properties": {
        "billing": {"$ref": "#/$defs/Address", "x-aws-stickler-weight": 2.0},
        "shipping": {"$ref": "#/$defs/Address"}
    },
    "$defs": {
        "Address": {
            "type": "object",
            "x-aws-stickler-match-threshold": 0.8,
            "properties": {"street": {"type": "string"}}
        }
    }
}
```

A definition that no `$ref` reaches builds nothing, so its own keys are not checked. Its
properties and other nested schemas still are, and so are the contents of whatever its
`$ref`s point to. A `$ref` to one node of an entry, such as
`#/$defs/Wrap/properties/inner`, builds only that node, and the rest of the entry builds
nothing in the same way. Only a `$defs` or `definitions` keyword of the root, or of a schema
nested in it through schema keywords, holds definitions. One under `components`, inside an
`x-*` key or a data keyword such as `default`, or a property named so, holds none.

Object-level keys also raise at three positions where no class reads them. Beside a `$ref`
(except at the root), the class is built from the target, so they go on the target. An
`allOf` arm (inline or `$ref`) is merged into one class that nothing configures, and a root
`$ref` builds the root class, which reads the keys beside that `$ref`; these two raise only
if no other position builds the same object (a `$ref` under `not`, `additionalProperties`
or `if` builds nothing). This includes an object-typed property at these positions, such
as `{"type": "object", "$ref": "#/$defs/Row", "x-aws-stickler-match-threshold": 0.93}` or a
property that only a root `"$ref": "#/$defs/Wrap/properties/inner"` reaches. The same
holds inside any `$ref` target that a position building a class references, wherever it
sits, for example under `#/components/schemas/...`, or under `not`, `then`,
`additionalProperties` or an `x-*` key in a `$defs` entry.

A `$ref` target that is not a whole entry has the keys beside its own `$ref` checked only on
a property or `items` node anywhere in a `$defs` entry, outside an `x-*` key, such as
`#/$defs/List/items` or `#/$defs/W/not/items`. Elsewhere they are dropped: at the top of
another node of an entry (`#/$defs/W/not`), under an `x-*` key, and outside `$defs`
(`#/components/R`).

#### Default comparators and thresholds

`format`, `enum` and `const` change the default. Field names change it only with inference on. Read the result with `to_json_schema()`, not `model_fields`.

| Property | Default Comparator | Default Threshold |
|------------------|-------------------|-------------------|
| `string` | LevenshteinComparator | 0.5 |
| `number` / `integer` | NumericComparator | 0.5 |
| `boolean` | ExactComparator | 0.5 |
| `string` + `format: date` | DateComparator | 1.0 |
| `string` + `format: date-time` | DateComparator | 1.0 |
| `string` + `format: time` | ExactComparator | 1.0 |
| `string` + `format: uri` | ExactComparator | 1.0 |
| `string` + `format: uuid` | ExactComparator | 1.0 |
| `string` + `enum: [...]` | ExactComparator | 1.0 |
| `const` | ExactComparator | 1.0 |
| `array` (objects) | Hungarian matching | 0.5, pairing elements at 0.7 |
| `array` (primitives) | the element's row, applied per element | the element's |
| `array` with `prefixItems` | ExactComparator, on the whole array | 1.0 |
| `object` | Recursive comparison | 0.7 |
| `object` with no `properties` | ExactComparator | 1.0 |

Five `format` values are special-cased, and they are exactly the ones the schema
parser maps to a distinct Python type: `date`, `date-time`, `time`, `uri` and
`uuid`. The three with no comparator of their own (`time`, `uri`, `uuid`) get
`ExactComparator` at 1.0, the fallback for a type with no row of its own -- **not**
the `string` row. Every other `format`, `email` and `ipv4` among them, is parsed as
plain `str` and does fall to the `string` row.

An array with `prefixItems` and no `items` (or `"items": false`) is a fixed-length tuple:
`{"type": "array", "prefixItems": [{"type": "number"}, {"type": "number"}]}` builds
`Tuple[float, float]`. Every element is required, whatever `minItems` says, and a `maxItems` other
than the number of `prefixItems` raises. The tuple is compared as one value, so extensions go on the
property, and one anywhere inside an element raises. An object inside a tuple is read as `dict`. A
tuple as an `allOf` arm raises. With an `items` schema beside it, `prefixItems` is ignored and the
array is a list of `items`.

An unstated `x-aws-stickler-threshold` depends on the position:

| Position | Default threshold | Where it comes from |
|---|---|---|
| plain scalar (`string`, `number`, ...) | `0.5` | `ComparableField`'s own default |
| object with `properties` (a nested model) | `0.7` | a fixed importer default; the nested class's own `x-aws-stickler-match-threshold` does not change it |
| free-form `{"type": "object"}` (a `Dict`), or an array of them | `1.0` | the mapping default |
| array of plain scalars | `0.5` | `ComparableField`'s own default |
| array of models | `0.5`, and never read from the schema | the element class's `match_threshold` gates instead |
| `enum` or `const` on any type, or a string `format` of `date`/`date-time`/`uri`/`uuid`/`time`, on the property or its array `items` | `1.0` | the type that keyword parses to, even when a comparator is declared |

A scalar is plain when it has none of the keywords in the last row. Any other
`format` (`email`, `hostname`, ...) leaves it plain. Declaring the key explicitly
overrides the default in every position that reads it. Without it, a threshold
named on the comparator, in `x-aws-stickler-comparator-config` or by a custom
comparator's constructor, overrides the default instead, as it does on the
Python path. Whichever the field uses must be a number from 0.0 to 1.0;
any other value raises `ValueError` on import, quoting the key as written:

```text
ValueError: Invalid threshold for field 'total' of model 'Invoice': the field sets no "x-aws-stickler-threshold", so it adopts its comparator's: "x-aws-stickler-comparator-config": {"threshold": 85}. A threshold is the minimum similarity score for a match, from 0.0 to 1.0. 85 is above 1.0, so even identical values would not match. If 85 is a percentage, write "x-aws-stickler-comparator-config": {"threshold": 0.85}, or "x-aws-stickler-threshold": 0.85 on the property, which wins over the comparator's.
```

When `x-aws-stickler-threshold` is set, the comparator's threshold is not read
and not checked. On an array of models, a declared `x-aws-stickler-threshold`
from 0.0 to 1.0 other than 0.5 warns (in Python, `ComparableField(threshold=...)`
on a `List[StructuredModel]` raises `ValueError`); any other value raises,
naming `x-aws-stickler-match-threshold`. See
[Valid Threshold Values](../Getting-Started/thresholds-and-metrics.md#valid-threshold-values).

These defaults are **not** the same as the ones `stickler.evaluate()` infers, which
are tuned per type: a `number` gets `0.95` there rather than `0.5`. See
[Inferring unspecified fields](#inferring-unspecified-fields) to opt a
schema-driven model into the tuned set.

With `x-aws-stickler-infer-unspecified`, a scalar, a free-form object, or an
array of either that names no comparator takes any threshold or clip setting it
leaves unstated from [What inference chooses](#what-inference-chooses) instead.
Inference turns clip off for a free-form object, a free-text string such as
`notes` or `description`, and an array of either, and leaves it on elsewhere.

#### How the defaults diverge from inference

Six fields, one dataset, both paths. Same names, same types, no `x-aws-stickler-*` extensions:

```python
class Invoice(BaseModel):
    invoice_id: str
    customer_name: str
    notes: Optional[str] = None
    issue_date: date
    total: float
    quantity: int
```

| Field | Inference | JSON Schema |
|---|---|---|
| `invoice_id` | `ExactComparator` @ 1.0 | `LevenshteinComparator` @ 0.5 |
| `customer_name` | `LevenshteinComparator` @ 0.85 | `LevenshteinComparator` @ 0.5 |
| `notes` | `FuzzyComparator` @ 0.6 | `LevenshteinComparator` @ 0.5 |
| `issue_date` | `DateComparator` @ 0.95 | `DateComparator` @ 1.0 |
| `total` | `NumericComparator` @ 0.95 | `NumericComparator` @ 0.5 |
| `quantity` | `NumericComparator` @ 1.0 | `NumericComparator` @ 0.5 |

Two of six comparators and **six of six** thresholds differ. The schema here is
`Invoice.model_json_schema()`, so `issue_date` carries `"format": "date"` and both paths reach
`DateComparator`; hand-write the property as a bare `{"type": "string"}` and the schema path drops
to Levenshtein instead. That one omission is worth a whole field: on `"2024-01-05"` against
`"Jan 5, 2024"`, the `"format": "date"` property scores **1.0** where the bare `{"type": "string"}`
scores **0.0**.

Scoring one realistic prediction (`"inv-001"` for `"INV-001"`, `"Acme Corp."` for
`"Acme Corporation"`, `"friday delivery"` for `"deliver by friday"`, with `issue_date`, `total`
and `quantity` identical at `1.0` each) gives **0.646** by inference and **0.760** by schema. On
the three fields that differ, two score higher by schema (`invoice_id`, `customer_name`) and one
by inference (`notes`):

| Field | Inference | JSON Schema | Why |
|---|---|---|---|
| `invoice_id` | 0.000 | 1.000 | Exact is case-sensitive for identifiers; Levenshtein normalizes case first |
| `notes` | 0.875 | 0.000 | Fuzzy `token_set_ratio` ignores word order; Levenshtein scores the reorder below 0.5 and clips |
| `customer_name` | 0.000 | 0.562 | same comparator, but 0.562 falls under inference's 0.85 threshold and is clipped |

### Optional fields and `null`

A property that is **not** listed in `required` (or that declares an explicit
`"default": null`) is built as an optional field: its Python annotation is
widened to `Optional[T]` and its default is `None`. This keeps the model usable
through every construction path, in particular `from_json(..., process_rich_values=True)`,
which round-trips nested objects and would otherwise re-validate the `None`
default against a non-nullable annotation and raise.

Two consequences are worth noting:

- An explicit `null` is **accepted** for an optional typed field (e.g. a JSON
  payload `{"note": null}` for an optional `string`), even though strict JSON
  Schema treats `null` as invalid for `"type": "string"`. This is deliberate:
  model predictions often emit explicit nulls, and these should score as a value
  rather than crash evaluation.
- `model_json_schema()` reflects this by emitting `{"anyOf": [{"type": "string"}, {"type": "null"}]}`
  for such fields.
- `to_json_schema()` likewise makes the nullability explicit, emitting
  `{"type": ["string", "null"]}`. So an optional property declared only as
  `{"type": "string"}` gains an explicit `"null"` on export that the input schema
  never stated. This is intended: "absent from `required`" already means the value
  may be `None`, and the exported schema now says so out loud instead of leaving it
  implicit. The round trip is idempotent: re-importing the exported schema and
  exporting again yields the same document, and accepts the same values.

### A string a numeric field cannot read

A prediction often writes `"N/A"`, `""` or `"see attached"` where a number belongs. On a
`number` or `integer` property, such a string is kept as written instead of failing model
construction, and the field scores it like any other value: `NumericComparator` scores
`"N/A"` against `1234.5` as `0.0`, and reads `"١٢٥٠"` as 1250. The same holds for a `float` or
`int` field built by [`model_from_json()`](#method-3-custom-stickler-configuration), and for
numeric fields of nested objects and of objects in an array.

```python
Invoice = StructuredModel.from_json_schema({
    "type": "object",
    "properties": {"amount": {"type": "number"}},
    "required": ["amount"],
})

prediction = Invoice(amount="N/A")        # builds; amount == "N/A"
Invoice(amount=1234.5).compare_with(prediction)["field_scores"]["amount"]   # 0.0
```

A value the numeric type accepts is stored as that number, so `"1234.50"` becomes `1234.5`.
`model_dump()`, `model_dump(mode="json")` and `model_dump_json()` return a kept string as the
string, and validating the dump again builds the same instance. A numeric string that only
strict validation keeps, such as `"1234.5"`, needs strict validation again, since lax
validation reads it as a number. The field's `FieldInfo.annotation` is `float` or `int`, or
`Optional` of one, even when it holds a string, so `to_json_schema()` and `model_json_schema()`
describe a number and the comparator is chosen as for any number field; its
`FieldInfo.metadata` holds the serializer that dumps a kept string as a string.

What a field accepts as a number depends on its type. An `integer` field keeps `"1e3"`,
`"1.50"` and `"inf"` as strings, because none of them is an integer, and `NumericComparator`
reads `"1e3"` as 1000, so it scores 1.0 against `1000` there. A `number` field reads
`"1e3"` as `1000.0` before the comparator runs. An `integer` field still raises on a number that
is not an integer, such as `12.5`, while the string `"12.5"` is kept.

Strict validation, including `model_validate_json(..., strict=True)`, rejects a numeric
string, so there `"1234.5"` is kept as the string `"1234.5"` rather than raising.

The same applies to a ground truth: one holding `"N/A"` builds and keeps the string. A ground
truth the comparator cannot read, such as `"N/A"`, scores 0.0 against every
prediction, `"N/A"` included. One it can read still matches: `"$1,250"` or `"١٢٥٠"` against
`1250` scores 1.0. An empty string is read as absent on either side, as in any field, so `""`
against `""` or `None` matches.

Only strings are kept, and only in a field whose type is a number or an optional number. A list
or a dict there still raises `ValidationError`. So does `"N/A"` as an element of a numeric array
(`{"type": "array", "items": {"type": "number"}}`), or in a union of a number with another
non-string type: two numeric types (`{"type": ["number", "integer"]}`), a numeric enum mixing
integers and decimals (`{"type": "number", "enum": [1, 2.5]}`), or a number and a boolean
(`{"oneOf": [{"type": "integer"}, {"type": "boolean"}]}`).

A decision field keeps its own validation: a `Score` field imports as an optional integer, but a
rebuilt class still raises `ValidationError` for a value that is not one of the question's level
numbers, `"N/A"` included, as the original does.

A class you write yourself, a class built by `ModelFactory.create_model_from_fields()` on a
base of your own, and a class built by `from_pydantic()` keep pydantic's validation. So does
`stickler.evaluate()` on instances of your own pydantic class, since that class validates the
value before Stickler sees it. A subclass that redeclares a numeric field (`amount: float`)
inherits the validator but not the serializer, so it keeps `"N/A"` but `model_dump()` warns. A
subclass that redeclares it as any other type, such as a list or a `Score`, keeps that type's
validation.

---

## Method 3: Custom Stickler Configuration

For cases where JSON Schema is unnecessary, `model_from_json()` accepts a more concise format.

### Basic Example

```python
from stickler import StructuredModel

person_config = {
    "model_name": "Person",
    "fields": {
        "name": {
            "type": "str",
            "comparator": "LevenshteinComparator",
            "threshold": 0.8,
            "weight": 1.0,
            "required": True
        },
        "age": {
            "type": "int",
            "comparator": "NumericComparator",
            "threshold": 0.9,
            "weight": 0.5
        },
        "email": {
            "type": "str",
            "comparator": "ExactComparator",
            "threshold": 1.0,
            "required": False,
            "default": None
        }
    }
}

Person = StructuredModel.model_from_json(person_config)
```

### Configuration Schema

**Top level:**

```json
{
    "model_name": "string",
    "match_threshold": 0.7,
    "infer_unspecified_fields": false,
    "fields": { ... }
}
```

`comparator` is **required** on every primitive field unless
`infer_unspecified_fields` is true or the field sets `"comparator": "auto"`. See
[Inferring unspecified fields](#inferring-unspecified-fields).

**Primitive fields:**

```json
{
    "type": "str|int|float|bool|bytes|list|dict|tuple|set|List|Dict|Tuple|Set|Optional[T]|Union[A, B]|Any",
    "comparator": "ComparatorName",
    "comparator_config": {},
    "threshold": 0.8,
    "weight": 1.0,
    "required": true,
    "default": null,
    "clip_under_threshold": true,
    "required_match": false
}
```

`Optional` and `Union` require type arguments (for example `Optional[int]`,
`Union[int, str]`), and generics can be nested (for example `List[float]`,
`List[Dict[str, int]]`, `Tuple[int, ...]`).

A key the field leaves out resolves as it does on the Python path: a `threshold` in
`comparator_config` is adopted when `threshold` is absent, and a `dict` field
defaults to `clip_under_threshold: false`, so partial credit from a comparator
such as `ANLSStarComparator` survives.

The threshold the field uses, `threshold` or an adopted `comparator_config` threshold,
must be a number from 0.0 to 1.0, and so must `match_threshold`. Anything else
raises `ValueError` on load, with no prefix:

```text
ValueError: Invalid threshold for field 'total' of model 'Invoice': the field sets no "threshold", so it adopts its comparator's: "comparator_config": {"threshold": 85}. A threshold is the minimum similarity score for a match, from 0.0 to 1.0. 85 is above 1.0, so even identical values would not match. If 85 is a percentage, write "comparator_config": {"threshold": 0.85}, or "threshold": 0.85 on the field, which wins over the comparator's.
```

When `threshold` is set, the `comparator_config` threshold is not read and not checked.
A field inside a `list_structured_model` is named `items[].sku`, as in a schema.
`x-aws-stickler-threshold` and `x-aws-stickler-comparator-config` follow the same
rule. See [Valid Threshold Values](../Getting-Started/thresholds-and-metrics.md#valid-threshold-values).

A nested model is scored field by field, so a `comparator` on a `structured_model`
or `optional_structured_model` field has no effect and warns. A threshold it names,
in `comparator_config` or its own constructor, is still read, as above, and the
warning gives the value. The comparator stays on the field, as on the Python path,
so `explain()` reports the one you wrote. On a `list_structured_model` field,
`comparator` raises and `comparator_config` has no effect and warns: pairing is
gated by `match_threshold`.

**Nested model fields** use `"type": "structured_model"` with a nested `"fields"` object. **List of models** use `"type": "list_structured_model"`. **Optional models** use `"type": "optional_structured_model"`.

A primitive or `list_structured_model` field that is not `required` and has no `default`, or `"default": null`, is built as `Optional[T]` with a `None` default, so it accepts `null`. A non-`None` default such as `"default": []` keeps the field non-nullable, and a `structured_model` field is never widened: it rejects `null` with or without a default (use `optional_structured_model`).

A key that is not listed above is not read. Rather than being dropped in silence, it emits a `UserWarning` naming the key, the full field path (`billing.city`), and the keys that position does accept; the model still builds, without the key. `match_threshold` passes the unknown-key check on any field, but belongs on the model or on a `structured_model`, `list_structured_model` or `optional_structured_model` field. On a primitive field it raises a `ValueError`; use `threshold` there.

### Nested Model Example

```python
company_config = {
    "model_name": "Company",
    "fields": {
        "name": {
            "type": "str",
            "comparator": "LevenshteinComparator",
            "threshold": 0.8,
            "weight": 2.0
        },
        "employees": {
            "type": "list_structured_model",
            "weight": 1.0,
            "match_threshold": 0.7,
            "fields": {
                "name": {
                    "type": "str",
                    "comparator": "LevenshteinComparator",
                    "threshold": 0.8
                },
                "department": {
                    "type": "str",
                    "comparator": "ExactComparator",
                    "threshold": 1.0
                }
            }
        }
    }
}

Company = StructuredModel.model_from_json(company_config)
```

---

## Inferring unspecified fields

This applies to `from_json_schema()` and `model_from_json()`. A large extraction
schema usually has a handful of fields whose comparison rules matter to you --
the invoice ID must match exactly, the total needs numeric tolerance -- and a
long tail where you just want something sensible. Set
`infer_unspecified_fields` and Stickler chooses for the rest, using the same
inference `stickler.evaluate()` uses.

### Turning it on

Configure the fields you care about, and leave the others bare:

```json
{
    "model_name": "Invoice",
    "infer_unspecified_fields": true,
    "fields": {
        "invoice_id": {"type": "str", "comparator": "ExactComparator", "threshold": 1.0},
        "total":      {"type": "float"},
        "paid":       {"type": "bool"},
        "vendor":     {"type": "str"}
    }
}
```

To infer only certain fields, set `"comparator": "auto"` on those instead:

```json
{
    "fields": {
        "invoice_id": {"type": "str", "comparator": "ExactComparator"},
        "total":      {"type": "float", "comparator": "auto"}
    }
}
```

The JSON Schema path uses `x-aws-stickler-infer-unspecified` at the object level,
and `x-aws-stickler-comparator: "auto"` on a property:

```json
{
    "type": "object",
    "x-aws-stickler-model-name": "Invoice",
    "x-aws-stickler-infer-unspecified": true,
    "properties": {
        "invoice_id": {"type": "string", "x-aws-stickler-comparator": "ExactComparator"},
        "total": {"type": "number"},
        "issued": {"type": "string", "format": "date"}
    }
}
```

A field-level setting always wins over the model-level flag, both ways: `"auto"`
infers one field in an otherwise explicit config, and naming a comparator pins one
field in an otherwise inferred config.

A nested model can scope inference to its own subtree, in either direction, without
affecting its parent or siblings: `infer_unspecified_fields` on a
`structured_model` field, or `x-aws-stickler-infer-unspecified` on a nested object
in a JSON Schema.

`"auto"` is for a scalar or a list of scalars. A nested object is compared
recursively and an array of objects by Hungarian matching, so neither has a
comparator for inference to choose, and
`x-aws-stickler-comparator: "auto"` on one is an error naming
`x-aws-stickler-infer-unspecified` as the key that does work there.

### Loading a config and checking what you got

Load the config, then ask the model what it decided. `explain()` returns one row per
field with the comparator, threshold and where each came from:

```python
import json
import stickler
from stickler import StructuredModel

with open("invoice_eval.json") as handle:
    config = json.load(handle)

Invoice = StructuredModel.model_from_json(config)

for name, row in stickler.eval_for(Invoice).explain().items():
    print(f"{name:12} {row['comparator']:22} {row['threshold']:<6} {row['source']}")
```

```
invoice_id   ExactComparator        1.0    explicit
total        NumericComparator      0.95   name-token
paid         ExactComparator        1.0    type
vendor       LevenshteinComparator  0.85   name-token
```

`source` is `explicit` for a field you configured. Anything else is a field Stickler
chose, and names what drove the choice: `type` from the declared type alone,
`name-token` when the field's name refined it. A name that matched a rule the
declared type cannot support reports `type`, because the type default is what
shipped -- `row['why']` records the refusal. These are the same values
`stickler.evaluate()` reports, so the two paths read alike.

`explicit` is not always a field you configured. A model from `from_json_schema()`
infers only the fields that `x-aws-stickler-infer-unspecified` or
`x-aws-stickler-comparator: "auto"` reaches, so every other field reports `explicit`,
including fields left at the type default. A model from `from_pydantic()` reports
`explicit` for every field, even where Stickler picked the comparator from the type or
the name; run `stickler.eval_for()` on the Pydantic class itself to see `type` and
`name-token`. A hand-written `StructuredModel` class also reports `explicit` for every
field, but nothing there is picked from the name, and a bare `int` or `float` field is
compared as text by `LevenshteinComparator` (see
[Threshold Precedence](../Getting-Started/thresholds-and-metrics.md#threshold-precedence)).

`row['why']` gives the full reasoning:

```python
stickler.eval_for(Invoice).explain()["total"]["why"]
# ['type:float -> NumericComparator(rel_tol=0.001)@0.95',
#  'name-token:total -> NumericComparator@0.95']
```

Check this before a first evaluation run. It is the fastest way to catch a field you
meant to configure and misspelled, since a misspelled key means the field gets
inferred rather than what you intended.

Use `Invoice.to_stickler_config()` if you want the resolved configuration back as
JSON, for example to commit the fully-expanded version once you are happy with it.

### What inference chooses

Both the comparator and the threshold, matching `stickler.evaluate()`:

| field | without the flag | with it |
|---|---|---|
| `total: float` | NumericComparator @ 0.5 | NumericComparator @ 0.95 |
| `paid: bool` | ExactComparator @ 0.5 | ExactComparator @ 1.0 |
| `issued` (`format: date`) | DateComparator @ 1.0 | DateComparator @ 0.95 |
| `vendor: str` | LevenshteinComparator @ 0.5 | LevenshteinComparator @ 0.85 (from the name `vendor`) |
| `color: str` (no name rule matches) | LevenshteinComparator @ 0.5 | LevenshteinComparator @ 0.7 |
| `amounts: List[float]` | NumericComparator @ 0.5 | NumericComparator @ 0.95 |
| `meta: dict` | ExactComparator @ 1.0 | ANLSStarComparator @ the model's `match_threshold` |

The "without the flag" column applies to `from_json_schema()`. With
`model_from_json()`, a primitive field that names no comparator is an error unless
you opt in.

A list is inferred from its **element** type, because that is what the comparator is
applied to. Declare the element: `{"type": "List[float]"}` in a Stickler config, or
`{"type": "array", "items": {"type": "number"}}` in a JSON Schema.

!!! warning "`{"type": "list"}` names no element type"

    A bare `list` gives inference nothing to work with, so it falls to the answer
    for any type with no scalar form: `ExactComparator` at threshold 1.0. Elements
    are still compared one by one, so a list with two of three elements right still
    scores 0.67 -- what you lose is the element comparator. `[1.0]` against
    `[1.0000001]` scores **0.0**, where `{"type": "List[float]"}` scores 1.0; a
    string element off by one character scores 0.0 where `{"type": "List[str]"}`
    scores 0.83.

    Write the element type out. `List[str]`, `List[int]`, `List[float]` and
    `List[bool]` all resolve.

### Partly-configured fields

Name some parameters and leave others out, and only the missing ones are inferred:

```json
{"total": {"type": "float", "threshold": 0.99}}
```

```
comparator   NumericComparator   inferred
threshold    0.99                yours
```

So you can keep a threshold you tuned while still getting a comparator that suits
the type. A `comparator_config` works the same way: it is merged over the inferred
one, so setting `absolute_tolerance` keeps the `relative_tolerance` inference chose.
Both paths do this, from the same input --
`x-aws-stickler-comparator-config` beside `x-aws-stickler-comparator: "auto"`
merges exactly as `comparator_config` beside `"comparator": "auto"` does.

Naming a **comparator** is different, and pins the threshold too:

```json
{"total": {"type": "float", "comparator": "ExactComparator"}}
```

```
comparator   ExactComparator     yours
threshold    0.5                 the ordinary default, not inference's 0.95
```

A threshold only means something next to the metric that produced the score: 0.85
is one thing on edit distance and another on numeric tolerance. Inference's
threshold belongs to the comparator inference would have picked, so it is not
carried over onto one you chose instead. Set the threshold yourself when you name a
comparator.

### It is off by default

Enabling it changes scores for any field you left unspecified: a `float` compared as
text starts being compared as a number, which is usually what you want but is still
a change to your reported metrics. Turn it on deliberately, check `explain()`, and
re-baseline.

!!! note "Date fields and `model_from_json()`"

    None of the types accepted by `model_from_json()` (see
    [Configuration Schema](#configuration-schema)) is a `date` type. A date field
    declared as `str` there does **not** get `DateComparator` -- inference will not
    apply a comparator its declared type cannot support, and says so in `why`:

    ```
    ['type:str -> LevenshteinComparator@0.7',
     'name-token-unused:issued_date matched DateComparator but type str is
      incompatible; keeping type default']
    ```

    `source` for such a field is `type`, not `name-token`: the name matched a rule,
    but the type default is what shipped.

    Name the comparator explicitly (`"comparator": "DateComparator"`), or use the
    JSON Schema path with `{"type": "string", "format": "date"}`, which carries the
    date semantics in the type.

---

## Loading from Files

```python
import json
from stickler import StructuredModel

# JSON Schema
with open('schema.json') as f:
    schema = json.load(f)
Model = StructuredModel.from_json_schema(schema)

# Stickler config
with open('config.json') as f:
    config = json.load(f)
Model = StructuredModel.model_from_json(config)
```

## Troubleshooting

Every `model_from_json()` failure raises `ValueError`. Most are prefixed `Invalid field configuration:`; a few found while converting a field, such as `match_threshold` on a primitive, are prefixed `Error converting field configurations:` instead. An invalid threshold has no prefix, since its message names the field and the model itself. The message names the offending field and lists the valid values.

| Message | Cause | Fix |
|-------|-------|-----|
| `Configuration must contain 'fields' key` | Top-level `fields` missing | Wrap the field definitions in `{"fields": {...}}` |
| `Field 'x' missing required 'type' parameter` | Field definition has no `type` | Add a `"type"` key |
| `Unknown type: 'x'. Available types: [...]` | Unsupported type string | Use a listed type; the message enumerates them |
| `Field 'x' with primitive type 'str' requires a 'comparator'` | Primitive field without a comparator | Add a `"comparator"` key, or set `"infer_unspecified_fields": true` (see [Inferring unspecified fields](#inferring-unspecified-fields)) |
| `Invalid threshold for field 'x' of model 'Invoice': "threshold": 5.0 is out of range. ...` | A field threshold that is not a number from 0.0 to 1.0 | Use a value in 0.0--1.0; the message gives the fix |
| `Invalid threshold for field 'x' of model 'Invoice': the field sets no "threshold", so it adopts its comparator's: "comparator_config": {"threshold": 85}. ...` | The same, for a `comparator_config` threshold the field adopts. `from_json_schema()` raises the same way for `x-aws-stickler-threshold` and `x-aws-stickler-comparator-config` | Use a value in 0.0--1.0, or set the field's `threshold` |
| `Invalid match threshold for model 'Invoice': "match_threshold": 85 is out of range. ...` | A `match_threshold`, on the model or a nested-model field, that is not a number from 0.0 to 1.0 | Use a value in 0.0--1.0 |
| `Unknown comparator: 'x'. Available: [...]` | Comparator name not registered | Use a class name from the list; `BERTComparator` and `LLMComparator` appear only when the `[bert]` and `[llm]` extras are installed |
| `Field 'x' with type 'structured_model' requires a 'fields' configuration` | Nested model without its own `fields` | Add the nested `fields` block |
| `Field 'x' configuration must be a mapping, got int` | A field's value is not a config object | Wrap it: `{"x": {"type": "str", ...}}` |
| `'match_threshold' is not read on primitive field 'x' of model 'Invoice'; ...` | Object-level threshold written on a leaf | Use `threshold` on the field, or move `match_threshold` to the model or a `structured_model`, `list_structured_model` or `optional_structured_model` field |

These diagnostics are a `UserWarning` rather than a `ValueError`, because the key they name is not applied and the model still builds:

| Message | Cause | Fix |
|-------|-------|-----|
| `Field 'billing.city' does not accept 'threshhold' in its config; ignored.` | Unrecognized key on a field | Use one of the accepted keys the message lists |
| `Model config does not accept 'match_threshhold'; ignored.` | Unrecognized key at the top level | Use one of `fields`, `model_name`, `match_threshold`, `infer_unspecified_fields` |
| `'comparator' has no effect on field 'billing' of model 'Invoice' and is ignored` | A comparator, or a `comparator_config` key other than `threshold`, on a nested model, or any `comparator_config` key on a list of them. `from_json_schema()` warns the same way for `x-aws-stickler-comparator` and `-comparator-config` | Set comparators on the fields inside it, and the threshold with the key the message names |

Each fires once per model, path and key, so repeated loads of the same config do not flood a batch run. All but the two unrecognized-key warnings name the model; those two do not, so Python's default filter shows each once across models that share the key. `from_json_schema()` does not deduplicate its own; Python's warning filter decides how often they show. Turn them into errors with `python -W error::UserWarning` to fail a build on a misspelled or misplaced key.

## See Also

- [Model Export](model-export.md) -- exporting models back to JSON Schema or Stickler config
- [Hungarian Matching](hungarian-matching.md) -- how list fields are compared
