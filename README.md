# Stickler: Structured Object Evaluation for GenAI

[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/awslabs/stickler)

When in the course of human events, it becomes necessary to evaluate structured outputs from generative AI systems, we must acknowledge that traditional evaluation treats all fields equally. But **not all fields are created equal**.

**Stickler is a Python library that enables complex structured JSON comparison and evaluation** that lets you focus on the fields your customer actually cares about, to answer the question: "Is it doing a good job?" 

Stickler uses specialized comparators for different data types: exact matching for critical identifiers, numeric tolerance for currency amounts, semantic similarity for text fields, fuzzy matching for names and addresses, and IoU-based matching for bounding boxes. You can build custom comparators for domain-specific logic. The Hungarian algorithm ensures optimal list matching regardless of order, while the recursive evaluation engine handles unlimited nesting depth. Business-weighted scoring reflects actual operational impact, not just technical accuracy.

Consider an invoice extraction agent that perfectly captures shipment numbers (which must be exact or packages get routed to the wrong warehouse) but sometimes garbles driver notes like "delivered to front door" vs "left at entrance." Those note variations don't affect logistics operations at all. Traditional evaluation treats both error types identically and reports your agent as "95% accurate" without telling you if that 5% error rate matters. Stickler tells you exactly where the errors are and whether they're actually problems.

Whether you're extracting data from documents, performing ETL transformations, evaluating ML model outputs such as [3D detections or decision models](#use-cases), or simply trying to diff complex JSON structures, Stickler transforms evaluation from a technical afterthought into a business-aligned decision tool.

## Installation
```bash
pip install stickler-eval
```

That installs the comparison engine and confidence calibration, which is everything you need to score structured output: comparators, list matching, per-field metrics, and calibration metrics (AUROC, Brier score, ECE, error capture at budget). Genuinely optional features declare their own extras, so a default install does not pull an ML stack:

| Extra | Adds | For |
|---|---|---|
| `[semantic]` | boto3 | `SemanticComparator` (Bedrock embeddings) |
| `[llm]` | strands-agents, jinja2 | `LLMComparator` (LLM-as-judge comparison) |
| `[bert]` | evaluate, torch, bert-score | `BERTComparator` (BERTScore similarity) |
| `[docsplit]` | pandas | Document packet splitting metrics |
| `[reporting]` | pandas | Passing a DataFrame as `ProcessEvaluation.matrix` (HTML reports need no extra) |
| `[all]` | all of the above except the ML stack | Convenience |

Importing a feature without its extra raises an error naming the extra to install.

## Already have a Pydantic model? Evaluate with zero config

If you have a plain [Pydantic](https://docs.pydantic.dev/) model (for example, the `response_model` a Strands agent produces structured output with), you can score it as-is. No `StructuredModel` subclass, no comparators, no thresholds, no schema. Stickler infers a sensible comparator and threshold per field from the model itself, then shows you exactly what it chose.

```python
import stickler

result = stickler.evaluate(ground_truth, prediction)   # two ordinary Pydantic instances

print(result.overall_score, result.f1, result.field_scores)
print(result.explain())   # per-field: comparator, threshold, weight, and why
```

See the [Ultra Quick Start](https://awslabs.github.io/stickler/Getting-Started/ultra-quick-start/) for the full walkthrough.

This is one of two independent configuration paths, not the first rung of one ladder. It takes a live Pydantic class; the [JSON Schema path](#json-schema-extensions-x-aws-stickler--complete-reference) below takes a schema dict, reads structure rather than field names, and uses different thresholds. Neither accepts the other's input — `stickler.evaluate` cannot take a JSON Schema. [Choosing a Configuration Path](https://awslabs.github.io/stickler/Getting-Started/choosing-a-configuration-path/) compares them field by field and shows how far the two scores drift on the same data.

## Get Started in 30 Seconds

```python
# pip install stickler-eval
from typing import List
from stickler import StructuredModel, ComparableField, ExactComparator, NumericComparator, LevenshteinComparator

# Define your models
class LineItem(StructuredModel):
    product: str = ComparableField(comparator=LevenshteinComparator(), weight=1.0)
    quantity: int = ComparableField(weight=0.8)
    price: float = ComparableField(comparator=NumericComparator(tolerance=0.01), weight=1.2)

class Invoice(StructuredModel):
    shipment_id: str = ComparableField(comparator=ExactComparator(), weight=3.0)  # Critical
    amount: float = ComparableField(comparator=NumericComparator(tolerance=0.01), weight=2.0)
    line_items: List[LineItem] = ComparableField(weight=2.0)  # Hungarian matching!

# JSON from your systems (agent output, ground truth, etc.)
ground_truth_json = {
    "shipment_id": "SHP-2024-001",
    "amount": 1247.50,
    "line_items": [
        {"product": "Wireless Mouse", "quantity": 2, "price": 29.99},
        {"product": "USB Cable", "quantity": 5, "price": 12.99}
    ]
}

prediction_json = {
    "shipment_id": "SHP-2024-001",  # Perfect match
    "amount": 1247.495,  # Within tolerance
    "line_items": [
        {"product": "USB Cord", "quantity": 5, "price": 12.99},  # Name variation
        {"product": "Wireless Mouse", "quantity": 2, "price": 29.99}  # Reordered
    ]
}

# Construct from JSON and compare
ground_truth = Invoice(**ground_truth_json)
prediction = Invoice(**prediction_json)
result = ground_truth.compare_with(prediction)

print(f"Overall Score: {result['overall_score']:.3f}")  # 0.979
print(f"Shipment ID: {result['field_scores']['shipment_id']:.3f}")  # 1.000 - exact match
print(f"Line Items: {result['field_scores']['line_items']:.3f}")  # 0.926 - Hungarian optimal matching
```

### Requirements
- Python 3.10 or later
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (recommended)

### Quick Install
```bash
# Install from PyPI
pip install stickler-eval

# Or clone and install for development (uv handles Python + venv automatically)
git clone https://github.com/awslabs/stickler.git
cd stickler
uv sync
```

## Quick Test

Run the example to verify installation:
```bash
python examples/scripts/quick_start.py
```

Run tests:
```bash
uv run pytest tests/
# or, if using pip + venv:
pytest tests/
```

## Basic Usage

### Static Model Definition

```python
from stickler import StructuredModel, ComparableField, LevenshteinComparator, NumericComparator

# Define your data structure
class Invoice(StructuredModel):
    invoice_number: str = ComparableField(
        comparator=LevenshteinComparator(),
        threshold=0.9
    )
    total: float = ComparableField(comparator=NumericComparator(absolute_tolerance=0.01))

# Compare objects
result = ground_truth.compare_with(
    prediction, evaluator_format=True, document_non_matches=True
)

print(f"Overall Score: {result['overall']['anls_score']:.3f}")
```

### Confidence Evaluation

Evaluate prediction confidence calibration with pluggable metrics:

```python
# Prediction with confidence scores
prediction = Invoice.from_json({
    "invoice_number": {"_value": "INV-2024-001", "_confidence": 0.95},
    "total": {"_value": 1247.50, "_confidence": 0.8}
})

# Single-document confidence metrics
result = ground_truth.compare_with(
    prediction,
    add_confidence_metrics=True,
    document_field_comparisons=True
)
print(result["confidence_metrics"]["overall"])   # {"auroc": {"value": ...}}
# Both fields came in with _confidence, so coverage is 2/2:
print(result["confidence_metrics"]["coverage"])  # {"fields_with_confidence": 2, "fields_total": 2, "ratio": 1.0}

# Bulk evaluation (recommended, dataset-level AUROC is statistically meaningful)
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import BulkStructuredModelEvaluator
from stickler.structured_object_evaluator.models.confidence import AUROCMetric, BrierScoreMetric, ECEMetric

evaluator = BulkStructuredModelEvaluator(
    target_schema=Invoice,
    confidence_metrics=[AUROCMetric(), BrierScoreMetric(), ECEMetric(n_bins=10)]
)
for gt, pred in dataset:
    evaluator.update(gt, pred)
results = evaluator.compute()
print(results.confidence_metrics["overall"]["auroc"]["value"])
```

### Dynamic Model Creation (New!)

Create models from JSON configuration for maximum flexibility:

```python
from stickler import StructuredModel

# Define model configuration
config = {
    "model_name": "Product",
    "match_threshold": 0.8,
    "fields": {
        "name": {
            "type": "str",
            "comparator": "LevenshteinComparator",
            "threshold": 0.8,
            "weight": 2.0
        },
        "price": {
            "type": "float",
            "comparator": "NumericComparator",
            "default": 0.0
        }
    }
}

# Create dynamic model class
Product = StructuredModel.model_from_json(config)

# Use like any Pydantic model
product1 = Product(name="Widget", price=29.99)
product2 = Product(name="Gadget", price=29.99)

# Full comparison capabilities
result = product1.compare_with(product2)
print(f"Similarity: {result['overall_score']:.2f}")
```

### Complete JSON-to-Evaluation Workflow (New!)

For maximum flexibility, load both configuration AND data from JSON:

```python
# Load model config from JSON
with open('model_config.json') as f:
    config = json.load(f)

# Load test data from JSON  
with open('test_data.json') as f:
    data = json.load(f)

# Create model and instances from JSON
Model = StructuredModel.model_from_json(config)
ground_truth = Model(**data['ground_truth'])
prediction = Model(**data['prediction'])

# Evaluate - no Python object construction needed!
result = ground_truth.compare_with(prediction)
```

**Benefits of JSON-Driven Approach:**
- Zero Python object construction required
- Configuration-driven model creation
- A/B testing different field configurations
- Runtime model generation from external schemas
- Production-ready JSON-based evaluation pipeline
- Full Pydantic compatibility with comparison capabilities

See [`examples/scripts/json_to_evaluation_demo.py`](examples/scripts/json_to_evaluation_demo.py) for a complete working example and [`docs/StructuredModel_Dynamic_Creation.md`](docs/StructuredModel_Dynamic_Creation.md) for comprehensive documentation.

## JSON Schema Extensions: `x-aws-stickler-*` Complete Reference

Stickler supports standard JSON Schema (Draft 7+) with custom `x-aws-stickler-*` extensions for controlling comparison behavior. These extensions let you configure exactly how each field is evaluated without writing Python code.

### Why Use JSON Schema Extensions?

- **Configuration-driven evaluation**: Define models and comparison logic in JSON
- **No Python code required**: Perfect for non-Python systems or runtime configuration
- **Version control friendly**: Track evaluation logic changes alongside your schemas
- **A/B testing**: Easily test different comparison strategies
- **Integration ready**: Works with existing JSON Schema tooling and validators

### Field-Level Extensions

Add these to any property in your JSON Schema to control comparison behavior:

#### `x-aws-stickler-comparator`

**Type:** `string`  
**Required:** No  
**Default:** Type-dependent (see table below) — a coarse fallback, not inference

Specifies the comparison algorithm for this field.

Omitting it is safe but blunt. The fallback reads structure and never field names: the schema is resolved to a Python annotation and the comparator comes from that, so a `"format": "date"`, an `enum` or a `const` does sharpen the choice, but every plain `"type": "string"` becomes `LevenshteinComparator` at threshold `0.5` whether it holds an invoice ID, a person's name, or a paragraph of notes. This is a different mechanism from the inference behind `stickler.evaluate`, which also reads field names and would give those three fields three different comparators. See [Choosing a Configuration Path](https://awslabs.github.io/stickler/Getting-Started/choosing-a-configuration-path/) before relying on either default.

**Available Comparators:**

| Comparator Name | Best For | How It Works |
|-----------------|----------|--------------|
| `"LevenshteinComparator"` | Names, addresses, text with typos | Calculates edit distance between strings. Score = 1 - (edits / max_length) |
| `"ExactComparator"` | IDs, codes, booleans, exact matches | Returns 1.0 for exact match, 0.0 otherwise |
| `"NumericComparator"` | Prices, quantities, measurements | Compares numbers with configurable tolerance |
| `"AngleComparator"` | Heading, yaw, orientation | Matches when the shortest difference around the circle is within `max_angular_difference` |
| `"FuzzyComparator"` | Flexible text, descriptions | Token-based fuzzy matching (order-independent) |
| `"SemanticComparator"` | Semantic similarity | Embedding-based comparison for meaning |
| `"BERTComparator"` | Deep semantic understanding | BERT model for contextual similarity. Needs the `[bert]` extra |
| `"LLMComparator"` | Complex semantic evaluation | LLM-powered comparison with reasoning. Needs the `[llm]` extra |
| `"BBoxIoUComparator"` | Bounding boxes, spatial localization | Intersection over Union (IoU) between two boxes; accepts `[[x1,y1],[x2,y2]]` or `[x1,y1,x2,y2]`. See [Bounding Box mAP Metrics](docs/docs/Advanced/bbox-map-metrics.md) for end-to-end mAP scoring |
| `"PointDistanceComparator"` | 2D or 3D positions, keypoints | Euclidean distance; score = 1 - (distance / max_distance), floored at 0. Needs `max_distance` in the comparator config |
| `"NormalizedComparator"` | Formatting-insensitive equality | Compares after an explicit set of normalizations — by default case, whitespace, and punctuation |
| `"ANLSStarComparator"` | Dicts and nesting with keys unknown up front | Scores structured values by ANLS*. Where the keys *are* known, a nested model is the better tool |
| `"DateComparator"` | Dates in mixed formats, partial dates, ranges | Parses both sides as dates and scores on a tier system |
| `"PhoneComparator"` | Phone numbers | Compares after normalizing formatting |
| `"StructuredModelComparator"` | Nested models | Recursive field-by-field comparison |
| `"auto"` | Letting Stickler choose per field | Not a comparator: a request to infer one from the field's type and name, using the same rules `stickler.evaluate()` uses. Per field, where `infer_unspecified_fields` is per model |

**Default Comparators by JSON Schema Type:**

Each property is parsed to a strict Python annotation, the comparator is chosen from that
annotation, and the annotation is then widened back to the JSON value type so that an invalid
extraction scores `0.0` instead of raising. So `format`, `enum` and `const` do change the comparator,
even though the field on the built class ends up a plain `str` — read the choice back with
`to_json_schema()`, not from `model_fields`:

| JSON Schema | Default Comparator | Default Threshold | Rationale |
|------------------|-------------------|-------------------|-----------|
| `"string"` | `LevenshteinComparator` | `0.5` | Handles typos and minor variations |
| `"number"` | `NumericComparator` | `0.5` | Exact match unless a tolerance is set in `x-aws-stickler-comparator-config` |
| `"integer"` | `NumericComparator` | `0.5` | Exact match unless a tolerance is set in `x-aws-stickler-comparator-config` |
| `"boolean"` | `ExactComparator` | `0.5` | Must be exactly true or false (Exact scores only 0.0 or 1.0, so the threshold is immaterial) |
| `"format": "date"` or `"date-time"` | `DateComparator` | `1.0` | Parses as `date`/`datetime`, so dates compare as dates |
| `"enum"`, `"const"`, `"format": "uri"`/`"uuid"`/`"time"` | `ExactComparator` | `1.0` | A closed set or an opaque identifier has no partial credit |
| `"array"` (primitives) | Based on item type | Based on item type | Inherits from element type |
| `"array"` of objects with `properties` | Hungarian matching | `0.5`, pairing elements at `0.7` | Optimal pairing of list elements |
| `"object"` with `properties` | Recursive comparison | `0.7` | Field-by-field nested comparison |
| `"object"` without `properties`, or an `"array"` of them | `ExactComparator` | `1.0` | Parsed to a `Dict`, compared whole: any difference scores `0.0` |

**Example:**

```json
{
  "type": "object",
  "properties": {
    "invoice_id": {
      "type": "string",
      "description": "Must match exactly - routing depends on this",
      "x-aws-stickler-comparator": "ExactComparator"
    },
    "customer_name": {
      "type": "string",
      "description": "Allow typos but catch major errors",
      "x-aws-stickler-comparator": "LevenshteinComparator"
    },
    "description": {
      "type": "string",
      "description": "Flexible matching for free-form text",
      "x-aws-stickler-comparator": "FuzzyComparator"
    }
  }
}
```

#### `x-aws-stickler-threshold`

**Type:** `number` (0.0 to 1.0, inclusive)  
**Required:** No  
**Default:** a threshold named on the comparator, in `x-aws-stickler-comparator-config` or by a
custom comparator's constructor, unless the property is an array of models. Otherwise position-dependent, not one number. `0.5` for a plain scalar, an array of plain
scalars, and an array of models; `0.7` for an object with `properties`; `1.0` for a free-form
`{"type": "object"}` (or an array of them) and for any property or array `items` with `enum`,
`const`, or a string `format` of `date`/`date-time`/`uri`/`uuid`/`time`, whether or not a
comparator is declared. See the table in
[Evaluation](https://awslabs.github.io/stickler/Guides/Evaluation/#extension-reference).

Minimum similarity score required for binary match classification.

The threshold a property uses, this key or a `threshold` in `x-aws-stickler-comparator-config`,
must be a number from 0.0 to 1.0. Anything else, such as `85`, `"0.9"` or `true`, raises
`ValueError` on import:

```text
ValueError: Invalid threshold for field 'total_amount' of model 'Invoice': the field sets no "x-aws-stickler-threshold", so it adopts its comparator's: "x-aws-stickler-comparator-config": {"threshold": 85}. A threshold is the minimum similarity score for a match, from 0.0 to 1.0. 85 is above 1.0, so even identical values would not match. If 85 is a percentage, write "x-aws-stickler-comparator-config": {"threshold": 0.85}, or "x-aws-stickler-threshold": 0.85 on the property, which wins over the comparator's.
```

**How Threshold Works:**
- Similarity score **≥ threshold** → Classified as **MATCH** (True Positive or True Negative)
- Similarity score **< threshold** → Classified as **NO MATCH** (False Positive or False Negative)

**Threshold Selection Guide:**

| Threshold Range | Use Case | Example Fields |
|-----------------|----------|----------------|
| **1.0** | Must be perfect | IDs, codes, critical identifiers |
| **0.9 - 0.95** | Very important, minimal tolerance | Dates, status codes |
| **0.8 - 0.85** | Important, some tolerance | Names, addresses, product codes |
| **0.7 - 0.75** | Moderate tolerance | Descriptions, categories |
| **0.5 - 0.6** | Flexible, variations OK | Notes, comments, metadata |

Amounts are not in this table: `NumericComparator` scores 1.0 or 0.0, so set `absolute_tolerance` or `relative_tolerance` in `x-aws-stickler-comparator-config` (as in the example below) instead of a threshold.

**Example:**

```json
{
  "type": "object",
  "properties": {
    "shipment_id": {
      "type": "string",
      "description": "CRITICAL: Wrong ID = wrong warehouse",
      "x-aws-stickler-comparator": "ExactComparator",
      "x-aws-stickler-threshold": 1.0
    },
    "total_amount": {
      "type": "number",
      "description": "Very important: affects billing",
      "x-aws-stickler-comparator": "NumericComparator",
      "x-aws-stickler-comparator-config": {"absolute_tolerance": 0.01}
    },
    "customer_name": {
      "type": "string",
      "description": "Important: allow minor typos",
      "x-aws-stickler-comparator": "LevenshteinComparator",
      "x-aws-stickler-threshold": 0.8
    },
    "driver_notes": {
      "type": "string",
      "description": "Flexible: variations don't affect operations",
      "x-aws-stickler-comparator": "FuzzyComparator",
      "x-aws-stickler-threshold": 0.6
    }
  }
}
```

#### `x-aws-stickler-weight`

**Type:** `number` (positive float, > 0.0)  
**Required:** No  
**Default:** `1.0`

Relative importance of this field in aggregate scoring and weighted averages.

**How Weights Work:**
- Fields with `weight > 1.0` have **greater influence** on overall scores
- Fields with `weight < 1.0` have **less influence** on overall scores
- Used in weighted average calculations: `overall_score = Σ(field_score × weight) / Σ(weight)`

**Weight Selection Guide:**

| Weight Range | Priority Level | Use Case |
|--------------|----------------|----------|
| **2.5 - 3.0** | Critical | Business-critical fields (IDs, amounts, status) |
| **1.5 - 2.0** | High | Important operational fields |
| **1.0** | Normal | Standard fields |
| **0.5 - 0.8** | Low | Nice-to-have fields |
| **0.1 - 0.3** | Minimal | Metadata, debug fields |

**Example:**

```json
{
  "type": "object",
  "properties": {
    "order_id": {
      "type": "string",
      "description": "CRITICAL: Wrong order = wrong customer",
      "x-aws-stickler-comparator": "ExactComparator",
      "x-aws-stickler-threshold": 1.0,
      "x-aws-stickler-weight": 3.0
    },
    "total_amount": {
      "type": "number",
      "description": "Very important: affects billing",
      "x-aws-stickler-comparator": "NumericComparator",
      "x-aws-stickler-comparator-config": {"absolute_tolerance": 0.01},
      "x-aws-stickler-weight": 2.5
    },
    "customer_name": {
      "type": "string",
      "description": "Important but not critical",
      "x-aws-stickler-comparator": "LevenshteinComparator",
      "x-aws-stickler-threshold": 0.8,
      "x-aws-stickler-weight": 1.0
    },
    "internal_notes": {
      "type": "string",
      "description": "Low priority: internal use only",
      "x-aws-stickler-comparator": "FuzzyComparator",
      "x-aws-stickler-threshold": 0.6,
      "x-aws-stickler-weight": 0.3
    }
  }
}
```

#### `x-aws-stickler-clip-under-threshold`

**Type:** `boolean`  
**Required:** No  
**Default:** `true`, except `false` for a free-form `{"type": "object"}`, an array of them, or an array of models

Controls whether similarity scores below threshold are clipped to 0.0. Clipping is **on** for a scalar unless you turn it off, so a field scoring just under its threshold reports `0.0` rather than its raw similarity. A free-form object keeps the partial credit its comparator gives, such as `ANLSStarComparator`'s, unless you set `true`. The default `ExactComparator` scores it `0.0` or `1.0`, so clipping does not change it. Arrays of models also keep partial credit by default.

**How Clipping Works:**
- `true`: Scores below threshold are **set to 0.0** (hard cutoff)
- `false`: Actual similarity scores are **preserved** (soft cutoff)

**Important:** This affects **continuous similarity metrics** but NOT **binary classification** (TP/FP/TN/FN). Binary classification always uses threshold as a hard cutoff.

**When to Use:**

| Setting | Use Case | Effect |
|---------|----------|--------|
| `true` | Critical fields where partial matches are meaningless | A score below threshold becomes 0.0 |
| `false` | Fields where partial similarity has value | Preserves granular similarity information |

**Example:**

```json
{
  "type": "object",
  "properties": {
    "status_code": {
      "type": "string",
      "description": "Either correct or completely wrong",
      "x-aws-stickler-comparator": "ExactComparator",
      "x-aws-stickler-threshold": 1.0,
      "x-aws-stickler-clip-under-threshold": true
    },
    "description": {
      "type": "string",
      "description": "Partial matches still have value",
      "x-aws-stickler-comparator": "LevenshteinComparator",
      "x-aws-stickler-threshold": 0.8,
      "x-aws-stickler-clip-under-threshold": false
    }
  }
}
```

### Model-Level Extensions

Add these at the root level of your JSON Schema:

#### `x-aws-stickler-model-name`

**Type:** `string`  
**Required:** No  
**Default:** `"DynamicModel"`

Name of the generated Python class.

```json
{
  "type": "object",
  "x-aws-stickler-model-name": "Invoice",
  "properties": { ... }
}
```

#### `x-aws-stickler-match-threshold`

**Type:** `number` (0.0 to 1.0)  
**Required:** No  
**Default:** `0.7`

Overall matching threshold for the model. Used for Hungarian algorithm matching when comparing lists of objects.

```json
{
  "type": "object",
  "x-aws-stickler-model-name": "LineItem",
  "x-aws-stickler-match-threshold": 0.8,
  "properties": { ... }
}
```

### Complete Real-World Example

Here's a production-ready invoice schema with all extensions:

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

### Using Your Schema

```python
from stickler import StructuredModel
import json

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
result = ground_truth.compare_with(prediction)

print(f"Overall Score: {result['overall_score']:.3f}")  # 0.919
print(f"Invoice ID: {result['field_scores']['invoice_id']:.3f}")  # 1.000 - exact
print(f"Customer: {result['field_scores']['customer_name']:.3f}")  # 0.562 - below its 0.8 threshold, unclipped because clip is false
print(f"Line Items: {result['field_scores']['line_items']:.3f}")  # 1.000 - reordered, still matched
```

### Quick Reference

Every extension, its default, and the default threshold for each field position are listed in [Evaluation: Extension Reference](https://awslabs.github.io/stickler/Guides/Evaluation/#extension-reference).

### Additional Resources

- **Complete examples**: [`examples/scripts/json_schema_demo.py`](examples/scripts/json_schema_demo.py)
- **Dynamic model creation**: [`docs/StructuredModel_Dynamic_Creation.md`](docs/StructuredModel_Dynamic_Creation.md)
- **Comparator details**: [`src/stickler/comparators/Comparators.md`](src/stickler/comparators/Comparators.md)

## Use cases

### Physical AI: 3D detection

A detection benchmark counts an object predicted in the wrong place, or with the wrong class, as one miss plus one false alarm. By default Stickler still pairs it when the rest of the object agrees, so a regressed detector can read as a match. `ComparableField(required_match=True)` makes a field a veto when objects are paired in a list: a pair whose required field is below its threshold is excluded, and an object left with no allowed partner counts as a false negative or a false alarm, as a detector benchmark counts it.

```python
from stickler import ComparableField, ExactComparator, NumericComparator, StructuredModel

class Det(StructuredModel):
    cls: str = ComparableField(comparator=ExactComparator(), threshold=1.0, required_match=True)
    x: float = ComparableField(comparator=NumericComparator(absolute_tolerance=0.5), required_match=True)
    y: float = ComparableField(comparator=NumericComparator(absolute_tolerance=0.5), required_match=True)
    z: float = ComparableField(comparator=NumericComparator(absolute_tolerance=0.5), required_match=True)
```

`PointDistanceComparator` scores 2D or 3D points by Euclidean distance, and `AngleComparator` scores headings by their shortest difference around the circle. A point field cannot be `required_match`, which accepts only `str`, `int`, `float` and `bool` fields, so a required position is separate float fields, as above.

Notebook: [`Warehouse_3D_Detection_Regression.ipynb`](examples/notebooks/Warehouse_3D_Detection_Regression.ipynb) scores synthetic regressed predictions against real warehouse ground truth from NVIDIA Physical AI SmartSpaces. It shows a checkpoint that lost about 10% of people passing a CI gate under the default schema, and failing it under `required_match`. It runs on CPU in about 6 minutes, plus a 341 MB download.

### Decision models

A decision model answers a typed question with a probability distribution instead of free text: one option out of a set (`Choice`), a level on an ordered scale (`Score`), or yes or no (`Noul`). Stickler scores those answers against gold labels and answers the deployment question first: if you accept every decision above a confidence threshold, how much is handled automatically, and how much of that is wrong. Accuracy, per-class metrics, the confusion matrix and calibration explain the answer. `stickler.decisions` is experimental.

Guide: [Evaluating Decision Models](https://awslabs.github.io/stickler/Guides/Evaluation/decision-models/). Notebook: [`Evaluate_A_Decider_Model.ipynb`](examples/notebooks/Evaluate_A_Decider_Model.ipynb) scores a decider on 100 support tickets, offline. Its stored responses are synthetic placeholders, so its numbers are not a measurement of any model.

## Examples

Check out the `examples/` directory for more detailed usage examples and notebooks.

# A note for AI assisted coding agents
- The project uses coding assistant agnostic context files, like README.md and AGENTS.md
- When working in a directory, always look for a README.md and/or AGENTS.md file for important context about the directory/code contained within.
- Read this [AGENTS.md](./AGENTS.md) file for more information
