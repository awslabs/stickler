---
title: Agentic Development
description: "Instructions for AI agents that use Stickler to evaluate structured output."
---

# Agentic Development

This page is for AI agents that use Stickler to evaluate structured output: choosing a configuration, running the evaluation and reading the result. For agents changing Stickler itself, see [Working with AI coding assistants](../../Getting-Started/Contributing/README.md#working-with-ai-coding-assistants).

## If you have a Pydantic model, use `stickler.evaluate`

`stickler.evaluate(gt, pred)` takes two instances of the same Pydantic class and needs no configuration. Call `.explain()` on the result to see the comparator, threshold and score chosen for each field, then tune only the fields that need it. The result has the same typed attributes for every document: read `result.failures` for what went wrong, `result["path.to.field"]` for one field, and `result.model_dump_json()` for a machine-readable copy ([JSON Schema](../../API-Reference/eval-result.schema.json)). See [Result Objects](../../API-Reference/results.md). See [Choosing a Configuration Path](../../Getting-Started/choosing-a-configuration-path.md).

## Generating a JSON Schema config

The `x-aws-stickler-*` JSON Schema extensions are particularly valuable for AI agent workflows:

- **AI agents can generate JSON Schema from examples or specifications** -- no Python code needed to define evaluation criteria.
- **Evaluation configuration is declarative** -- agents can read and modify JSON Schema without understanding Python internals.
- **Perfect for automated pipelines** -- an agent can create a schema, configure comparators and thresholds, and run evaluation entirely through JSON configuration.

```json
{
  "type": "object",
  "x-aws-stickler-model-name": "ExtractedDocument",
  "properties": {
    "document_id": {
      "type": "string",
      "x-aws-stickler-comparator": "ExactComparator",
      "x-aws-stickler-weight": 3.0
    },
    "extracted_text": {
      "type": ["string", "null"],
      "x-aws-stickler-comparator": "LevenshteinComparator",
      "x-aws-stickler-threshold": 0.7,
      "x-aws-stickler-weight": 2.0
    }
  },
  "required": ["document_id", "extracted_text"]
}
```

An AI agent can produce this schema from a natural language description of the evaluation requirements and then pass it to `StructuredModel.from_json_schema()`.

A field listed in `required` raises a validation error on a real `None` unless its type includes `"null"`, so the template types `extracted_text` as `["string", "null"]`; see [Optional fields and `null`](../../Advanced/dynamic-models.md#optional-fields-and-null).

## Markdown-Scrapable Documentation

The MkDocs documentation site is structured for AI agent consumption:

- Clean markdown with consistent heading hierarchy
- Cross-references using relative paths for navigability
- Each page covers one concept or topic

AI agents that scrape documentation (e.g., for RAG pipelines or context retrieval) will find the structure predictable and easy to parse.

## Recommended Workflows

### Evaluating GenAI output

When an AI agent needs to evaluate structured output from a GenAI system:

1. If the output already has a Pydantic model, call `stickler.evaluate(gt, pred)`, then read `.failures` and `.explain()`
2. Otherwise define a `StructuredModel` matching the expected output schema, choosing comparators by field semantics (IDs get Exact, text gets Levenshtein, numbers get Numeric)
3. Set thresholds and weights based on business impact
4. Call `stickler.evaluate(gt, pred)` for one pair or use `BulkStructuredModelEvaluator` for batch processing

### Building automated evaluation pipelines

For automated pipelines where evaluation criteria are configured externally:

1. Use the JSON Schema approach with `x-aws-stickler-*` extensions
2. Load schemas from files or a configuration service
3. Create models at runtime with `StructuredModel.from_json_schema()`
4. Use `BulkStructuredModelEvaluator` for batch processing with `save_metrics()` for persistent results

## Example Agent Instructions

Below is an example of what instructions for an AI agent working with Stickler might contain. This could be placed in a `.rules` file, a system prompt, or any agent configuration mechanism:

```
When evaluating structured outputs:
1. If the output has a Pydantic model, get a baseline with
   stickler.evaluate(gt, pred).explain(): it shows the comparator,
   threshold and score chosen for each field
2. To change a field, configure only that field in a JSON Schema with
   "x-aws-stickler-infer-unspecified": true, so the other fields keep
   their inferred choice (a hand-written StructuredModel infers nothing)
3. Set weights based on business impact (2.5-3.0 critical, 1.0 normal, 0.1-0.3 minimal)
4. Score one document with stickler.evaluate(gt, pred). Print the result
   to see what failed, and read result.failures in code
5. Use BulkStructuredModelEvaluator for batch processing
6. Call gt.compare_with(pred, ...) only for confidence metrics,
   bounding-box metrics, recall_with_fd or map/reduce
```

These instructions give an AI agent enough context to use Stickler effectively without needing to read the full documentation.

## Resources

- [Choosing a Configuration Path](../../Getting-Started/choosing-a-configuration-path.md)
- [JSON Schema Extensions](../Evaluation/README.md)
- [Bulk Evaluation Guide](../Evaluation/bulk-evaluation.md)

- [Best Practices Overview](README.md)
