---
title: IDP Accelerator Integration
description: "How the AWS IDP Accelerator uses Stickler to evaluate document extraction."
---

# IDP Accelerator Integration

The [AWS Intelligent Document Processing (IDP) Accelerator](https://github.com/aws-solutions-library-samples/accelerated-intelligent-document-processing-on-aws) is an open-source AWS solution for building document processing pipelines. Stickler is the evaluation stage: it measures how accurately the pipeline extracts each field.

## Configure from JSON Schema

Extraction schemas change between document types, so keep the comparison rules in the schema, as `x-aws-stickler-*` extensions, rather than in Python:

```python
import stickler
from stickler import StructuredModel

schema = {
    "type": "object",
    "x-aws-stickler-model-name": "IDPInvoice",
    "properties": {
        "invoice_number": {
            "type": "string",
            "x-aws-stickler-comparator": "ExactComparator",
            "x-aws-stickler-threshold": 1.0,
            "x-aws-stickler-weight": 3.0,
        },
        "invoice_date": {
            "type": ["string", "null"],
            "x-aws-stickler-comparator": "DateComparator",
            "x-aws-stickler-threshold": 1.0,
        },
        "total_amount": {
            "type": ["number", "null"],
            "x-aws-stickler-comparator": "NumericComparator",
            "x-aws-stickler-comparator-config": {"absolute_tolerance": 0.01},
            "x-aws-stickler-weight": 2.5,
        },
    },
    "required": ["invoice_number", "invoice_date", "total_amount"],
}

IDPInvoice = StructuredModel.from_json_schema(schema)

truth = IDPInvoice(invoice_number="INV-0042", invoice_date="2024-03-15", total_amount=None)
extracted = IDPInvoice(invoice_number="INV-0042", invoice_date="March 15, 2024", total_amount=99.5)
print(stickler.evaluate(truth, extracted).field_scores)
# {'invoice_number': 1.0, 'invoice_date': 1.0, 'total_amount': 0.0}
```

Add `"null"` to the type of every field a document may not show, or an explicit `null` fails the document instead of being scored. See [Optional fields and `null`](../../Advanced/dynamic-models.md#optional-fields-and-null) and the [extension reference](../Evaluation/README.md#extension-reference).

## Comparators for document fields

| Field type | Comparator | Rationale |
|---|---|---|
| Invoice and PO numbers | `ExactComparator` | Must be exact for routing and reconciliation |
| Dates | `DateComparator` | Same day in any format scores 1.0 |
| Monetary amounts | `NumericComparator` with `absolute_tolerance` | Allows small rounding differences |
| Names and addresses | `LevenshteinComparator` | Tolerates OCR typos |
| Descriptions and notes | `FuzzyComparator(method="token_sort_ratio")` | Ignores word order |

## Evaluate a batch

- [Bulk Evaluation](../Evaluation/bulk-evaluation.md) scores a batch in one process. Its [weighted overall score](../Evaluation/bulk-evaluation.md#weighted-overall-score) reflects your field weights; `cm_f1` does not.
- [Map/Reduce Evaluation](../../Advanced/map-reduce-evaluation.md) compares each document where it is processed, then aggregates the results.
- [Confidence Evaluation](../Evaluation/confidence-evaluation.md) checks whether extraction confidence predicts errors, which tells you what to send to human review.
