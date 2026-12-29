---
title: Document Packet Splitting
description: "Score how well a multi-page packet was split into documents."
---

# Document Packet Splitting

Splitting a multi-page packet means grouping its pages into documents, classifying each document and ordering its pages. Stickler has two metric sets for it, both based on the [DocSplit paper](https://arxiv.org/abs/2602.15958):

| Metric set | Credit | Input |
|---|---|---|
| [Exact-match metrics](#exact-match-metrics) (`DocSplitClassificationMetrics`) | All or nothing per document | One dict per document |
| [Packet score](#packet-score-partial-credit) (`evaluate_packet`) | Partial | One row per page |

Install the `docsplit` extra, which adds pandas:

```bash
pip install "stickler-eval[docsplit]"
```

Both examples below score the same prediction: a three-page invoice whose pages came back in reverse, and a two-page form that is right.

## Exact-match metrics

```python
from stickler.doc_split import DocSplitClassificationMetrics

truth = [
    {"section_id": "s1", "document_class": "invoice", "page_indices": [0, 1, 2]},
    {"section_id": "s2", "document_class": "form", "page_indices": [3, 4]},
]
prediction = [
    {"section_id": "p1", "document_class": "invoice", "page_indices": [2, 1, 0]},
    {"section_id": "p2", "document_class": "form", "page_indices": [3, 4]},
]

metrics = DocSplitClassificationMetrics()
metrics.load_sections(truth, prediction)
results = metrics.calculate_all_metrics()

print(results["page_level_accuracy"]["accuracy"])           # 1.0
print(results["split_accuracy_without_order"]["accuracy"])  # 1.0
print(results["split_accuracy_with_order"]["accuracy"])     # 0.5
```

| Metric | Fraction of |
|---|---|
| `page_level_accuracy` | Pages with the correct document class |
| `split_accuracy_without_order` | True documents matched by a predicted one with the same pages and class |
| `split_accuracy_with_order` | The same, with the pages also in the same order |

`metrics.generate_markdown_report(results)` returns a report.

Each document is a dict:

- `page_indices`: zero-based page positions in the packet, not necessarily consecutive. A page belongs to one document per list. May be nested as `{"split_document": {"page_indices": [...]}}`.
- `document_class`: a string, or `{"type": "invoice"}`.
- `section_id`: optional. IDs need not agree between the two lists.

## Packet score (partial credit)

```python
from stickler.doc_split import evaluate_packet

# (true group, predicted group, true page, predicted page)
rows = [
    ("inv-01", "a", 1, 3),
    ("inv-01", "a", 2, 2),
    ("inv-01", "a", 3, 1),
    ("form-01", "b", 1, 1),
    ("form-01", "b", 2, 2),
]
columns = ("group_id", "group_id_predicted", "page_number", "page_number_predicted")
pages = [dict(zip(columns, row)) for row in rows]

results = evaluate_packet(pages)
print(results["clustering_score"])       # 1.0
print(results["group_ordering_scores"])  # {'form-01': 1.0, 'inv-01': -1.0}
print(results["avg_ordering_score"])     # 0.0
print(results["final_score"])            # 0.5
```

The grouping is perfect and the invoice is fully reversed, so the packet keeps half its score.

| Result key | Range | Meaning |
|---|---|---|
| `v_measure` | [0, 1] | Whether predicted groups are homogeneous and complete |
| `rand_index` | [0, 1] | Pairwise agreement between the groupings |
| `clustering_score` | [0, 1] | `w * v_measure + (1 - w) * rand_index`, where `w` is `v_measure_weight` |
| `group_ordering_scores` | [-1, 1] | Kendall's tau per true document. A single-page document scores 1.0 |
| `avg_ordering_score` | [-1, 1] | Mean of the above |
| `final_score` | [-0.5, 1] with the default weights | `alpha * clustering_score + beta * avg_ordering_score` |

### Input

Pass a list of dicts, a pandas DataFrame, or the path to a CSV file with a header row. Each row is one page:

| Column | Required | Description |
|---|---|---|
| `group_id` | Always | True document, as a string or integer |
| `group_id_predicted` | Always | Predicted document. Labels need not match `group_id`; only the grouping counts |
| `page_number` | Always | True page order in the document. Only relative order counts, so packet-wide numbering works too |
| `page_number_predicted` | Always | Predicted page order |
| `class_label` | With `strict_clustering=True` | True document type |
| `class_label_predicted` | With `strict_clustering=True` | Predicted document type |

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `alpha` | `0.5` | Weight of clustering in `final_score` |
| `beta` | `0.5` | Weight of ordering in `final_score`. Keep `alpha + beta` at 1 |
| `v_measure_weight` | `0.5` | Weight of V-measure against Rand index in `clustering_score` |
| `strict_clustering` | `False` | Put each page with the wrong document type in a group of its own, which lowers `clustering_score` |

## API Reference

::: stickler.doc_split.DocSplitClassificationMetrics

::: stickler.doc_split.packet_evaluation_metrics.evaluate_packet
