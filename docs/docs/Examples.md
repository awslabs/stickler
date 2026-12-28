---
title: Examples
---

# Examples

Start with the first row for the shortest path from a Pydantic model to an evaluation. The table is ordered from first use through advanced workflows. It covers every top-level notebook and runnable Python script; fixture helpers and image/data assets support those examples and are not standalone examples.

Install the core package with `uv sync` from the repository root, or install the project before running an example. Install the listed extra only when you need it.

| Order | Example | What it teaches | Additional install | Credentials / network |
| ---: | --- | --- | --- | --- |
| 1 | [`notebooks/Ultra_Quick_Start.ipynb`](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Ultra_Quick_Start.ipynb) | Evaluate an existing Pydantic model with inferred field comparators and explainable results. | None beyond core Stickler dependencies. | No. |
| 2 | [`scripts/quick_start.py`](https://github.com/awslabs/stickler/blob/main/examples/scripts/quick_start.py) | Define a `StructuredModel`, compare objects and lists, and read evaluation metrics. | None. | No. |
| 3 | [`notebooks/Quick_start.ipynb`](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Quick_start.ipynb) | Interactive introduction to structured models, object and list comparison, and metrics. | Jupyter. | No. |
| 4 | [`notebooks/Complex_nested_structure.ipynb`](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Complex_nested_structure.ipynb) | Evaluate nested objects, optional fields, lists, and error details. | Jupyter. | No. |
| 5 | [`scripts/json_schema_demo.py`](https://github.com/awslabs/stickler/blob/main/examples/scripts/json_schema_demo.py) | Build and evaluate models from JSON Schema. | None. | No. |
| 6 | [`notebooks/StructuredModel_Export.ipynb`](https://github.com/awslabs/stickler/blob/main/examples/notebooks/StructuredModel_Export.ipynb) | Import a JSON Schema and export a model schema. | Jupyter. | No. |
| 7 | [`scripts/model_from_json_demo.py`](https://github.com/awslabs/stickler/blob/main/examples/scripts/model_from_json_demo.py) | Create models dynamically from JSON configuration. | None. | No. |
| 8 | [`scripts/json_to_evaluation_demo.py`](https://github.com/awslabs/stickler/blob/main/examples/scripts/json_to_evaluation_demo.py) | Run a full JSON configuration and data evaluation workflow. | None. | No. |
| 9 | [`notebooks/Custom_Comparator_Demo.ipynb`](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Custom_Comparator_Demo.ipynb) | Implement a custom comparator and compare it with built-in comparators. | Jupyter and `pandas` (available in the `dev` extra). | No. |
| 10 | [`notebooks/Date_Comparator_Demo.ipynb`](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Date_Comparator_Demo.ipynb) | Compare normalized, partial, ranged, and ambiguous dates deterministically. | Jupyter and `pandas` (available in the `dev` extra). | No. |
| 11 | [`scripts/date_comparator_examples.py`](https://github.com/awslabs/stickler/blob/main/examples/scripts/date_comparator_examples.py) | Generate a CSV of date-comparison cases for review. | None. | No. |
| 12 | [`scripts/non_match_analysis_demo.py`](https://github.com/awslabs/stickler/blob/main/examples/scripts/non_match_analysis_demo.py) | Diagnose false discoveries, false alarms, and missing predictions. | None. | No. |
| 13 | [`scripts/confidence_score_demo.py`](https://github.com/awslabs/stickler/blob/main/examples/scripts/confidence_score_demo.py) | Work with rich values and field confidence metadata. | None. | No. |
| 14 | [`notebooks/Confidence_Estimation.ipynb`](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Confidence_Estimation.ipynb) | Check whether single-document confidence tracks correctness. | Jupyter. | No. |
| 15 | [`notebooks/Bulk_Confidence_AUROC.ipynb`](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Bulk_Confidence_AUROC.ipynb) | Measure confidence calibration across documents and fields. | Jupyter. | No. |
| 16 | [`notebooks/Review_Efficiency_Exploration.ipynb`](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Review_Efficiency_Exploration.ipynb) | Visualize confidence-guided review against random sampling. | Jupyter and `matplotlib` (available in the `dev` extra). | No. |
| 17 | [`scripts/bulk_evaluation_demo.py`](https://github.com/awslabs/stickler/blob/main/examples/scripts/bulk_evaluation_demo.py) | Evaluate larger datasets with streaming and aggregate metrics. | None. | No. |
| 18 | [`notebooks/Map_Reduce_Evaluation.ipynb`](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Map_Reduce_Evaluation.ipynb) | Save per-document results and aggregate them into bulk metrics. | Jupyter. | No. |
| 19 | [`scripts/aggregate_metrics_demo.py`](https://github.com/awslabs/stickler/blob/main/examples/scripts/aggregate_metrics_demo.py) | Inspect hierarchical aggregate field metrics. | None. | No. |
| 20 | [`scripts/print_results_demo.py`](https://github.com/awslabs/stickler/blob/main/examples/scripts/print_results_demo.py) | Format evaluation results and confusion matrices for terminal output. | None. | No. |
| 21 | [`scripts/html_report_demo.py`](https://github.com/awslabs/stickler/blob/main/examples/scripts/html_report_demo.py) | Create a browsable HTML report from evaluation results. | `reporting` extra. | No. |
| 22 | [`notebooks/Document_Packet_Splitting.ipynb`](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Document_Packet_Splitting.ipynb) | Compare classification and clustering/order metrics for packet splits. | `docsplit` extra. | No. |
| 23 | [`scripts/doc_split_demo.py`](https://github.com/awslabs/stickler/blob/main/examples/scripts/doc_split_demo.py) | Evaluate a simulated document packet split. | `docsplit` extra. | No. |
| 24 | [`scripts/bert_comparator_demo.py`](https://github.com/awslabs/stickler/blob/main/examples/scripts/bert_comparator_demo.py) | Compare extracted text semantically with BERTScore. | `bert` extra; first run downloads model weights. | No credentials; network needed for model download. |
| 25 | [`scripts/llm_comparator_demo.py`](https://github.com/awslabs/stickler/blob/main/examples/scripts/llm_comparator_demo.py) | Use an LLM comparator for semantic field matching. | `llm` extra. | AWS credentials and Bedrock model access. |
| 26 | [`scripts/strands_agent_eval_demo.py`](https://github.com/awslabs/stickler/blob/main/examples/scripts/strands_agent_eval_demo.py) | Score structured output from a Strands agent; falls back to a fabricated prediction when no live call works. | `llm` extra for the live agent. | AWS credentials and Bedrock access for live inference; fallback is offline. |
| 27 | [`notebooks/Strands_Evals_Offline_Agent.ipynb`](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Strands_Evals_Offline_Agent.ipynb) | Inspect a recorded-format agent exchange and score it without live inference. | `llm` extra. | No. |
| 28 | [`notebooks/Strands_Evals_Evaluator.ipynb`](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Strands_Evals_Evaluator.ipynb) | Use Stickler as an offline Strands Evals evaluator. | `strands-agents-evals[stickler]>=1.6.0`. | No. |
| 29 | [`notebooks/Evaluate_A_Decider_Model.ipynb`](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Evaluate_A_Decider_Model.ipynb) | Evaluate decision models, confidence thresholds, calibration, and intervals offline; includes an optional live section. | Jupyter; optional live section needs `strands-decider`. | No credentials; optional live section downloads several GB of model weights from Hugging Face. |
| 30 | [`notebooks/Strands_Evals_FCC_Live_Agent.ipynb`](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Strands_Evals_FCC_Live_Agent.ipynb) | Run a live extraction agent over FCC invoices and inspect field-level results. | Jupyter and `strands-agents-evals[stickler]>=1.6.0`. | AWS credentials with Bedrock access; downloads dataset files from Hugging Face. |
