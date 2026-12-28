---
title: Examples
description: "Notebooks and scripts you can run, grouped by what you want to do."
---

# Examples

Each example is a notebook or a script that you can run and change. If you're new to Stickler, open the [Ultra Quick Start](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Ultra_Quick_Start.ipynb) notebook first.

## Set up

The examples are in the Stickler repository, so you need a copy of it and [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
git clone https://github.com/awslabs/stickler.git
cd stickler
uv sync
```

To run a script:

```bash
uv run python examples/scripts/quick_start.py
```

To open the notebooks:

```bash
uv run --with jupyter jupyter lab examples/notebooks
```

That's all you need for most of them, and they run without an AWS account. The [last group](#examples-with-extra-requirements) says what else each example needs. When it names an extra, install it with `uv sync --extra`, as in `uv sync --extra llm`.

## Start here

| Example | Type | What you'll do |
|---|---|---|
| [Ultra Quick Start](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Ultra_Quick_Start.ipynb) | Notebook | Score a Pydantic model you already have, and see why each field passed or failed. |
| [Quick start](https://github.com/awslabs/stickler/blob/main/examples/scripts/quick_start.py) | Script | Choose how each field is compared, then score objects and lists. |
| [Quick start, step by step](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Quick_start.ipynb) | Notebook | The same ideas as the script, with explanations along the way. |
| [Nested data](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Complex_nested_structure.ipynb) | Notebook | Score objects that contain lists, optional fields and other objects. |

## Load your settings from JSON

| Example | Type | What you'll do |
|---|---|---|
| [Start from a JSON Schema](https://github.com/awslabs/stickler/blob/main/examples/scripts/json_schema_demo.py) | Script | Build a model from a JSON Schema and score with it. |
| [Import and export a schema](https://github.com/awslabs/stickler/blob/main/examples/notebooks/StructuredModel_Export.ipynb) | Notebook | Load a model from a JSON Schema, then save it back out. |
| [Start from a Stickler config](https://github.com/awslabs/stickler/blob/main/examples/scripts/model_from_json_demo.py) | Script | Build a model from Stickler's own JSON format. |
| [JSON from start to finish](https://github.com/awslabs/stickler/blob/main/examples/scripts/json_to_evaluation_demo.py) | Script | Load both the settings and the data from JSON, then score them. |

## Compare dates and custom types

| Example | Type | What you'll do |
|---|---|---|
| [Dates](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Date_Comparator_Demo.ipynb) | Notebook | Compare dates written in different formats, partial dates, date ranges and ambiguous dates. |
| [Date test cases](https://github.com/awslabs/stickler/blob/main/examples/scripts/date_comparator_examples.py) | Script | Write a CSV of date comparisons that you can look through. |
| [Write your own comparator](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Custom_Comparator_Demo.ipynb) | Notebook | Build a comparator for your own data and see how it differs from the built-in ones. |

## Understand and share results

| Example | Type | What you'll do |
|---|---|---|
| [Find out what went wrong](https://github.com/awslabs/stickler/blob/main/examples/scripts/non_match_analysis_demo.py) | Script | List the wrong, missing and invented values in a prediction. |
| [Print results](https://github.com/awslabs/stickler/blob/main/examples/scripts/print_results_demo.py) | Script | Show scores and counts in the terminal. |
| [HTML report](https://github.com/awslabs/stickler/blob/main/examples/scripts/html_report_demo.py) | Script | Create a report you can open in a browser. |

## Score a whole test set

| Example | Type | What you'll do |
|---|---|---|
| [Many documents](https://github.com/awslabs/stickler/blob/main/examples/scripts/bulk_evaluation_demo.py) | Script | Score documents one at a time and get totals at the end. |
| [Totals for nested fields](https://github.com/awslabs/stickler/blob/main/examples/scripts/aggregate_metrics_demo.py) | Script | See how the counts for nested fields add up. |
| [Split the work up](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Map_Reduce_Evaluation.ipynb) | Notebook | Save a result for each document, then combine them later. |

## Use confidence scores

These are for AI output that says how confident it is in each value.

| Example | Type | What you'll do |
|---|---|---|
| [Add confidence to a prediction](https://github.com/awslabs/stickler/blob/main/examples/scripts/confidence_score_demo.py) | Script | Attach a confidence score to each value and read it back. |
| [Check one document](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Confidence_Estimation.ipynb) | Notebook | See whether the AI is more confident when it's right. |
| [Check many documents](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Bulk_Confidence_AUROC.ipynb) | Notebook | Measure how well confidence predicts correctness across a test set. |
| [Decide what to review](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Review_Efficiency_Exploration.ipynb) | Notebook | See how many more mistakes people catch when they review the least confident values first. |

## Split document packets

These are for AI that splits one large file into separate documents.

| Example | Type | What you'll do |
|---|---|---|
| [Score a split, step by step](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Document_Packet_Splitting.ipynb) | Notebook | Check the document types, the page grouping and the page order. |
| [Score a split](https://github.com/awslabs/stickler/blob/main/examples/scripts/doc_split_demo.py) | Script | The same kind of check as a short script. |

## Examples with extra requirements

Each of these needs something beyond the setup above.

| Example | Type | What you'll do | What it needs |
|---|---|---|---|
| [Compare meaning with BERTScore](https://github.com/awslabs/stickler/blob/main/examples/scripts/bert_comparator_demo.py) | Script | Match text that says the same thing in different words, using a model on your machine. | The `bert` extra. The first run downloads the model. |
| [Compare meaning with an LLM](https://github.com/awslabs/stickler/blob/main/examples/scripts/llm_comparator_demo.py) | Script | Ask an LLM whether two values mean the same thing. | The `llm` extra and AWS credentials with Amazon Bedrock access. |
| [Score a Strands agent](https://github.com/awslabs/stickler/blob/main/examples/scripts/strands_agent_eval_demo.py) | Script | Run an agent and score what it returns. | The `llm` extra and AWS credentials with Amazon Bedrock access. Without them, it scores a made-up prediction. |
| [Score a recorded agent run](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Strands_Evals_Offline_Agent.ipynb) | Notebook | Look at a saved agent conversation and score its answer. | The `llm` extra. |
| [Use Stickler in Strands Evals](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Strands_Evals_Evaluator.ipynb) | Notebook | Add Stickler to a Strands Evals test run. | `strands-agents-evals[stickler]>=1.6.0`. |
| [Score a live agent on real invoices](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Strands_Evals_FCC_Live_Agent.ipynb) | Notebook | Run an agent over FCC invoices and see how it did on each field. | `strands-agents-evals[stickler]>=1.6.0` and AWS credentials with Amazon Bedrock access. It downloads the invoices from Hugging Face. |
| [Score a decision model](https://github.com/awslabs/stickler/blob/main/examples/notebooks/Evaluate_A_Decider_Model.ipynb) | Notebook | Check a model's decisions and how far you can trust its confidence. | Nothing extra for the main part. The optional live section needs `strands-decider` and downloads several GB. |
