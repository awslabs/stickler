# Examples Directory

This directory contains comprehensive examples demonstrating the core functionality of the stickler library for structured object evaluation and comparison.

## 🚀 Quick Start

**Too lazy to configure anything? Start here:**
- [`notebooks/Ultra_Quick_Start.ipynb`](notebooks/Ultra_Quick_Start.ipynb) - Score a vanilla Pydantic model with **zero configuration** via `stickler.evaluate(gt, pred)`
- [`scripts/strands_agent_eval_demo.py`](scripts/strands_agent_eval_demo.py) - Evaluate a Strands agent's structured output in one line

**Want to see the full comparator API:**
- [`scripts/quick_start.py`](scripts/quick_start.py) - Essential functionality demonstration
- [`notebooks/Quick_start.ipynb`](notebooks/Quick_start.ipynb) - Interactive Jupyter notebook

## 📚 Example Files

### 0. Zero-Config Evaluation (No Setup)
- **`scripts/strands_agent_eval_demo.py`** - Evaluate a Strands agent with `stickler.evaluate`
  - No `StructuredModel`, comparators, thresholds, or schema
  - Comparator/threshold inferred per field from the Pydantic model
  - `.explain()` shows (and lets you defend) every decision
  - Runs with or without the `[llm]` extra (falls back to a fabricated prediction)

### 1. Basic Usage
- **`scripts/quick_start.py`** - Core functionality in 5 minutes
  - Individual object comparison
  - List comparison with Hungarian algorithm
  - Basic evaluation metrics

### 2. Advanced Features  
- **`scripts/non_match_analysis_demo.py`** - Debugging and error analysis
  - Detailed non-match reporting
  - Error classification (FD, FA, FN)
  - Actionable debugging insights
  
- **`scripts/bulk_evaluation_demo.py`** - Large-scale evaluation
  - Memory-efficient processing
  - Batch processing capabilities
  - Performance comparison

- **`scripts/print_results_demo.py`** - Beautiful results formatting
  - Colored terminal output with visual bars
  - Works with all evaluation result types
  - Field filtering and sorting options

- **`scripts/model_from_json_demo.py`** - Dynamic model creation
  - Configuration-driven model creation
  - A/B testing different field configurations
  - JSON/YAML configuration loading
  - Error handling and validation examples

- **`scripts/json_to_evaluation_demo.py`** - Complete JSON workflow (NEW!)
  - Zero Python object construction required
  - JSON configuration + JSON data → evaluation
  - Complex nested structures and list matching
  - Production-ready JSON-driven evaluation

- **`scripts/bert_comparator_demo.py`** - BERTComparator for document extraction eval
  - Semantic similarity via BERTScore (token-level embedding matching)
  - Threshold tuning for paraphrased LLM outputs
  - StructuredModel integration with mixed comparators
  - Requires `--extra bert` (torch, bert-score, evaluate)

### 3. Interactive Notebooks
- **`notebooks/Ultra_Quick_Start.ipynb`** - Zero-config evaluation of a vanilla Pydantic model
  - `stickler.evaluate(gt, pred)` with no `StructuredModel`, comparators, or thresholds
  - Handles enums, dates, optionals, and nested lists automatically
  - `.explain()` to inspect and defend every inferred decision

- **`notebooks/Quick_start.ipynb`** - Interactive introduction
  - Step-by-step guided examples  
  - Individual and list comparison
  - Metrics interpretation

- **`notebooks/Complex_nested_structure.ipynb`** - Advanced structures
  - Deeply nested object evaluation
  - Optional field handling
  - Complex error analysis

- **`notebooks/Confidence_Estimation.ipynb`** - Single-document confidence evaluation
  - Rich value pattern in JSON (confidence, bbox, or value-only)
  - Per-field confidence metrics and coverage
  - Nested object path handling

- **`notebooks/Bulk_Confidence_AUROC.ipynb`** - Dataset-level confidence evaluation
  - Bulk AUROC, Brier Score, ECE with bin data
  - Per-field breakdowns and side-by-side model comparison
  - State merge for distributed evaluation

- **`notebooks/Map_Reduce_Evaluation.ipynb`** - Production map/reduce pattern
  - Compare individual docs (map), save to JSONL
  - Aggregate from JSONL (reduce) with full confidence metrics
  - Verify direct bulk vs JSONL replay produce identical results

- **`notebooks/Strands_Evals_Offline_Agent.ipynb`** - What a Strands agent actually returns
  - Tool spec, raw tool-use JSON, parsed object, score — one step per cell
  - A stored exchange replayed through a stub model provider: real code path, no credentials
  - The stored response is hand-authored to the Bedrock wire format, not captured; one command re-records it
  - Scores with `stickler.evaluate()` directly, so no Strands Evals install is needed

- **`notebooks/Strands_Evals_Evaluator.ipynb`** - The `StructuredOutputSimilarity` evaluator for Strands Evals
  - Six invoices broken six different ways, offline and deterministic
  - `report.per_case()` field scores and `report.metrics()` five-category confusion matrix, via `report_cls`
  - Why `test_pass` gates on recall as well as score
  - Needs the evaluator: `pip install "strands-agents-evals[stickler]>=1.6.0"`

- **`notebooks/Evaluate_A_Decider_Model.ipynb`** - Evaluate a decision model (Strands Decider, OpenJev, Jev)
  - 100 support tickets; the System One questions are the eval schema (`model_from_questions`)
  - Per-question accuracy and coverage, per-class metrics, confusion matrix, calibration
  - Accept-or-escalate at a target accuracy, and bootstrap confidence intervals
  - Stored responses are synthetic placeholders, so the scores measure no model; an optional cell runs Strands Decider locally

- **`notebooks/Strands_Evals_FCC_Live_Agent.ipynb`** - The same evaluator against a live agent
  - Five real FCC invoices, downloaded from the HuggingFace datasets server at run time
  - Extracted by Claude Haiku through Bedrock, so it needs `AWS_PROFILE` with Bedrock access
  - Runs on inferred configuration first, then repeats it with declared comparators and thresholds
  - Outputs are empty until you run it yourself

- **`notebooks/Warehouse_3D_Detection_Regression.ipynb`** - Physical AI: 3D detection regression in a warehouse
  - Real ground truth from NVIDIA Physical AI SmartSpaces (CC-BY-4.0), 341 MB, downloaded at a pinned revision
  - Three schemas side by side: default `match_threshold`, `match_threshold = 1.0`, and `ComparableField(required_match=True)`
  - Headline: only `required_match` makes Stickler's default report count like a detector; without it a checkpoint that lost 10% of people reads recall 0.97 and passes the gate
  - Also a near-vehicle safety slice, a rare-class collapse, `non_matches` on a scene map, a nuScenes-style greedy cross-check and a pass/fail CI gate
  - CPU only, about 6 min plus the download, about 2.2 GB peak memory
  - Needs `required_match`, new in 1.1.0; until it ships, install the commit the notebook pins: `pip install "git+https://github.com/awslabs/stickler@545da9f16f85cd836652bd4184d1b00fa80f1d46" "huggingface_hub>=0.25" "matplotlib>=3.8"`
  - The four charts are also saved in `examples/notebooks/img/warehouse_*.png` so they show without running it; re-export them when the results hash changes

## 🎯 What Each Example Demonstrates

| Example | Individual Objects | List Comparison | Nested Structures | Error Analysis | Large Scale | Pretty Print |
|---------|:------------------:|:---------------:|:-----------------:|:--------------:|:-----------:|:------------:|
| `strands_agent_eval_demo.py` | ✅ | ✅ | ✅ | ✅ | ➖ | ➖ |
| `Ultra_Quick_Start.ipynb` | ✅ | ✅ | ✅ | ✅ | ➖ | ➖ |
| `quick_start.py` | ✅ | ✅ | ➖ | ➖ | ➖ | ➖ |
| `non_match_analysis_demo.py` | ✅ | ✅ | ✅ | ✅ | ➖ | ➖ |
| `bulk_evaluation_demo.py` | ✅ | ➖ | ➖ | ➖ | ✅ | ➖ |
| `print_results_demo.py` | ✅ | ➖ | ➖ | ➖ | ➖ | ✅ |
| `Quick_start.ipynb` | ✅ | ✅ | ➖ | ➖ | ➖ | ✅ |
| `Complex_nested_structure.ipynb` | ✅ | ✅ | ✅ | ✅ | ➖ | ✅ |

## 🏃‍♂️ Running the Examples

### Python Scripts
```bash
# Basic functionality
python examples/scripts/quick_start.py

# Error analysis and debugging
python examples/scripts/non_match_analysis_demo.py

# Large-scale evaluation  
python examples/scripts/bulk_evaluation_demo.py
```

### Jupyter Notebooks
```bash
# Start Jupyter
jupyter notebook

# Open notebooks in examples/notebooks/
# - Quick_start.ipynb
# - Complex_nested_structure.ipynb
```

## 🎯 Key Concepts Demonstrated

### 1. **Individual Object Comparison**
Compare two structured objects field-by-field:
- Configure comparison rules per field
- Weight fields by importance
- Get detailed similarity scores

### 2. **List Comparison (Main Strength!)**
Optimally match objects in lists using Hungarian algorithm:
- Handle different ordering
- Manage missing/extra objects  
- Classify matches vs. non-matches

### 3. **Complex Nested Structures**
Evaluate hierarchical data with multiple nesting levels:
- Nested objects within objects
- Lists of objects within objects
- Optional fields and missing data

### 4. **Error Analysis & Debugging**
Identify specific issues in your data:
- False Discoveries (wrong values)
- False Alarms (extra fields)
- False Negatives (missing fields)

### 5. **Scalable Evaluation**
Process large datasets efficiently:
- Memory-efficient streaming
- Batch processing capabilities
- Progress tracking and metrics

## 🚀 Perfect Use Cases

The examples demonstrate evaluation scenarios for:

- **Document Extraction** - Invoices, forms, receipts
- **OCR Quality Assessment** - Text extraction accuracy
- **Entity Extraction** - Named entity recognition
- **ML Model Evaluation** - Structured output validation
- **Data Quality Monitoring** - Production system assessment

## 💡 Next Steps

1. **Start with `quick_start.py`** to understand the basics
2. **Explore notebooks** for interactive learning
3. **Use `non_match_analysis_demo.py`** for debugging real data
4. **Scale up with `bulk_evaluation_demo.py`** for production use
5. **Adapt examples** to your specific data structures

## 📖 Documentation

For comprehensive documentation, see:
- [Main README](../README.md)
- [Comparators Guide](../src/stickler/comparators/Comparators.md)
- [StructuredModel README](../src/stickler/structured_object_evaluator/README.md)

## 🔧 Troubleshooting

If examples don't run:
1. Install dependencies: `uv sync` (if developing) or `pip install stickler-eval` (if using from PyPI)
2. Check Python version: Requires Python 3.10 or later
3. Verify installation: `python -c "import stickler; print('Success!')"`

## 🎉 Key Insight

The **Hungarian algorithm for list matching** is what makes this library special - it finds optimal pairings between objects even when they're in different orders or partially missing. This is demonstrated throughout the examples and is the core strength for real-world structured data evaluation.
