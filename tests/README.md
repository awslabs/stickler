# Stickler Test Suite

Quick reference for running and writing tests.

> **Using uv (recommended):** Commands below use `uv run` so they run in the project's managed environment. If you installed with pip + venv, remove the `uv run` prefix and run the tools directly.

The session-start guard in `conftest.py` requires `stickler` to import from
this checkout's `src/` directory. Otherwise it stops the run with exit code 4
before tests or xdist workers start, including runs of `xfail` tests. Packages
without a `__file__` (such as namespace packages) are rejected too.
If an editable install points elsewhere, run `uv sync --frozen` here or set `PYTHONPATH` to this checkout's
`src/` before running pytest.

## Quick Commands

```bash
# Run all tests
uv run pytest tests/

# Run with verbose output
uv run pytest tests/ -v

# Run with print statements shown
uv run pytest tests/ -v -s

# Run specific module
uv run pytest tests/structured_object_evaluator/

# Run specific test file
uv run pytest tests/structured_object_evaluator/test_comparators.py

# Run specific test
uv run pytest tests/structured_object_evaluator/test_comparators.py::TestLevenshteinComparator::test_exact_match

# Run tests matching pattern
uv run pytest tests/ -k "levenshtein"

# Run with coverage
uv run coverage run -m pytest tests/
uv run coverage report -m

# Run in parallel (faster)
uv run pytest tests/ -n auto
```

## Directory Structure

```
tests/
├── test_readme_examples.py        # README examples, defaults and table coverage
├── test_top_level_exports.py      # Top-level package re-exports
├── test_docs_build.py             # Real MkDocs link-check acceptance builds
├── structured_object_evaluator/   # Core evaluation tests
│   ├── test_structured_model.py           # StructuredModel tests
│   ├── test_comparators.py                # Comparator integration
│   ├── test_integration.py                # End-to-end tests
│   ├── test_edge_cases.py                 # Edge cases
│   ├── test_hungarian_*.py                # List matching
│   └── ...
├── common/
│   ├── comparators/               # Comparator unit tests
│   │   ├── test_exact.py
│   │   ├── test_numeric.py
│   │   └── test_comparators.py
│   └── algorithms/                # Algorithm tests
│       └── test_hungarian.py
├── integrations/                  # Strands Evals contract, snapshot, e2e (see its README)
└── reporting/
    └── html/                      # Report generation tests
```

## Writing Tests

### Basic Test Pattern

```python
from stickler import LevenshteinComparator

def test_exact_match():
    """Test exact string match returns 1.0."""
    comparator = LevenshteinComparator()
    assert comparator.compare("hello", "hello") == 1.0
```

### StructuredModel Test Pattern

```python
from stickler import ComparableField, LevenshteinComparator, StructuredModel

class TestModel(StructuredModel):
    name: str = ComparableField(comparator=LevenshteinComparator())

def test_model_comparison():
    model1 = TestModel(name="John")
    model2 = TestModel(name="John")
    result = model1.compare_with(model2)
    assert result["overall_score"] == 1.0
```

## Naming Conventions

- Test files: `test_<feature>.py`
- Test classes: `Test<Feature>`
- Test functions: `test_<specific_behavior>`

## Full Documentation

See the [Testing Guide](../docs/docs/Getting-Started/Contributing/testing-guide.md) for comprehensive testing best practices.
