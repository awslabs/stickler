---
description: "How to contribute code, tests and documentation to Stickler."
---

# Contributing to Stickler

Welcome to the Stickler contributor documentation. This section provides everything you need to contribute code, tests, and documentation to the project.

## Getting Started

Before contributing, set up your development environment:

1. **[Development Setup](development-setup.md)** - Configure your local environment
2. **[Engine Architecture](architecture.md)** - Understand the comparison engine internals
3. Review the [Testing Guide](testing-guide.md) to understand testing conventions
4. Read the [Code Style Guide](code-style.md) for coding standards

## Guides

| Guide | Description |
|-------|-------------|
| [Engine Architecture](architecture.md) | Internal architecture of the comparison engine |
| [Testing Guide](testing-guide.md) | Test patterns, coverage, and best practices |
| [Code Style](code-style.md) | Naming conventions, linting, type hints |
| [Pull Request Guide](pull-request-guide.md) | Branch workflow, commit messages, PR process |

## Working with AI coding assistants

The root [AGENTS.md](https://github.com/awslabs/stickler/blob/main/AGENTS.md) is the one agents file in the repository; read it first. It points to the `README.md` files that document most directories under `src/`. Not every directory has one, so when a directory has none, `AGENTS.md` asks you to add one.

When an AI agent changes Stickler:

1. Read `AGENTS.md` in the project root
2. Read `README.md` in the directory being changed, if it has one
3. Read [Engine Architecture](architecture.md) before changing the comparison engine
4. Run the tests with `uv run pytest tests/` (see the [Testing Guide](testing-guide.md))

## Quick Reference

### Common Commands

> **Using pip + venv?** Drop the `uv run` prefix and run the tools directly (e.g., `pytest tests/`).

| Task | Command |
|------|---------|
| Run all tests | `uv run pytest tests/` |
| Run with coverage | `uv run coverage run -m pytest tests/ && uv run coverage report` |
| Run specific module tests | `uv run pytest tests/structured_object_evaluator/` |
| Run single test | `uv run pytest tests/path/test_file.py::test_name` |
| Lint check | `uv run ruff check .` |
| Lint fix | `uv run ruff check --fix .` |

### Development Workflow

1. Fork the repository
2. Create a branch from `dev` (not `main`)
3. Make your changes
4. Run tests and linting
5. Submit PR to `dev` branch

### Commit Message Format

Refer to [this guide](https://www.conventionalcommits.org/en/v1.0.0/#examples) for clear conventional commit guidelines

```
type: brief description
```

**Types:** `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`

**Examples:**
```
feat: add NumericComparator tolerance parameter
fix: handle None values in LevenshteinComparator
docs: add testing best practices guide
test: add edge case tests for empty lists
```

## Project Structure

```
stickler/
├── src/stickler/
│   ├── structured_object_evaluator/   # Core evaluation engine
│   ├── comparators/                   # Comparison algorithms
│   ├── algorithms/                    # Matching algorithms
│   ├── utils/                         # Shared utilities
│   └── reporting/                     # Result formatting
├── tests/
│   ├── structured_object_evaluator/   # Core evaluation tests
│   ├── common/                        # Comparator and algorithm tests
│   └── reporting/                     # Report generation tests
├── docs/                              # Documentation (MkDocs)
└── examples/                          # Usage examples
```

## Getting Help

- **Issues:** Report bugs or suggest features via [GitHub Issues](https://github.com/awslabs/stickler/issues)

## Code of Conduct

This project follows the [Amazon Open Source Code of Conduct](https://aws.github.io/code-of-conduct).
