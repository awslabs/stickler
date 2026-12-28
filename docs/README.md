# Stickler Documentation Site

## Overview

The Stickler documentation site is built using [MkDocs](https://www.mkdocs.org/) with the Material theme. The site structure includes conceptual documentation, practical guides, and auto-generated API reference from Python docstrings using mkdocstrings.

Documentation source files are in `docs/` (Markdown), configuration is in `mkdocs.yml`, and the built site outputs to `site/`. Navigation is automatically generated from the directory structure via the awesome-nav plugin. Colors are set in `docs/stylesheets/aws.css`.

## Prerequisites

- Python 3.10 or later

## Installation

Install documentation dependencies:

```bash
uv sync --group docs --frozen
```

> **Using pip + venv?** Run `pip install -e ".[dev]"` — docs dependencies are included. Then run `mkdocs` commands directly without the `uv run` prefix.

This installs MkDocs, Material theme, mkdocstrings for API docs, and the awesome-nav plugin for automatic navigation generation.

## Development

Start the local development server with live reload:

```bash
uv run mkdocs serve --livereload
```

The site will be available at `http://127.0.0.1:8000`. Changes to Markdown files or `mkdocs.yml` will automatically reload the browser.

### Adding Content

- Add new pages as Markdown files in `docs/docs/`
- Navigation is auto-generated from directory structure via the awesome-nav plugin
- Use `README.md` files for section index pages
- API documentation is generated from Python docstrings in `src/stickler/`
- User-facing pages describe current behaviour: no issue or PR numbers, and no release history (history goes in `CHANGELOG.md`). Describe an open limit in words (e.g., "inside list elements, a nested field's `mean_score` is the first matched pair's score") and drop version numbers from pending removal warnings. `docs/docs/Getting-Started/Contributing/` is contributor documentation and is exempt.

### Testing

Verify the site builds without errors:

```bash
uv run mkdocs build
```

This generates the static site in `site/` and reports link diagnostics. An ordinary
build does not fail on warnings; use the checker below to enforce them. Link
validation levels are shared in `mkdocs.yml`, so `mkdocs serve` shows them too.

To run the pull-request check from the repository root:

```bash
uv run --frozen python docs/check_links.py
uv run --frozen pytest tests/test_docs_build.py
```

The checker fails on logged MkDocs warnings and errors, including awesome-nav
failures, orphan pages, missing pages/images/anchors, broken API references, and
unrecognized or absolute links. It tolerates each of the five existing griffe
annotation warnings once per build, identified by logger, file and message in
`check_links.py`. Line numbers may change; duplicate or changed warnings and all
errors fail. All warnings remain visible, and no autorefs warning is exempt. Python
warnings such as `DeprecationWarning` are not routed into the gate. External URLs
are not fetched. Run `make check` from this directory for the same gate.
The read-only `docs-check.yml` workflow
runs for documentation, source, dependency, or checker-workflow changes and never
deploys the site. Its `uv run --only-group docs` installs the docs group without
installing the project; the regular test workflow runs
the checker's tests, and `tests/test_repo_markdown_links.py` checks relative links in
Markdown outside `docs/docs`.

## Deployment

The site is deployed to GitHub Pages automatically via GitHub Actions (`.github/workflows/docs.yml`) on pushes to `main` that modify files in `src/` or `docs/`. This ensures API reference docs stay current when Python source code changes. To deploy manually:

```bash
uv run mkdocs gh-deploy --force
```

This builds the site and pushes it to the `gh-pages` branch using MkDocs' built-in deployment command.

### GitHub Actions Automation

Automatic deployment is configured in `.github/workflows/docs.yml`. The workflow:
- Triggers on pushes to `main` that modify files in `src/`, `docs/`, or the workflow itself
- Installs the stickler package via `uv sync --group docs` so mkdocstrings can import modules and read docstrings
- Deploys to GitHub Pages using `uv run mkdocs gh-deploy --force`

---

> **Note**: A `Makefile` is provided for convenience with targets: `install`, `docs`, `build`, `check`, `deploy`, and `clean`.
