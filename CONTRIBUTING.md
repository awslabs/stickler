# Contributing Guidelines

Thank you for your interest in contributing to Stickler! Whether it's a bug report, new feature, correction, or additional documentation, we greatly value feedback and contributions from our community.

Please read through this document before submitting any issues or pull requests to ensure we have all the necessary
information to effectively respond to your bug report or contribution.


## Quick Start for Contributors

### Prerequisites

- Python 3.10 or later
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (recommended) or pip
- Git

### Setup

```bash
# Clone and setup
git clone https://github.com/awslabs/stickler.git
cd stickler
uv sync

# Verify installation
uv run pytest tests/ -v --tb=short
```

> **Using pip + venv?** All commands below use `uv run`. If you installed with `pip install -e ".[dev]"`, run tools directly (e.g., `pytest` instead of `uv run pytest`).

### Development Workflow

1. Create a branch from `dev`: `git checkout -b feature/your-feature dev`
2. Make your changes
3. Run tests: `uv run pytest tests/`
4. Run linting: `uv run ruff check .`
5. Commit with conventional format: `feat: add new feature`
6. Submit PR to `dev` branch

## Detailed Guides

For comprehensive documentation, see:

| Guide | Description |
|-------|-------------|
| [Development Setup](docs/docs/Getting-Started/Contributing/development-setup.md) | Full environment configuration |
| [Testing Guide](docs/docs/Getting-Started/Contributing/testing-guide.md) | Test patterns and best practices |
| [Code Style](docs/docs/Getting-Started/Contributing/code-style.md) | Naming conventions and linting |
| [Pull Request Guide](docs/docs/Getting-Started/Contributing/pull-request-guide.md) | Branch workflow and PR process |

## Quick Reference

### Common Commands

| Task | Command |
|------|---------|
| Run all tests | `uv run pytest tests/` |
| Run with coverage | `uv run coverage run -m pytest tests/ && uv run coverage report` |
| Run specific tests | `uv run pytest tests/ -k "pattern"` |
| Lint check | `uv run ruff check .` |
| Lint fix | `uv run ruff check --fix .` |

### Commit Message Format

```
type: brief description
```

**Types:** `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`

### Documentation Contributions

Documentation is built with MkDocs and lives in the `docs/` directory.

```bash
# Setup and serve docs locally
cd docs
make install  # Install dependencies
make docs     # Start dev server at http://127.0.0.1:8000
```

When contributing documentation:
- Edit Markdown files in `docs/docs/`
- Follow existing structure and style
- Test locally with `make docs` before submitting PR
- Documentation PRs should also target `dev` branch

See the [Building Documentation](docs/docs/Getting-Started/Contributing/development-setup.md#building-documentation) section for detailed information.

---

## Reporting Bugs/Feature Requests

We welcome you to use the GitHub issue tracker to report bugs or suggest features.

When filing an issue, please check existing open, or recently closed, issues to make sure somebody else hasn't already
reported the issue. Please try to include as much information as you can. Details like these are incredibly useful:

* A reproducible test case or series of steps
* The version of our code being used
* Any modifications you've made relevant to the bug
* Anything unusual about your environment or deployment

If you are reporting *measured* behaviour, in an issue or in a code review, please say which build
produced the numbers, by **file path**:

```python
import stickler, inspect; print(inspect.getfile(stickler))
```

`stickler.__version__` is not sufficient on its own: `dev` and the latest release currently report
the same string, so the version tells you nothing about which of the two you imported. The path does.

`pip install stickler-eval` currently resolves to a release that is behind `dev`, and several
behaviours differ between them, so a measurement taken against an installed copy can be internally
consistent and still describe different code than the branch under discussion. To pin it, use
`PYTHONPATH=/path/to/checkout/src` or `uv run --project /path/to/checkout`.


## Contributing via Pull Requests

Contributions via pull requests are much appreciated. Before sending us a pull request, please ensure that:

1. You are working against the latest source on the **dev** branch.
2. You check existing open, and recently merged, pull requests to make sure someone else hasn't addressed the problem already.
3. You open an issue to discuss any significant work - we would hate for your time to be wasted.

### Pull Request Process

To send us a pull request, please:

1. Fork the repository.
2. Create a feature branch from the **dev** branch (not main).
3. Modify the source; please focus on the specific change you are contributing. If you also reformat all the code, it will be hard for us to focus on your change.
4. Ensure local tests pass.
5. If users can see the change, add a changelog entry as one new file in `changelog.d/`, as [its README](changelog.d/README.md) describes. Don't edit `CHANGELOG.md`: only a release writes it.
6. Commit to your fork using clear commit messages.
7. **Submit your pull request to the dev branch** (not main).
8. Pay attention to any automated CI failures reported in the pull request, and stay involved in the conversation.

### Pull Request Template

When creating a pull request, please use the following template to ensure all necessary information is included:

```
*Issue #, if available:*

*Description of changes:*


By submitting this pull request, I confirm that you can use, modify, copy, and redistribute this contribution, under the terms of your choice.
```

### Branch Guidelines

- **All pull requests must target the `dev` branch**
- The `main` branch is reserved for stable releases
- Use descriptive branch names (e.g., `feature/add-new-validator`, `bugfix/fix-memory-leak`)
- Keep your branch up to date with the latest `dev` branch before submitting

### Commit Message Guidelines

- Use clear and meaningful commit messages
- Follow the format: `type: brief description`
- Types: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`
- Example: `feat: add new data validation algorithm`

Refer to [this guide](https://www.conventionalcommits.org/en/v1.0.0/#examples) for clear commit guidelines <br>

GitHub provides additional document on [forking a repository](https://help.github.com/articles/fork-a-repo/) and
[creating a pull request](https://help.github.com/articles/creating-a-pull-request/).


## Finding contributions to work on

How to pick up an issue depends on whether it has a milestone.

- **No milestone, labelled `help wanted` or `good first issue`:** go ahead. Comment on the issue to claim it, then open a PR. You don't need to wait for a reply from a maintainer. These are small changes that don't change behaviour, such as docs fixes, broken examples, missing tests and removing unused code, and each one says what "done" looks like.
- **Has a milestone** (for example `1.1.0`): ask on the issue before you start. Milestone work is planned for a release and may already be in progress or waiting on a design decision, so a quick check saves you from writing a PR we can't take.
- **No milestone and no label:** ask on the issue first too. It may need a decision before anyone writes code.

If someone has already claimed an issue or opened a PR for it, pick another one, or offer to help on that PR. If a claimed issue has had no activity for two weeks, comment to ask whether it's still in progress before taking it over.


## Maintainers

Current maintainers are listed in [MAINTAINERS.md](MAINTAINERS.md). Maintainer
workflows (issue triage, review bar, project infrastructure) are documented in
the [Maintainer's Guide](https://awslabs.github.io/stickler/Getting-Started/Contributing/maintainers-guide/),
and the release process in [RELEASING.md](RELEASING.md).


## Code of Conduct
This project has adopted the [Amazon Open Source Code of Conduct](https://aws.github.io/code-of-conduct).
For more information see the [Code of Conduct FAQ](https://aws.github.io/code-of-conduct-faq) or contact
opensource-codeofconduct@amazon.com with any additional questions or comments.


## Security issue notifications
If you discover a potential security issue in this project we ask that you notify AWS/Amazon Security via our [vulnerability reporting page](http://aws.amazon.com/security/vulnerability-reporting/). Please do **not** create a public github issue.


## Licensing

See the [LICENSE](LICENSE) file for our project's licensing. We will ask you to confirm the licensing of your contribution.
