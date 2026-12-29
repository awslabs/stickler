# GitHub Actions Workflows

CI/CD workflows for the Stickler project.

| Workflow | Trigger | Purpose |
| --- | --- | --- |
| `run_pytest.yaml` | PR, push to `dev`/`main` | Test suite with coverage (installs `--extra llm --extra bert`) |
| `run_pytest.yaml` (`strands-evals` job) | same | `tests/integrations` against `strands-agents-evals==1.6.0`, installed without its `[stickler]` extra so it tests this checkout, and constrained to `uv.lock` (default, no-extras export). The package is exempt from the 7-day cooldown up to a fixed cutoff after the pinned release; its dependencies are not |
| `lint.yaml` | PR, push to `dev`/`main` | Ruff lint; fails the job on any finding |
| `security.yaml` | PR, push to `dev`/`main` | Bandit + ASH security scans; fails on any actionable ASH finding (reviewed false positives carry an inline `# nosec <rule>` with a reason) or if bandit, detect-secrets or semgrep did not run; uploads `security-reports` artifact even on failure. `cooldown` job runs `.github/scripts/check_uv_cooldown.py` — fails if `[tool.uv] exclude-newer` is not `"7 days"` or not the first key, if `uv.lock` loses `exclude-newer-span = "P7D"`, if a root `uv.toml` exists, if `[tool.uv.pip]` sets `exclude-newer` or `exclude-newer-package`, or if an `exclude-newer-package` entry is not a past `YYYY-MM-DDTHH:MM:SSZ` timestamp (`false` and spans switch the cooldown off); an entry over 7 days old warns on PRs and fails on pushes to `dev`. Not covered: individual lock entry ages, `[tool.uv.sources]` git/URL/path sources, direct-URL `pkg @ https://...` deps, `--exclude-newer*` CLI flags, and `UV_EXCLUDE_NEWER*` workflow env vars |
| `security-pr-comment.yaml` | `workflow_run` after Security Scan | Posts/updates the ASH summary as a PR comment, only on the PR whose head is the scanned commit; skips a cancelled scan and searches every page of comments for its marker |
| `docs.yml` | push to `main` (src/docs paths) | Deploys MkDocs site to GitHub Pages |
| `docs-check.yml` | PR (docs/source/dependency/workflow paths) | Builds docs with the docs group and rejects link/navigation diagnostics; cancels superseded builds; no deployment |
| `workflow.yml` | release published | Builds and publishes to PyPI and TestPyPI (trusted publishing via OIDC) |

## Conventions

`Check Documentation` must remain a non-required check: its path filter means
unrelated PRs do not report a status. Making it required would leave those PRs
waiting indefinitely.

- **SHA pinning**: all `uses:` references are pinned to full 40-character
  commit SHAs with a trailing `# vX.Y.Z` comment (supply-chain hardening;
  mutable tags can be repointed). Dependabot (`.github/dependabot.yml`)
  bumps the SHA and comment together.
- **Locked dependencies**: all `uv sync` / `uv run` invocations use
  `--frozen` so CI resolves exactly what `uv.lock` specifies.
- **Packages outside the lockfile**: install with `uv pip install --python
  .venv` and an exact `==` pin after `uv sync --frozen`, then run with
  `uv run --no-sync`, since a syncing `uv run` reverts to `uv.lock`. The
  `[tool.uv]` cooldown applies, so a release resolves once it is 7 days old.
- **Least privilege**: workflows default to `permissions: contents: read`
  and grant extra scopes per job only where needed.
- **One run per pull request**: the three PR-validating workflows limit `push`
  to `dev` and `main`, because a branch with an open PR fired both events and
  validated the same commit twice. `run_pytest.yaml` and `lint.yaml` also carry
  a `concurrency` group so a superseded PR head is cancelled; a push gets a
  group of its own keyed on `github.run_id`, since a group holds one running
  and one pending run and a third push would cancel the pending one whatever
  `cancel-in-progress` says. `security.yaml` is deliberately left uncancelled:
  `security-pr-comment.yaml` wakes on its completion including a cancellation,
  and fails rather than skips when the `security-reports` artifact is absent.
