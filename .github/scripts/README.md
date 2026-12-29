# CI Helper Scripts

Scripts invoked by workflows under `.github/workflows/`.

| Script | Used by | Purpose |
| --- | --- | --- |
| `check_uv_cooldown.py` | `security.yaml` (`cooldown` job) | Verifies the 7-day `uv` dependency cooldown in `pyproject.toml` and `uv.lock`, failing on stale `exclude-newer-package` exemptions on pushes to `dev` and warning on pull requests. Tested by `tests/test_check_uv_cooldown.py`. |
