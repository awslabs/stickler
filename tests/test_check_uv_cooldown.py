"""Unit tests for .github/scripts/check_uv_cooldown.py (#574)."""

import datetime as dt
import importlib.util
from pathlib import Path

import pytest

# The script needs tomllib (Python 3.11+); CI also runs this suite on 3.10.
pytest.importorskip("tomllib")

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / ".github" / "scripts" / "check_uv_cooldown.py"
)
_SPEC = importlib.util.spec_from_file_location("check_uv_cooldown", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
check_cooldown = _MODULE.check_cooldown

_NOW = dt.datetime(2026, 12, 29, 0, 0, 0, tzinfo=dt.timezone.utc)


def _write_repo(tmp_path: Path, pyproject: str, uv_lock: str) -> Path:
    (tmp_path / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    (tmp_path / "uv.lock").write_text(uv_lock, encoding="utf-8")
    return tmp_path


_VALID_PYPROJECT = '[tool.uv]\nexclude-newer = "7 days"\n'
_VALID_LOCK = '[options]\nexclude-newer-span = "P7D"\n'


def test_valid_config_passes(tmp_path):
    err, warn = check_cooldown(
        _write_repo(tmp_path, _VALID_PYPROJECT, _VALID_LOCK), now=_NOW
    )
    assert err == []
    assert warn == []


def test_fresh_exemption_passes(tmp_path):
    py = _VALID_PYPROJECT + 'exclude-newer-package = { foo = "2026-12-25T00:00:00Z" }\n'
    err, warn = check_cooldown(_write_repo(tmp_path, py, _VALID_LOCK), now=_NOW)
    assert err == []
    assert warn == []


def test_short_exclude_newer_fails(tmp_path):
    err, _ = check_cooldown(
        _write_repo(tmp_path, '[tool.uv]\nexclude-newer = "1 day"\n', _VALID_LOCK),
        now=_NOW,
    )
    assert any('must be exactly "7 days"' in msg for msg in err)


def test_moved_exclude_newer_key_fails(tmp_path):
    py = '[tool.uv]\nfoo = 1\nexclude-newer = "7 days"\n'
    err, _ = check_cooldown(_write_repo(tmp_path, py, _VALID_LOCK), now=_NOW)
    assert any("first key in [tool.uv]" in msg for msg in err)


def test_wrong_lock_span_fails(tmp_path):
    err, _ = check_cooldown(
        _write_repo(tmp_path, _VALID_PYPROJECT, '[options]\nexclude-newer-span = "P1D"\n'),
        now=_NOW,
    )
    assert any('exclude-newer-span must be "P7D"' in msg for msg in err)


@pytest.mark.parametrize(
    "bad_value",
    [
        "false",
        '"7 days"',
        '"2026-12-01"',
        '"2026-02-30T00:00:00Z"',
    ],
)
def test_invalid_exemption_values_fail(tmp_path, bad_value):
    py = _VALID_PYPROJECT + f"exclude-newer-package = {{ foo = {bad_value} }}\n"
    err, _ = check_cooldown(_write_repo(tmp_path, py, _VALID_LOCK), now=_NOW)
    assert any("must be a valid YYYY-MM-DDTHH:MM:SSZ timestamp" in msg for msg in err)


def test_future_exemption_fails(tmp_path):
    py = _VALID_PYPROJECT + 'exclude-newer-package = { foo = "2027-01-05T00:00:00Z" }\n'
    err, _ = check_cooldown(_write_repo(tmp_path, py, _VALID_LOCK), now=_NOW)
    assert any("in the future" in msg for msg in err)


def test_stale_exemption_warns_on_pr_and_fails_on_dev_push(tmp_path):
    py = _VALID_PYPROJECT + 'exclude-newer-package = { foo = "2026-12-01T00:00:00Z" }\n'
    repo = _write_repo(tmp_path, py, _VALID_LOCK)

    err_pr, warn_pr = check_cooldown(repo, now=_NOW, fail_stale=False)
    assert err_pr == []
    assert any("over 7 days old" in msg for msg in warn_pr)

    err_dev, warn_dev = check_cooldown(repo, now=_NOW, fail_stale=True)
    assert warn_dev == []
    assert any("over 7 days old" in msg for msg in err_dev)


def test_root_uv_toml_fails(tmp_path):
    repo = _write_repo(tmp_path, _VALID_PYPROJECT, _VALID_LOCK)
    (repo / "uv.toml").write_text("", encoding="utf-8")
    err, _ = check_cooldown(repo, now=_NOW)
    assert any("uv.toml" in msg for msg in err)


@pytest.mark.parametrize("key", ["exclude-newer", "exclude-newer-package"])
def test_tool_uv_pip_override_fails(tmp_path, key):
    py = _VALID_PYPROJECT + f'[tool.uv.pip]\n{key} = "1 day"\n'
    err, _ = check_cooldown(_write_repo(tmp_path, py, _VALID_LOCK), now=_NOW)
    assert any(f"[tool.uv.pip] {key}" in msg for msg in err)


@pytest.mark.parametrize(
    "event, ref, code",
    [
        ("push", "refs/heads/dev", 1),
        ("push", "refs/heads/main", 0),
        ("pull_request", "refs/pull/1/merge", 0),
    ],
)
def test_main_fails_stale_only_on_dev_push(tmp_path, monkeypatch, event, ref, code):
    py = _VALID_PYPROJECT + 'exclude-newer-package = { foo = "2020-01-01T00:00:00Z" }\n'
    monkeypatch.chdir(_write_repo(tmp_path, py, _VALID_LOCK))
    monkeypatch.setenv("GITHUB_EVENT_NAME", event)
    monkeypatch.setenv("GITHUB_REF", ref)
    assert _MODULE.main() == code
