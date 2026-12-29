"""Validate repository uv 7-day dependency cooldown configuration."""

import datetime as dt
import os
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import tomllib


def check_cooldown(
    root: Path = Path("."),
    *,
    now: Optional[dt.datetime] = None,
    fail_stale: bool = False,
) -> Tuple[List[str], List[str]]:
    """Return ``(errors, warnings)`` for the uv cooldown configuration under ``root``."""
    err: List[str] = []
    warn: List[str] = []
    current = now if now is not None else dt.datetime.now(dt.timezone.utc)

    text = (root / "pyproject.toml").read_bytes().decode()
    uv = tomllib.loads(text).get("tool", {}).get("uv", {})
    # The first key line under the [tool.uv] header itself; subtables such
    # as [tool.uv.sources] elsewhere in the file don't count.
    body = re.split(r"(?m)^\[tool\.uv\][ \t]*(?:#.*)?$", text, maxsplit=1)
    first = (
        next(
            (
                ln.strip()
                for ln in body[-1].splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ),
            "",
        )
        if len(body) == 2
        else ""
    )
    if uv.get("exclude-newer") != "7 days":
        err.append('pyproject.toml: [tool.uv] exclude-newer must be exactly "7 days"')
    elif not re.match(r"exclude-newer\s*=", first):
        err.append(
            "pyproject.toml: exclude-newer must be the first key in [tool.uv] "
            "(the semgrep cooldown rule only matches it there)"
        )

    pip = uv.get("pip") if isinstance(uv.get("pip"), dict) else {}
    for key in ("exclude-newer", "exclude-newer-package"):
        if key in pip:
            err.append(
                f"pyproject.toml: [tool.uv.pip] {key} overrides the cooldown for "
                "uv pip; remove it"
            )

    exemptions = uv.get("exclude-newer-package") or {}
    if not isinstance(exemptions, dict):
        err.append(
            "pyproject.toml: [tool.uv] exclude-newer-package must be a table of "
            "package = timestamp"
        )
        exemptions = {}
    for pkg, val in exemptions.items():
        where = f"pyproject.toml: exclude-newer-package {pkg} = {val!r}"
        stamp = None
        if isinstance(val, str) and re.fullmatch(
            r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", val
        ):
            try:
                stamp = dt.datetime.fromisoformat(val)
            except ValueError:
                pass
        if stamp is None:
            err.append(
                f"{where} must be a valid YYYY-MM-DDTHH:MM:SSZ timestamp; "
                "false or a span switches the cooldown off for it"
            )
        elif stamp > current:
            err.append(
                f"{where} is in the future, which switches the cooldown off for it until then"
            )
        elif current - stamp > dt.timedelta(days=7):
            msg = (
                f"{where} is over 7 days old; remove it and uv.lock's "
                "[options.exclude-newer-package] entry"
            )
            if fail_stale:
                err.append(msg)
            else:
                warn.append(msg)

    if (root / "uv.toml").exists():
        err.append("uv.toml: it overrides [tool.uv]; remove it")

    lock_data = tomllib.loads((root / "uv.lock").read_bytes().decode())
    if lock_data.get("options", {}).get("exclude-newer-span") != "P7D":
        err.append('uv.lock: [options] exclude-newer-span must be "P7D"')

    return err, warn


def main() -> int:
    fail_stale = (
        os.environ.get("GITHUB_EVENT_NAME") == "push"
        and os.environ.get("GITHUB_REF") == "refs/heads/dev"
    )
    err, warn = check_cooldown(Path("."), fail_stale=fail_stale)
    for msg in warn:
        print(f"::warning::{msg}")
    for msg in err:
        print(f"::error::{msg}")
    if err:
        print(
            "Dependency cooldown weakened; see the uv.lock section of AGENTS.md.",
            file=sys.stderr,
        )
        return 1
    print('uv cooldown intact: exclude-newer = "7 days", span P7D')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
