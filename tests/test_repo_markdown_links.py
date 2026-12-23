"""Relative links in Markdown outside the MkDocs site must resolve.

`docs/check_links.py` covers `docs/docs`; this covers every other README and guide.
"""

import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
FILES = [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")] + [
    path for top in ("src", "tests", "examples") for path in (ROOT / top).rglob("*.md")
]
CODE = re.compile(r"^ *(```|~~~).*?^ *\1|`[^`\n]+`(?!\])", re.DOTALL | re.MULTILINE)
LINK = re.compile(r"\]\(([^)\s#]+)")


def _broken(path: Path) -> list[str]:
    targets = LINK.findall(CODE.sub("", path.read_text(encoding="utf-8")))
    return [
        f"{path.relative_to(ROOT)}: {target}"
        for target in targets
        if not re.match(r"[a-z]+:", target)
        and not (path.parent / unquote(target)).exists()
    ]


def test_relative_links_resolve():
    assert len(FILES) > 10
    assert [link for path in FILES for link in _broken(path)] == []
