"""The first pages a new user reads run as written and print what they show."""

import contextlib
import io
import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs" / "docs"

# Ultra Quick Start opens with a sketch that uses the reader's own objects.
PAGES = [
    ("../../README.md", 0),
    ("index.md", 0),
    ("Getting-Started/README.md", 0),
    ("Getting-Started/ultra-quick-start.md", 1),
    ("Guides/Evaluation/understanding-results.md", 0),
]


@pytest.mark.parametrize("page, skip", PAGES, ids=[page for page, _ in PAGES])
def test_every_example_runs_and_prints_what_the_page_shows(page, skip):
    text = (DOCS / page).read_text(encoding="utf-8")
    blocks = re.findall(r"^```(\w+)[^\n]*\n(.*?)^```", text, re.S | re.M)
    first = [i for i, (language, _) in enumerate(blocks) if language == "python"][skip]
    namespace = {"__name__": "docs_example"}
    checked = 0
    for index in range(first, len(blocks)):
        language, code = blocks[index]
        if language != "python":
            continue
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            # The angle brackets keep coverage from looking for a source file.
            exec(compile(code, f"<{page}[{index}]>", "exec"), namespace)  # nosec B102
        if index + 1 < len(blocks) and blocks[index + 1][0] == "text":
            assert printed.getvalue().strip() == blocks[index + 1][1].strip()
            checked += 1
    assert checked
