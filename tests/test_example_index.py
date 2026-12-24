"""Keep the repository and documentation example catalogs complete."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_INDEX = ROOT / "examples" / "README.md"
DOCS_INDEX = ROOT / "docs" / "docs" / "Examples.md"
EXAMPLE_LINK = re.compile(
    r"\]\((?:https://github\.com/awslabs/stickler/blob/main/)?(?:examples/)?"
    r"(notebooks|scripts)/([^)#]+)\)"
)


def indexed_examples(path: Path) -> set[str]:
    """Return repository-relative notebook and script links from an index."""
    return {f"examples/{folder}/{name}" for folder, name in EXAMPLE_LINK.findall(path.read_text())}


def actual_examples() -> set[str]:
    """Return every top-level notebook and runnable script in examples."""
    return {
        file.relative_to(ROOT).as_posix()
        for folder in (ROOT / "examples" / "notebooks", ROOT / "examples" / "scripts")
        for file in folder.iterdir()
        if file.is_file() and file.suffix in {".ipynb", ".py"}
    }


def test_both_indexes_cover_every_notebook_and_script() -> None:
    expected = actual_examples()
    assert expected, "no example notebooks or scripts were found"
    repo = indexed_examples(REPO_INDEX)
    docs = indexed_examples(DOCS_INDEX)
    assert repo == expected, f"examples/README.md missing {sorted(expected - repo)}; extra {sorted(repo - expected)}"
    assert docs == expected, f"docs Examples page missing {sorted(expected - docs)}; extra {sorted(docs - expected)}"
    assert repo == docs
