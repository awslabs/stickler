"""Every f-string placeholder the HTML reporter leaves unescaped was reviewed.

A placeholder counts as unescaped when it has no format spec, its expression
does not call ``escape`` or ``_esc``, and it is not an argument to a logger
or ``print`` call, which never reach the page. The sweep reads every ``.py``
file under ``src/stickler/reporting/html/``, ``utils/`` included.

Reviewed on dev ``eea62065``. None of the counted placeholders carries a
caller's string unescaped. Each is one of:

- static: CSS, the bundled script, colour constants, SVG geometry, labels
  from a fixed list such as the confusion matrix keys.
- library-computed: an ``int()``, a count, ``_fmt`` or ``_tick`` output, the
  generation time.
- already escaped where it is built: the non-match cells, gallery labels,
  chart fragments, the embedded document JSON (``_json_for_script``, #431).
- not page output: ``ReportResult.summary()`` text and threshold dictionary
  keys in ``utils/data_extractors.py``.

A placeholder with a format spec is out of scope here. Those cells pass
through ``html.escape`` after formatting, and ``test_visualization_engine.py``
covers them.

When this test fails, check the new placeholder: escape it if a caller's
string can reach it, otherwise update the count below.

See https://github.com/awslabs/stickler/issues/449
"""

import ast
from pathlib import Path

import stickler.reporting.html as html_package

LOG_AND_PRINT_CALLS = {
    "debug",
    "info",
    "warning",
    "error",
    "exception",
    "critical",
    "print",
}

REVIEWED_UNESCAPED_PLACEHOLDERS_PER_FILE = {
    "html_reporter.py": 10,
    "report_config.py": 4,
    "section_generator.py": 24,
    "utils/data_extractors.py": 4,
    "visualization_engine.py": 60,
}


def _called_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return getattr(call.func, "id", "")


def _is_escaped(expression: ast.expr) -> bool:
    return any(
        isinstance(node, ast.Call) and _called_name(node) in {"escape", "_esc"}
        for node in ast.walk(expression)
    )


def _unescaped_placeholders(source: str) -> list:
    tree = ast.parse(source)
    not_page_output = {
        id(node)
        for call in ast.walk(tree)
        if isinstance(call, ast.Call) and _called_name(call) in LOG_AND_PRINT_CALLS
        for node in ast.walk(call)
    }
    return [
        value
        for node in ast.walk(tree)
        if isinstance(node, ast.JoinedStr) and id(node) not in not_page_output
        for value in node.values
        if isinstance(value, ast.FormattedValue)
        and value.format_spec is None
        and not _is_escaped(value.value)
    ]


def test_unescaped_placeholder_counts_match_the_review():
    package_root = Path(html_package.__file__).parent
    counts = {
        path.relative_to(package_root).as_posix(): len(
            _unescaped_placeholders(path.read_text())
        )
        for path in sorted(package_root.rglob("*.py"))
    }
    counts = {path: count for path, count in counts.items() if count}

    assert counts == REVIEWED_UNESCAPED_PLACEHOLDERS_PER_FILE


def test_the_sweep_counts_an_unescaped_placeholder_and_skips_the_rest():
    source = (
        "html.escape(x)\n"
        "f'<td>{name}</td>'\n"
        "f'<td>{html.escape(name)}</td>'\n"
        "f'<td>{_esc(name)}</td>'\n"
        "f'<td>{score:.3f}</td>'\n"
        "logger.warning(f'bad {name}')\n"
    )

    assert [ast.unparse(v.value) for v in _unescaped_placeholders(source)] == ["name"]
