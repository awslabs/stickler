"""A shared guard for tests that nest JSON 5,000 levels deep.

Python's ``json`` module has a C encoder and decoder and a pure-Python fallback.
The C pair is not bound by the recursion limit, so 5,000-deep input round-trips;
the pure-Python pair recurses once per level and raises ``RecursionError`` at the
default limit of 1,000. Which pair a build uses, and how deep the C pair can go,
is a property of the interpreter build, not of the Python version: the
standalone CPython 3.12 builds use the C pair and pass, while conda-forge
CPython 3.12.2 on macOS arm64 raises ``RecursionError`` at the same depth
(https://github.com/awslabs/stickler/issues/675). A ``sys.version_info`` check
therefore skips these tests on some 3.12+ builds that can run them and runs them
on others that cannot.

``json_handles_deep_nesting`` answers the question the tests actually have: can
this interpreter's ``json`` encoder and decoder handle a value nested
``depth`` levels deep? It probes both once at import and caches the answer, so
the result is a cheap ``skipif`` rather than a per-test cost. The probe is
wrapped so an unexpected failure skips the test instead of breaking collection.

Use ``json_deep_nesting_skip`` as a marker::

    @json_deep_nesting_skip
    def test_deep_nesting_round_trips(): ...
"""

import json

import pytest

DEEP_NESTING_DEPTH = 5000

# ``allow_nan`` stays at its default: the guarded tests exercise non-finite
# values, so the probe must use the same tokens they do.
_PROBE_TEXT = "[" * DEEP_NESTING_DEPTH + "NaN" + "]" * DEEP_NESTING_DEPTH


def _probe() -> tuple[bool, str]:
    try:
        value = json.loads(_PROBE_TEXT)
    except RecursionError:
        return False, "json's decoder hits the recursion limit on 5000-deep input"
    try:
        json.dumps(value)
    except RecursionError:
        return False, "json's encoder hits the recursion limit on 5000-deep input"
    return True, ""


try:
    _HANDLES, _REASON = _probe()
except Exception as error:  # pragma: no cover - defensive: never break collection
    _HANDLES, _REASON = False, f"json deep-nesting probe failed: {error!r}"

json_handles_deep_nesting: bool = _HANDLES

json_deep_nesting_skip_reason: str = _REASON

# The condition is the probe's answer, already a bool, so the marker reads as a
# plain skipif whose reason explains this interpreter's result.
json_deep_nesting_skip = pytest.mark.skipif(
    not json_handles_deep_nesting,
    reason=json_deep_nesting_skip_reason or "json handles 5000-deep input here",
)
