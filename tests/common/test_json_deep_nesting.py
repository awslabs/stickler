"""The deep-nesting guard must follow the interpreter's json capability.

A version check runs these tests on every 3.12+ build. The guard replaces it
with a probe of the encoder and decoder, so the probe's three answers (both
directions handle the depth, the decoder recurses, the encoder recurses) are
pinned here on every interpreter by giving ``_probe`` a stand-in ``json``.
Which real build can round-trip 5,000 levels is not pinned: it is a property of
the build, not the version (https://github.com/awslabs/stickler/issues/675).
"""

import json
from types import SimpleNamespace

from tests.common import json_deep_nesting
from tests.common.json_deep_nesting import (
    _probe,
    json_deep_nesting_skip,
    json_deep_nesting_skip_reason,
    json_handles_deep_nesting,
)


def _recurse(*args, **kwargs):
    raise RecursionError


def _probe_with(monkeypatch, loads=json.loads, dumps=json.dumps):
    monkeypatch.setattr(
        json_deep_nesting, "json", SimpleNamespace(loads=loads, dumps=dumps)
    )
    return _probe()


def test_this_interpreter_matches_its_own_probe():
    """The cached answer is the probe's answer, and the reason is consistent."""
    assert json_handles_deep_nesting == _probe()[0]
    if json_handles_deep_nesting:
        assert json_deep_nesting_skip_reason == ""
    else:
        assert "recursion limit" in json_deep_nesting_skip_reason


def test_probe_passes_when_both_directions_handle_the_depth(monkeypatch):
    handled, reason = _probe_with(
        monkeypatch, loads=lambda text: [], dumps=lambda value: "[]"
    )
    assert (handled, reason) == (True, "")


def test_probe_names_the_decoder_when_loads_recurses(monkeypatch):
    handled, reason = _probe_with(monkeypatch, loads=_recurse)
    assert handled is False
    assert "decoder" in reason


def test_probe_names_the_encoder_when_only_dumps_recurses(monkeypatch):
    handled, reason = _probe_with(monkeypatch, loads=lambda text: [], dumps=_recurse)
    assert handled is False
    assert "encoder" in reason


def test_skip_marker_is_a_skipif_bound_to_the_probe():
    """The marker is a skipif on the probe's answer, not on the Python version."""
    mark = json_deep_nesting_skip.mark
    assert mark.name == "skipif"
    (condition,) = mark.args
    assert condition is (not json_handles_deep_nesting)
    # A skipif needs a reason even when it will not skip.
    if json_handles_deep_nesting:
        assert mark.kwargs["reason"] == "json handles 5000-deep input here"
    else:
        assert mark.kwargs["reason"] == json_deep_nesting_skip_reason


def test_guarded_modules_use_the_shared_marker_and_no_version_check():
    import tests.reporting.html.test_script_embedding_nonfinite as html_mod
    import tests.structured_object_evaluator.test_jsonl_nonfinite as jsonl_mod

    for module in (html_mod, jsonl_mod):
        with open(module.__file__) as source_file:
            source = source_file.read()
        assert "sys.version_info < (3, 12)" not in source
        assert "json_deep_nesting_skip" in source
