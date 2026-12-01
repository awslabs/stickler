"""The deep-nesting guard must follow the interpreter's json capability.

A version check runs these tests on every 3.12+ build. The guard replaces it
with a probe of the encoder and decoder, so it has to agree with the probe on a
build that can round-trip 5,000 levels and on one that cannot. The failing build
from https://github.com/awslabs/stickler/issues/675 is reproduced here by
blocking the ``_json`` C accelerator before ``json`` is imported: ``json`` then
falls back to its pure-Python scanner and encoder, which recurse once per
nesting level and raise ``RecursionError`` at the default limit, which is what
that build does at the same depth.
"""

import json
import subprocess
import sys
import textwrap

from tests.common import json_deep_nesting
from tests.common.json_deep_nesting import (
    DEEP_NESTING_DEPTH,
    _probe,
    json_deep_nesting_skip,
    json_deep_nesting_skip_reason,
    json_handles_deep_nesting,
)

# The subprocess prints the probe's answer as JSON so nothing is eval'd. The
# print uses the dumps binding the prelude left under ``DUMPS_BINDING``, so a
# prelude that replaces json.dumps to simulate an encoder failure does not also
# break the probe's own output. (A plain replace, not str.format: the JSON
# literal braces below must survive.)
PROBE = """
import json as _json
from tests.common import json_deep_nesting as m
_out = DUMPS_BINDING
print(_out({"handled": m._probe(), "cached": m.json_handles_deep_nesting, "reason": m.json_deep_nesting_skip_reason}))
"""

# Makes `import _json` fail, so json uses its pure-Python scanner and encoder.
NO_C_ACCELERATOR = 'import sys\nsys.modules["_json"] = None\n'


def run_probe(prelude: str = "", dumps_binding: str = "_json.dumps") -> dict:
    """Import the module in a fresh interpreter after running ``prelude``."""
    script = (
        textwrap.dedent(prelude) + "\n" + PROBE.replace("DUMPS_BINDING", dumps_binding)
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_this_interpreter_matches_its_own_probe():
    """The cached answer is the probe's answer, and the reason is consistent."""
    assert json_handles_deep_nesting == _probe()[0]
    if json_handles_deep_nesting:
        assert json_deep_nesting_skip_reason == ""
    else:
        assert "recursion limit" in json_deep_nesting_skip_reason


def test_probe_passes_with_the_c_codec():
    result = run_probe("import json\nassert json.scanner.c_make_scanner is not None\n")
    assert result["handled"] == [True, ""]
    assert result["cached"] is True
    assert result["reason"] == ""


def test_probe_fails_without_the_c_accelerator():
    """The conda-forge 3.12.2 symptom: the pure-Python decoder recurses."""
    result = run_probe(
        NO_C_ACCELERATOR + "import json\nassert json.scanner.c_make_scanner is None\n"
    )
    assert result["handled"][0] is False
    assert "decoder" in result["handled"][1]
    assert result["cached"] is False
    assert result["reason"] == result["handled"][1]


def test_probe_reports_the_encoder_when_only_it_fails():
    """Decoder fine, encoder recursing: the reason must name the encoder."""
    # Keep a handle to the real dumps for the probe's own output line.
    result = run_probe(
        "import json\n"
        "_real_dumps = json.dumps\n"
        "def _failing(value, *a, **k):\n"
        "    raise RecursionError('encoder recursion')\n"
        "json.dumps = _failing\n",
        dumps_binding="_real_dumps",
    )
    assert result["handled"][0] is False
    assert "encoder" in result["handled"][1]
    assert result["cached"] is False
    assert result["reason"] == result["handled"][1]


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


def test_module_exposes_a_stable_surface():
    assert DEEP_NESTING_DEPTH == 5000
    assert callable(_probe)
    assert isinstance(json_handles_deep_nesting, bool)
    assert isinstance(json_deep_nesting_skip_reason, str)
    assert json_deep_nesting.json_deep_nesting_skip is json_deep_nesting_skip
