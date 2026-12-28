"""The shared optional-dependency probe preserves package and registry behavior."""

import sys
from types import ModuleType

import stickler
import stickler.comparators as comparators
from stickler.structured_object_evaluator.models.comparator_registry import (
    ComparatorRegistry,
)
from stickler.utils import dependencies


def test_public_probe_aliases_and_core_fuzzy_exports():
    assert stickler._dependency_available is dependencies._dependency_available
    assert comparators._dependency_available is dependencies._dependency_available
    assert comparators.RAPIDFUZZ_AVAILABLE is True
    assert comparators.Fuzz is comparators.FuzzyComparator
    assert {"Fuzz", "FuzzyComparator"} <= set(comparators.__all__)
    assert comparators.Fuzz("ratio").compare("abc", "abc") == 1.0


def test_probe_respects_mocked_blocked_and_missing_modules(monkeypatch):
    name = "stickler_test_optional_dependency"
    monkeypatch.setitem(sys.modules, name, ModuleType(name))
    assert dependencies._dependency_available(name)
    assert ComparatorRegistry._builtin_is_available(("module", name, "extra"))
    monkeypatch.setitem(sys.modules, name, None)
    assert not dependencies._dependency_available(name)
    assert not ComparatorRegistry._builtin_is_available(("module", name, "extra"))
    monkeypatch.delitem(sys.modules, name)
    assert not dependencies._dependency_available(name)
    assert ComparatorRegistry._builtin_is_available(("module", None, None))


def test_probe_handles_find_spec_errors(monkeypatch):
    def broken_find_spec(name):
        raise ValueError(name)

    monkeypatch.setattr(dependencies.importlib.util, "find_spec", broken_find_spec)
    assert not dependencies._dependency_available("stickler_test_missing_dependency")
