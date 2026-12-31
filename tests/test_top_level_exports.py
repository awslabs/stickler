"""Smoke tests for top-level stickler package exports.

Verifies that re-exported names are the canonical classes from their
source modules, not accidental rebindings.
"""

import importlib
import sys

import pytest

import stickler

# Mapping of public name -> canonical source module
ALWAYS_AVAILABLE_EXPORTS = {
    "AngleComparator": "stickler.comparators.angle",
    "BaseComparator": "stickler.comparators.base",
    "BBoxIoUComparator": "stickler.comparators.bbox",
    "CurrencyComparator": "stickler.comparators.currency",
    "DateComparator": "stickler.comparators.date",
    "ExactComparator": "stickler.comparators.exact",
    "FuzzyComparator": "stickler.comparators.fuzzy",
    "LevenshteinComparator": "stickler.comparators.levenshtein",
    "NormalizedComparator": "stickler.comparators.normalized",
    "NumericComparator": "stickler.comparators.numeric",
    "PhoneComparator": "stickler.comparators.phone",
    "PointDistanceComparator": "stickler.comparators.point_distance",
    "SemanticComparator": "stickler.comparators.semantic",
    "StructuredModelComparator": "stickler.comparators.structured",
}

MODEL_AND_EVALUATION_EXPORTS = {
    "StructuredModel": "stickler.structured_object_evaluator",
    "ComparableField": "stickler.structured_object_evaluator",
    "NonMatchField": "stickler.structured_object_evaluator",
    "NonMatchType": "stickler.structured_object_evaluator",
    "compare_structured_models": "stickler.structured_object_evaluator",
    "anls_score": "stickler.structured_object_evaluator",
    "compare_json": "stickler.structured_object_evaluator",
    "aggregate_from_comparisons": "stickler.structured_object_evaluator",
    "ProcessEvaluation": "stickler.utils.process_evaluation",
}


class TestReexportIdentity:
    """Verify re-exports are identical to canonical source objects."""

    @pytest.mark.parametrize(
        "name,module", ALWAYS_AVAILABLE_EXPORTS.items()
    )
    def test_comparator_is_canonical_class(self, name, module):
        """Test that stickler.X is stickler.comparators.x.X."""
        canonical = getattr(importlib.import_module(module), name)
        exported = getattr(stickler, name)
        assert exported is canonical

    @pytest.mark.parametrize(
        "name,module", MODEL_AND_EVALUATION_EXPORTS.items()
    )
    def test_model_export_is_canonical(self, name, module):
        """Test that model/evaluation exports are canonical objects."""
        canonical = getattr(importlib.import_module(module), name)
        exported = getattr(stickler, name)
        assert exported is canonical


class TestAllConsistency:
    """Verify __all__ is consistent with actual module attributes."""

    def test_all_entries_are_importable(self):
        """Every name in __all__ must exist as an attribute."""
        for name in stickler.__all__:
            assert hasattr(stickler, name), (
                f"{name!r} is in __all__ but not an attribute of stickler"
            )

    def test_star_import_matches_all(self):
        """from stickler import * should yield exactly __all__."""
        ns = {}
        exec("from stickler import *", ns)  # noqa: S102  # nosec B102
        exported_names = set(ns) - {"__builtins__"}
        assert exported_names == set(stickler.__all__)

    def test_always_available_in_all(self):
        """All always-available comparators must be in __all__."""
        for name in ALWAYS_AVAILABLE_EXPORTS:
            assert name in stickler.__all__

    def test_no_eager_comparator_is_missing_from_the_top_level(self):
        """The two namespaces must agree, derived rather than hand-listed.

        `ALWAYS_AVAILABLE_EXPORTS` above is maintained by hand, which is why
        three comparators were absent from it and one of them
        (`DateComparator`) went unexported from the package root for two
        releases. `BBoxIoUComparator` had the same gap. This test derives the
        expectation from `stickler.comparators` instead, so adding a comparator
        to one namespace and not the other fails rather than passing quietly.

        Covers the lazily-imported comparators too. `BERTComparator` and
        `LLMComparator` were exempted here, and the exemption was hiding #259:
        `stickler.comparators` hardcoded `LLMComparator` as available while the
        package root gated it on the strands probe, so without the extra the
        subpackage resolved a name the root did not. Both `__dir__` hooks return
        `globals() | __all__`, and `__getattr__` caches a resolved comparator
        into `globals()`, so an unadvertised-but-resolvable name shows up here --
        which is what makes the exemption's removal load-bearing rather than
        cosmetic.
        """
        import stickler.comparators as comparators

        def comparator_names(namespace):
            return {n for n in dir(namespace) if n.endswith("Comparator")}

        missing = comparator_names(comparators) - comparator_names(stickler)

        assert not missing, (
            f"in stickler.comparators but not at the top level: {sorted(missing)}. "
            f"Add the import and the __all__ entry to src/stickler/__init__.py."
        )

    def test_numeric_exact_c_not_in_all(self):
        """NumericExactC is a compat alias - not re-exported at top level."""
        assert "NumericExactC" not in stickler.__all__
        assert not hasattr(stickler, "NumericExactC")

    def test_numeric_exact_c_importable_via_canonical_path(self):
        """The compat alias stays importable from its canonical module."""
        from stickler.comparators.numeric import (
            NumericComparator,
            NumericExactC,
        )

        assert NumericExactC is NumericComparator


class TestOptionalGating:
    """Verify optional comparators are gated correctly in __all__."""

    def test_llm_in_all_iff_strands_available(self):
        """LLMComparator in __all__ only when strands-agents is installed."""
        from stickler.comparators.llm import STRANDS_AVAILABLE

        if STRANDS_AVAILABLE:
            assert "LLMComparator" in stickler.__all__
        else:
            assert "LLMComparator" not in stickler.__all__

    def test_bert_in_all_iff_evaluate_available(self):
        """BERTComparator in __all__ only when evaluate is installed."""
        try:
            import evaluate  # noqa: F401

            assert "BERTComparator" in stickler.__all__
        except ModuleNotFoundError:
            assert "BERTComparator" not in stickler.__all__

    def test_llm_import_gated(self):
        """LLMComparator is only importable from stickler when strands is installed."""
        from stickler.comparators.llm import STRANDS_AVAILABLE

        if STRANDS_AVAILABLE:
            from stickler import LLMComparator
            from stickler.comparators.llm import LLMComparator as Canonical

            assert LLMComparator is Canonical
        else:
            assert not hasattr(stickler, "LLMComparator")

    def test_llm_not_exported_when_strands_missing(self, monkeypatch):
        """Simulate missing strands-agents and verify LLMComparator is excluded."""
        # Block strands from importing (covers strands.* submodules too).
        monkeypatch.setitem(sys.modules, "strands", None)

        # Clear cached stickler modules so the fresh import re-runs __init__
        # with the block active. Match the package exactly, not a prefix, so an
        # unrelated `sticklerfoo` package wouldn't be cleared.
        modules_to_clear = [
            k for k in sys.modules if k == "stickler" or k.startswith("stickler.")
        ]
        for mod in modules_to_clear:
            monkeypatch.delitem(sys.modules, mod, raising=False)

        # Fresh import re-executes __init__ with strands blocked.
        import stickler as reloaded

        assert "LLMComparator" not in reloaded.__all__
        assert not hasattr(reloaded, "LLMComparator")

    def test_both_import_paths_agree_when_strands_is_missing(self, monkeypatch):
        """The two namespaces must give the same answer, not merely a safe one.

        `stickler.comparators` hardcoded `LLMComparator` as available while the
        package root gated it on the strands probe, so without the extra
        `stickler.comparators.LLMComparator` resolved to a class that raised at
        instantiation while `stickler.LLMComparator` raised AttributeError --
        and neither `__all__` advertised it. Which import path worked was a
        matter of luck (#259).

        Absence is simulated with `sys.modules[name] = None`, the convention
        `tests/common/comparators/conftest.py` establishes;
        `_dependency_available()` treats an explicit None as blocked for exactly
        this purpose.
        """
        monkeypatch.setitem(sys.modules, "strands", None)

        for mod in [
            k for k in sys.modules if k == "stickler" or k.startswith("stickler.")
        ]:
            monkeypatch.delitem(sys.modules, mod, raising=False)

        import stickler as root
        import stickler.comparators as comparators

        assert hasattr(root, "LLMComparator") == hasattr(
            comparators, "LLMComparator"
        ), "the two import paths disagree on whether LLMComparator exists"
        assert not hasattr(comparators, "LLMComparator")

        with pytest.raises(AttributeError):
            comparators.LLMComparator
        with pytest.raises(AttributeError):
            root.LLMComparator

        assert ("LLMComparator" in root.__all__) == (
            "LLMComparator" in comparators.__all__
        )
        assert "LLMComparator" not in comparators.__all__

    def test_both_import_paths_agree_when_strands_is_present(self):
        """With the extra installed, both paths resolve to the same class."""
        from stickler.comparators.llm import STRANDS_AVAILABLE

        if not STRANDS_AVAILABLE:
            pytest.skip("strands-agents is not installed")

        import stickler.comparators as comparators

        assert hasattr(stickler, "LLMComparator") == hasattr(
            comparators, "LLMComparator"
        )
        assert stickler.LLMComparator is comparators.LLMComparator
        assert ("LLMComparator" in stickler.__all__) == (
            "LLMComparator" in comparators.__all__
        )

    def test_the_gate_is_the_flag_not_a_trial_import(self):
        """Why availability is probed rather than tried.

        `stickler.comparators.llm` imports fine without strands -- it degrades
        to STRANDS_AVAILABLE=False and raises at instantiation -- so a
        successful import proves nothing. This pins the premise both comments
        rest on; if the module started failing to import, the gating rationale
        would need rewriting.
        """
        module = importlib.import_module("stickler.comparators.llm")

        assert hasattr(module, "LLMComparator")
        assert hasattr(module, "STRANDS_AVAILABLE")
