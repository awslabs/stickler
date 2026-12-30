"""Shared fixtures for structured_object_evaluator tests."""

import pytest

from stickler.comparators.base import BaseComparator
from stickler.utils import deprecation as _deprecation


@pytest.fixture(autouse=True)
def _reset_deprecation_sentinels():
    """Clear ``warn_once`` sentinels so each test sees fresh DeprecationWarnings.

    The library suppresses repeat deprecation warnings by remembering
    ``(deprecation_id, context)`` tuples in a process-scoped set. Tests
    that assert ``with pytest.warns(DeprecationWarning):`` would
    otherwise silently fail when run after a peer test that already
    tripped the same sentinel.
    """
    _deprecation._warned.clear()
    yield
    _deprecation._warned.clear()


class ComparatorCalls:
    """Counts comparator calls, so a test can bound work rather than time."""

    def __init__(self):
        self.count = 0

    def assert_at_most(self, limit, what):
        """Check the calls made since the last check, then start again at 0."""
        made, self.count = self.count, 0
        assert 0 < made <= limit, (
            f"{what}: expected 1 to {limit} comparator calls, got {made}"
        )


@pytest.fixture
def comparator_calls(monkeypatch):
    """Count every ``BaseComparator.compare`` call the test makes.

    A slow runner cannot change the count, and a limit set to the current count
    still passes when a comparison gets cheaper.
    """
    calls = ComparatorCalls()
    original = BaseComparator.compare

    def counted(self, str1, str2):
        calls.count += 1
        return original(self, str1, str2)

    monkeypatch.setattr(BaseComparator, "compare", counted)
    return calls
