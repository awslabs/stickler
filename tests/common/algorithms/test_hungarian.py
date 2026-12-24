"""Unit tests for the Hungarian algorithm implementation.

This module tests the functionality of the Hungarian algorithm implementation
to ensure it works correctly and maintains compatibility with existing code.
"""

import random
import signal
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List

import pytest
from pydantic import BaseModel

from stickler.algorithms import HungarianMatcher
from stickler.comparators import LevenshteinComparator, NumericComparator


class TestHungarianMatcher:
    """Test the HungarianMatcher implementation."""

    def setup_method(self):
        """Set up test environment."""
        self.matcher = HungarianMatcher()  # Default exact matching
        self.levenshtein_matcher = HungarianMatcher(comparator=LevenshteinComparator())
        self.numeric_matcher = HungarianMatcher(comparator=NumericComparator())

    def test_exact_match(self):
        """Test exact matching between lists."""
        list1 = ["apple", "banana", "cherry"]
        list2 = ["banana", "cherry", "apple"]

        # Test the direct match method
        indices, _ = self.matcher.match(list1, list2)
        assert len(indices) == 3  # All items should be matched

        # Test the metrics calculation
        metrics = self.matcher.calculate_metrics(list1, list2)
        assert metrics["tp"] == 3
        assert metrics["fp"] == 0
        assert metrics["fn"] == 0
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0
        assert metrics["f1"] == 1.0

    def test_partial_match(self):
        """Test partial matching between lists."""
        list1 = ["apple", "banana", "cherry"]
        list2 = ["banana", "cherry", "date"]

        # Equal lengths, so every item is paired and nothing is left over. The
        # pair that scores below the threshold is a false discovery, not a
        # missing item. See #231.
        metrics = self.matcher.calculate_metrics(list1, list2)
        assert metrics["tp"] == 2
        assert metrics["fp"] == 1
        assert metrics["fd"] == 1
        assert metrics["fn"] == 0
        assert metrics["fa"] == 0
        assert metrics["precision"] == pytest.approx(2 / 3)
        assert metrics["recall"] == pytest.approx(2 / 3)
        assert metrics["f1"] == pytest.approx(2 / 3)

    def test_no_match(self):
        """Test no matching between lists."""
        list1 = ["apple", "banana", "cherry"]
        list2 = ["date", "fig", "grape"]

        # All three pairs score below the threshold, so all three are false
        # discoveries. No item is without a partner. See #231.
        metrics = self.matcher.calculate_metrics(list1, list2)
        assert metrics["tp"] == 0
        assert metrics["fp"] == 3
        assert metrics["fd"] == 3
        assert metrics["fn"] == 0
        assert metrics["fa"] == 0
        assert metrics["precision"] == 0.0
        assert metrics["recall"] == 0.0
        assert metrics["f1"] == 0.0

    def test_different_length_lists(self):
        """Test matching with different length lists."""
        # Ground truth longer
        list1 = ["apple", "banana", "cherry", "date"]
        list2 = ["banana", "cherry", "apple"]

        metrics = self.matcher.calculate_metrics(list1, list2)
        assert metrics["tp"] == 3
        assert metrics["fp"] == 0
        assert metrics["fn"] == 1
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == pytest.approx(0.75)
        assert metrics["f1"] == pytest.approx(0.8571428571428571)

        # Prediction longer
        list1 = ["banana", "cherry", "apple"]
        list2 = ["apple", "banana", "cherry", "date"]

        metrics = self.matcher.calculate_metrics(list1, list2)
        assert metrics["tp"] == 3
        assert metrics["fp"] == 1
        assert metrics["fn"] == 0
        assert metrics["recall"] == 1.0
        assert metrics["precision"] == pytest.approx(0.75)
        assert metrics["f1"] == pytest.approx(0.8571428571428571)

    def test_empty_lists(self):
        """Test handling of empty lists."""
        # Both empty
        metrics = self.matcher.calculate_metrics([], [])
        assert metrics["tp"] == 0
        assert metrics["fp"] == 0
        assert metrics["fn"] == 0
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0
        assert metrics["f1"] == 1.0

        # Ground truth empty
        metrics = self.matcher.calculate_metrics([], ["apple", "banana"])
        assert metrics["tp"] == 0
        assert metrics["fp"] == 2
        assert metrics["fn"] == 0
        assert metrics["precision"] == 0.0
        assert metrics["recall"] == 1.0
        assert metrics["f1"] == 0.0

        # Prediction empty
        metrics = self.matcher.calculate_metrics(["apple", "banana"], [])
        assert metrics["tp"] == 0
        assert metrics["fp"] == 0
        assert metrics["fn"] == 2
        assert metrics["precision"] == 0.0
        assert metrics["recall"] == 0.0
        assert metrics["f1"] == 0.0

    def test_levenshtein_matching(self):
        """Test fuzzy matching using LevenshteinComparator."""
        list1 = ["apple", "banana", "cherry"]
        list2 = ["apples", "banana", "cherrys"]

        # Should get high scores for similar strings
        metrics = self.levenshtein_matcher.calculate_metrics(list1, list2)
        assert metrics["tp"] == 3  # All items should match with fuzzy comparison
        assert metrics["fp"] == 0
        assert metrics["fn"] == 0

    def test_numeric_matching(self):
        """Test numeric matching using NumericComparator."""
        list1 = [100, 250, 375.5]
        list2 = ["$100", "$250.00", "$375.50"]

        # Should match numeric values despite formatting
        metrics = self.numeric_matcher.calculate_metrics(list1, list2)
        assert metrics["tp"] == 3
        assert metrics["fp"] == 0
        assert metrics["fn"] == 0

    def test_legacy_interface(self):
        """Test the legacy __call__ interface for backward compatibility."""
        list1 = ["apple", "banana", "cherry"]
        list2 = ["banana", "cherry", "apple"]

        # Test the traditional tp, fp return format
        tp, fp = self.matcher(list1, list2)
        assert tp == 3
        assert fp == 0

        # Test with partial match
        tp, fp = self.matcher(list1, ["banana", "cherry", "date"])
        assert tp == 2
        assert fp == 1

    def test_single_item_lists(self):
        """Test the optimization for single-item lists."""
        # Matching single items
        metrics = self.matcher.calculate_metrics("apple", "apple")
        assert metrics["tp"] == 1
        assert metrics["fp"] == 0
        assert metrics["fn"] == 0

        # Non matching single items. One value on each side, so the two are
        # paired and the low score makes that pair a false discovery. See #231.
        metrics = self.matcher.calculate_metrics("apple", "banana")
        assert metrics["tp"] == 0
        assert metrics["fp"] == 1
        assert metrics["fd"] == 1
        assert metrics["fn"] == 0
        assert metrics["fa"] == 0

    def test_string_list_parsing(self):
        """Test parsing of string representations of lists."""
        # String representation of lists
        list1_str = '["apple", "banana", "cherry"]'
        list2 = ["banana", "cherry", "apple"]

        metrics = self.matcher.calculate_metrics(list1_str, list2)
        assert metrics["tp"] == 3
        assert metrics["fp"] == 0
        assert metrics["fn"] == 0


# ── A score outside 0.0 to 1.0 must reach the solver as an error, never as a hang (#684) ──
# munkres does not terminate on an inf or nan cost (nor on a very large one), so a comparator that breaks
# the 0.0..1.0 contract used to leave compare_with() running forever. The guard
# is checked before the solve, so the tests run under an alarm: a regression
# shows up as a TimeoutError, not as a suite that never finishes.

NON_FINITE = {
    "inf": float("inf"),
    "nan": float("nan"),
    "-inf": float("-inf"),
}


def _timeout_handler(signum, frame):
    raise TimeoutError(
        "match() did not return: the solver was handed a score outside 0.0 to 1.0"
    )


def _with_timeout(seconds):
    def decorator(func):
        def wrapper(*args, **kwargs):
            old = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(seconds)
            try:
                return func(*args, **kwargs)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old)

        return wrapper

    return decorator


class OutOfRangeComparator:
    """A comparator that breaks the 0.0..1.0 contract, as the one in #684 does."""

    def __init__(self, value):
        self.value = value

    def compare(self, a, b):
        return self.value if a != b else 1.0


class TestOutOfRangeScoreNeverReachesTheSolver:
    """#684: reject a score outside 0.0 to 1.0 before Munkres sees it."""

    @pytest.mark.parametrize("name", sorted(NON_FINITE))
    def test_each_non_finite_value_raises_instead_of_hanging(self, name):
        @_with_timeout(5)
        def run():
            matcher = HungarianMatcher(
                comparator=OutOfRangeComparator(NON_FINITE[name])
            )
            with pytest.raises(ValueError) as excinfo:
                matcher.match(["a", "b"], ["b", "c"])
            return excinfo.value

        error = run()
        # The message names the comparator and the offending value, so the
        # user knows which class to fix without reading a traceback.
        assert "OutOfRangeComparator" in str(error)
        assert name in str(error)

    @pytest.mark.parametrize("name", sorted(NON_FINITE))
    def test_calculate_metrics_path_is_guarded_too(self, name):
        @_with_timeout(5)
        def run():
            matcher = HungarianMatcher(
                comparator=OutOfRangeComparator(NON_FINITE[name])
            )
            with pytest.raises(ValueError, match="OutOfRangeComparator"):
                matcher.calculate_metrics(["a", "b"], ["b", "c"])

        run()

    def test_the_issue_repro_raises_promptly_through_compare_with(self):
        @_with_timeout(5)
        def run():
            from stickler import ComparableField, StructuredModel
            from stickler.comparators.base import BaseComparator

            class Weird(BaseComparator):
                def _compare(self, a, b):
                    return NON_FINITE["inf"] if a != b else 1.0

            class Item(StructuredModel):
                name: str = ComparableField(
                    comparator=Weird(), threshold=0.5, clip_under_threshold=False
                )

            class Doc(StructuredModel):
                items: List[Item] = ComparableField()

            with pytest.raises(ValueError) as excinfo:
                Doc(items=[Item(name="a"), Item(name="b")]).compare_with(
                    Doc(items=[Item(name="b"), Item(name="c")])
                )
            return excinfo.value

        # The matcher holds the object-level comparator, so that is the one it
        # can name. The non-finite value came from ``Weird`` on the ``name``
        # field, two layers down, and the message says where to look.
        error = run()
        assert "StructuredModelComparator" in str(error)
        assert "field comparator on the model" in str(error)

    @pytest.mark.parametrize("value", [1.5, -0.25, 1e30])
    def test_a_finite_score_outside_the_range_raises_too(self, value):
        # A large finite score hangs munkres too, so the guard checks the
        # documented range rather than finiteness alone.
        @_with_timeout(5)
        def run():
            matcher = HungarianMatcher(comparator=OutOfRangeComparator(value))
            with pytest.raises(ValueError, match="between 0.0 and 1.0"):
                matcher.match(["a", "b"], ["b", "c"])

        run()

    def test_a_large_finite_score_through_compare_with_names_the_users_comparator(self):
        # For a List[Any] of plain models the matcher holds the private
        # _ClassGatedComparator, so the message used to name that class rather
        # than the user's comparator. It now unwraps it and says which model and
        # field the comparator sits on. Both callers drop None before matching,
        # so with a None first the indices count non-null items.
        @_with_timeout(5)
        def run():
            from stickler import ComparableField, StructuredModel
            from stickler.comparators.base import BaseComparator

            class Weird(BaseComparator):
                def _compare(self, a, b):
                    return 1e30 if a != b else 1.0

            class Plain(BaseModel):
                name: str

            class Doc(StructuredModel):
                items: List[Any] = ComparableField(comparator=Weird())

            with pytest.raises(ValueError) as excinfo:
                Doc(items=[None, Plain(name="a"), Plain(name="b")]).compare_with(
                    Doc(items=[Plain(name="x"), Plain(name="y")])
                )
            return str(excinfo.value)

        message = run()
        assert "Weird" in message
        assert "_ClassGatedComparator" not in message
        assert "Doc.items" in message
        assert "returned 1e+30" in message
        assert "ground truth item 0 and prediction item 0" in message
        assert "counting non-null items" in message

    @pytest.mark.parametrize("value", [1e30, 1e40, 1e300])
    def test_the_issue_repro_with_a_large_finite_score_raises_promptly(self, value):
        # The issue's models with Weird returning a large finite value for a
        # mismatch: on the previous head this was still running after 60 s,
        # since Munkres shrinks the cost by at most sys.maxsize per pass.
        @_with_timeout(5)
        def run():
            from stickler import ComparableField, StructuredModel
            from stickler.comparators.base import BaseComparator

            class Weird(BaseComparator):
                def _compare(self, a, b):
                    return value if a != b else 1.0

            class Item(StructuredModel):
                name: str = ComparableField(
                    comparator=Weird(), threshold=0.5, clip_under_threshold=False
                )

            class Doc(StructuredModel):
                items: List[Item] = ComparableField()

            with pytest.raises(ValueError, match="between 0.0 and 1.0"):
                Doc(items=[Item(name="a"), Item(name="b")]).compare_with(
                    Doc(items=[Item(name="b"), Item(name="c")])
                )

        run()


class TestOneItemListsAreRangeCheckedToo:
    """A one item list takes a fast path in calculate_metrics, which has to
    classify exactly like a longer list, so it checks the score as well."""

    @pytest.mark.parametrize("value", [1.5, -0.25, 1e30, float("inf"), float("nan")])
    def test_calculate_metrics_raises_for_a_one_item_pair(self, value):
        @_with_timeout(5)
        def run():
            matcher = HungarianMatcher(comparator=OutOfRangeComparator(value))
            with pytest.raises(ValueError, match="between 0.0 and 1.0"):
                matcher.calculate_metrics(["a"], ["b"])

        run()

    def test_the_issue_repro_with_one_item_per_side_raises_through_compare_with(self):
        @_with_timeout(5)
        def run():
            from stickler import ComparableField, StructuredModel
            from stickler.comparators.base import BaseComparator

            class Weird(BaseComparator):
                def _compare(self, a, b):
                    return 1.5 if a != b else 1.0

            class Item(StructuredModel):
                name: str = ComparableField(
                    comparator=Weird(), threshold=0.5, clip_under_threshold=False
                )

            class Doc(StructuredModel):
                items: List[Item] = ComparableField()

            with pytest.raises(ValueError, match="between 0.0 and 1.0"):
                Doc(items=[Item(name="a")]).compare_with(Doc(items=[Item(name="b")]))

        run()

    def test_a_list_of_str_with_one_item_per_side_raises_through_compare_with(self):
        @_with_timeout(5)
        def run():
            from stickler import ComparableField, StructuredModel
            from stickler.comparators.base import BaseComparator

            class Weird(BaseComparator):
                def _compare(self, a, b):
                    return 1.5 if a != b else 1.0

            class Doc(StructuredModel):
                tags: List[str] = ComparableField(comparator=Weird())

            with pytest.raises(ValueError, match="between 0.0 and 1.0"):
                Doc(tags=["a"]).compare_with(Doc(tags=["b"]))

        run()

    def test_the_error_is_not_printed_before_it_is_raised(self, capsys):
        matcher = HungarianMatcher(comparator=OutOfRangeComparator(1.5))
        with pytest.raises(ValueError):
            matcher.match(["a", "b"], ["b", "c"])
        captured = capsys.readouterr()
        assert "Error in Hungarian matching" not in captured.out
        assert "Traceback" not in captured.out + captured.err


def test_threads_match_lists_as_one_thread_does():
    """Matchers in different threads must not share a solver's working matrix."""
    rng = random.Random(3)

    def words():
        return ["".join(rng.choices("abcd", k=5)) for _ in range(12)]

    pairs = [(words(), words()) for _ in range(80)]

    def match(pair):
        return HungarianMatcher(LevenshteinComparator()).match(*pair)[0]

    expected = [match(pair) for pair in pairs]
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)  # switch often, so a shared solver fails every run
    try:
        with ThreadPoolExecutor(8) as pool:
            assert list(pool.map(match, pairs)) == expected
    finally:
        sys.setswitchinterval(interval)
