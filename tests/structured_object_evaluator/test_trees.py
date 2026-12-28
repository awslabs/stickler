"""Tests for the tree-based structured object evaluation."""

import signal

import pytest

from stickler.comparators.levenshtein import LevenshteinComparator
from stickler.structured_object_evaluator.trees import (
    ANLSDict,
    ANLSLeaf,
    ANLSList,
    ANLSNone,
    ANLSTree,
    ANLSTuple,
)


class TestANLSTree:
    """Test cases for the ANLSTree base class and factory methods."""

    def test_make_tree_leaf_types(self):
        """Test creating leaf nodes for primitive types."""
        # Test string
        tree = ANLSTree.make_tree("hello", is_gt=True)
        assert isinstance(tree, ANLSLeaf)
        assert tree.obj == "hello"

        # Test number
        tree = ANLSTree.make_tree(42, is_gt=True)
        assert isinstance(tree, ANLSLeaf)
        assert tree.obj == 42

        # Test boolean
        tree = ANLSTree.make_tree(True, is_gt=True)
        assert isinstance(tree, ANLSLeaf)
        assert tree.obj

        # Test None
        tree = ANLSTree.make_tree(None, is_gt=True)
        assert isinstance(tree, ANLSNone)
        assert tree.obj is None

    def test_make_tree_container_types(self):
        """Test creating tree nodes for container types."""
        # Test list
        tree = ANLSTree.make_tree(["a", "b", "c"], is_gt=True)
        assert isinstance(tree, ANLSList)
        assert tree.obj == ["a", "b", "c"]

        # Test dict
        tree = ANLSTree.make_tree({"a": 1, "b": 2}, is_gt=True)
        assert isinstance(tree, ANLSDict)
        assert tree.obj == {"a": 1, "b": 2}

        # Test tuple (only allowed for ground truth)
        tree = ANLSTree.make_tree(("a", "b"), is_gt=True)
        assert isinstance(tree, ANLSTuple)
        assert tree.obj == ("a", "b")

    def test_tuple_not_allowed_in_prediction(self):
        """Test that tuples are not allowed in predictions."""
        with pytest.raises(ValueError):
            ANLSTree.make_tree(("a", "b"), is_gt=False)

    def test_empty_tuple_not_allowed(self):
        """Test that empty tuples are not allowed."""
        with pytest.raises(ValueError):
            ANLSTree.make_tree((), is_gt=True)


class TestANLSLeaf:
    """Test cases for the ANLSLeaf class."""

    def test_leaf_comparison_exact_match(self):
        """Test comparing leaf nodes with exact matches."""
        leaf1 = ANLSLeaf("hello", comparator=LevenshteinComparator())
        leaf2 = ANLSLeaf("hello", comparator=LevenshteinComparator())

        nls_list, closest_gt, key_scores = leaf1.nls_list(leaf2, (), [])
        assert nls_list == [1.0]
        assert closest_gt == "hello"

    def test_leaf_comparison_similar(self):
        """Test comparing leaf nodes with similar values."""
        leaf1 = ANLSLeaf("hello", comparator=LevenshteinComparator())
        leaf2 = ANLSLeaf("helo", comparator=LevenshteinComparator())

        nls_list, closest_gt, key_scores = leaf1.nls_list(leaf2, (), [])
        # With default threshold of 0.5, this should pass
        assert nls_list[0] > 0.0
        assert closest_gt == "hello"

    def test_leaf_comparison_different(self):
        """Test comparing leaf nodes with different values."""
        leaf1 = ANLSLeaf("hello", comparator=LevenshteinComparator())
        leaf2 = ANLSLeaf("world", comparator=LevenshteinComparator())

        nls_list, closest_gt, key_scores = leaf1.nls_list(leaf2, (), [])
        # With default threshold of 0.5, this should fail
        assert nls_list == [0.0]
        assert closest_gt == "hello"

    def test_leaf_comparison_type_mismatch(self):
        """Test comparing a leaf node with a non-leaf node."""
        leaf = ANLSLeaf("hello", comparator=LevenshteinComparator())
        list_node = ANLSList(["hello"], is_gt=True, comparator=LevenshteinComparator())

        nls_list, closest_gt, key_scores = leaf.nls_list(list_node, (), [])
        assert nls_list == [0.0]
        assert closest_gt == "hello"


class TestANLSNone:
    """Test cases for the ANLSNone class."""

    def test_none_comparison_exact_match(self):
        """Test comparing None nodes with exact matches."""
        none1 = ANLSNone(comparator=LevenshteinComparator())
        none2 = ANLSNone(comparator=LevenshteinComparator())

        nls_list, closest_gt, key_scores = none1.nls_list(none2, (), [])
        assert nls_list == [1.0]
        assert closest_gt is None

    def test_none_comparison_with_empty_containers(self):
        """Test comparing None with empty containers."""
        none = ANLSNone(comparator=LevenshteinComparator())

        # Empty list
        empty_list = ANLSList([], is_gt=False, comparator=LevenshteinComparator())
        nls_list, closest_gt, key_scores = none.nls_list(empty_list, (), [])
        assert nls_list == [1.0]

        # Empty dict
        empty_dict = ANLSDict({}, is_gt=False, comparator=LevenshteinComparator())
        nls_list, closest_gt, key_scores = none.nls_list(empty_dict, (), [])
        assert nls_list == [1.0]

        # Empty string
        empty_string = ANLSLeaf("", comparator=LevenshteinComparator())
        nls_list, closest_gt, key_scores = none.nls_list(empty_string, (), [])
        assert nls_list == [1.0]

    def test_none_comparison_with_non_empty(self):
        """Test comparing None with non-empty values."""
        none = ANLSNone(comparator=LevenshteinComparator())

        # Non-empty list
        non_empty_list = ANLSList(
            ["a"], is_gt=False, comparator=LevenshteinComparator()
        )
        nls_list, closest_gt, key_scores = none.nls_list(non_empty_list, (), [])
        assert nls_list == [0.0]

        # Non-empty string
        non_empty_string = ANLSLeaf("hello", comparator=LevenshteinComparator())
        nls_list, closest_gt, key_scores = none.nls_list(non_empty_string, (), [])
        assert nls_list == [0.0]


class TestANLSListRejectsAScoreOutsideTheRange:
    """#684: the ANLS* solver must not be handed an inf, nan or large cost.

    ``ANLSList`` runs Munkres itself, separately from ``HungarianMatcher`` (see
    the ``algorithms`` README), so it needs its own guard before the solve. A
    large finite cost hangs it too: Munkres shrinks the cost by at most
    ``sys.maxsize`` per pass.
    """

    @pytest.mark.parametrize("value", [float("inf"), float("nan"), 1e30])
    def test_a_leaf_score_outside_the_range_raises_instead_of_hanging(self, value):
        class Weird(LevenshteinComparator):
            def _compare(self, a, b):
                return value

        def on_alarm(signum, frame):
            raise TimeoutError(
                "_hungarian did not return: solver got a cost outside 0.0..1.0"
            )

        gt = ANLSTree.make_tree(["a", "b"], is_gt=True, comparator=Weird())
        pred = ANLSTree.make_tree(["c", "d"], is_gt=False, comparator=Weird())

        old = signal.signal(signal.SIGALRM, on_alarm)
        signal.alarm(5)
        try:
            with pytest.raises(ValueError, match="between 0.0 and 1.0"):
                gt.anls(pred)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)

    def test_a_finite_score_still_reaches_the_solver(self):
        # The guard is for the hang only; ordinary scores solve as before.
        gt = ANLSList(["a", "b"], is_gt=True, comparator=LevenshteinComparator())
        pred = ANLSList(["b", "a"], is_gt=False, comparator=LevenshteinComparator())
        _, _, indexes, _ = gt._hungarian(pred, (), [{}])
        assert len(indexes) == 2


class TestANLSDict:
    """Test cases for the ANLSDict class."""

    def test_dict_comparison_exact_match(self):
        """Test comparing dictionary nodes with exact matches."""
        dict1 = ANLSDict(
            {"a": 1, "b": "hello"}, is_gt=True, comparator=LevenshteinComparator()
        )
        dict2 = ANLSDict(
            {"a": 1, "b": "hello"}, is_gt=False, comparator=LevenshteinComparator()
        )

        nls_list, closest_gt, key_scores = dict1.nls_list(dict2, (), [])
        assert sum(nls_list) / len(nls_list) == 1.0
        assert closest_gt == {"a": 1, "b": "hello"}

    def test_dict_comparison_missing_key(self):
        """Test comparing dictionaries with a missing key."""
        dict1 = ANLSDict(
            {"a": 1, "b": "hello"}, is_gt=True, comparator=LevenshteinComparator()
        )
        dict2 = ANLSDict({"a": 1}, is_gt=False, comparator=LevenshteinComparator())

        nls_list, closest_gt, key_scores = dict1.nls_list(dict2, (), [])
        # One key matches, one is missing
        assert len(nls_list) == 2
        assert nls_list.count(1.0) == 1  # One perfect match
        assert nls_list.count(0.0) == 1  # One missing key
        assert closest_gt == {"a": 1, "b": "hello"}

    def test_dict_comparison_extra_key(self):
        """Test comparing dictionaries with an extra key."""
        dict1 = ANLSDict({"a": 1}, is_gt=True, comparator=LevenshteinComparator())
        dict2 = ANLSDict(
            {"a": 1, "b": "hello"}, is_gt=False, comparator=LevenshteinComparator()
        )

        nls_list, closest_gt, key_scores = dict1.nls_list(dict2, (), [])
        # One key matches, one is extra
        assert len(nls_list) == 2
        assert nls_list.count(1.0) == 1  # One perfect match
        assert nls_list.count(0.0) == 1  # One extra key
        # The closest GT should include the extra key with None value
        assert closest_gt == {"a": 1, "b": None}

    def test_dict_comparison_different_values(self):
        """Test comparing dictionaries with different values."""
        dict1 = ANLSDict(
            {"a": 1, "b": "hello"}, is_gt=True, comparator=LevenshteinComparator()
        )
        dict2 = ANLSDict(
            {"a": 2, "b": "hello"}, is_gt=False, comparator=LevenshteinComparator()
        )

        nls_list, closest_gt, key_scores = dict1.nls_list(dict2, (), [])
        # One key matches, one has different value
        assert len(nls_list) == 2
        assert nls_list.count(1.0) == 1  # One perfect match
        assert nls_list.count(0.0) == 1  # One different value
        assert closest_gt == {"a": 1, "b": "hello"}


class TestANLSList:
    """Test cases for the ANLSList class."""

    def test_list_comparison_exact_match(self):
        """Test comparing list nodes with exact matches."""
        list1 = ANLSList(
            ["a", "b", "c"], is_gt=True, comparator=LevenshteinComparator()
        )
        list2 = ANLSList(
            ["a", "b", "c"], is_gt=False, comparator=LevenshteinComparator()
        )

        nls_list, closest_gt, key_scores = list1.nls_list(list2, (), [])
        assert len(nls_list) == 3  # Three items
        assert nls_list.count(1.0) == 3  # All perfect matches
        assert closest_gt == ["a", "b", "c"]

    def test_list_comparison_permutation(self):
        """Test comparing lists with permuted elements."""
        list1 = ANLSList(
            ["a", "b", "c"], is_gt=True, comparator=LevenshteinComparator()
        )
        list2 = ANLSList(
            ["c", "a", "b"], is_gt=False, comparator=LevenshteinComparator()
        )

        nls_list, closest_gt, key_scores = list1.nls_list(list2, (), [])
        assert len(nls_list) == 3  # Three items
        assert nls_list.count(1.0) == 3  # All perfect matches
        # The closest GT should match the order of the prediction
        assert closest_gt == ["c", "a", "b"]

    def test_list_comparison_missing_element(self):
        """Test comparing lists with a missing element."""
        list1 = ANLSList(
            ["a", "b", "c"], is_gt=True, comparator=LevenshteinComparator()
        )
        list2 = ANLSList(["a", "b"], is_gt=False, comparator=LevenshteinComparator())

        nls_list, closest_gt, key_scores = list1.nls_list(list2, (), [])
        assert len(nls_list) == 2  # Two matched items
        assert nls_list.count(1.0) == 2  # Two perfect matches
        # The closest GT should include the matched elements plus the missing one
        assert closest_gt == ["a", "b", "c"]

    def test_list_comparison_extra_element(self):
        """Test comparing lists with an extra element."""
        list1 = ANLSList(["a", "b"], is_gt=True, comparator=LevenshteinComparator())
        list2 = ANLSList(
            ["a", "b", "c"], is_gt=False, comparator=LevenshteinComparator()
        )

        nls_list, closest_gt, key_scores = list1.nls_list(list2, (), [])
        assert len(nls_list) == 2  # Two matched items
        assert nls_list.count(1.0) == 2  # Two perfect matches
        # The closest GT should include just the matched elements
        assert closest_gt == ["a", "b"]


class TestANLSTuple:
    """Test cases for the ANLSTuple class."""

    def test_tuple_comparison_exact_match(self):
        """Test comparing tuple nodes with exact matches."""
        tuple_node = ANLSTuple(
            ("hello", "world"), is_gt=True, comparator=LevenshteinComparator()
        )
        leaf_node = ANLSLeaf("hello", comparator=LevenshteinComparator())

        nls_list, closest_gt, key_scores = tuple_node.nls_list(leaf_node, (), [])
        assert nls_list == [1.0]
        assert closest_gt == "hello"

    def test_tuple_comparison_best_match(self):
        """Test that tuple comparison selects the best matching option."""
        tuple_node = ANLSTuple(
            ("hello", "world"), is_gt=True, comparator=LevenshteinComparator()
        )

        # Test with exact match to second option
        leaf_node1 = ANLSLeaf("world", comparator=LevenshteinComparator())
        nls_list1, closest_gt1, key_scores1 = tuple_node.nls_list(leaf_node1, (), [])
        assert nls_list1 == [1.0]
        assert closest_gt1 == "world"

        # Test with similar match to first option
        leaf_node2 = ANLSLeaf("helo", comparator=LevenshteinComparator())
        nls_list2, closest_gt2, key_scores2 = tuple_node.nls_list(leaf_node2, (), [])
        # Should match "hello" with some similarity score
        assert nls_list2[0] > 0.0
        assert closest_gt2 == "hello"

        # Test with no good match
        leaf_node3 = ANLSLeaf("xyz", comparator=LevenshteinComparator())
        nls_list3, closest_gt3, key_scores3 = tuple_node.nls_list(leaf_node3, (), [])
        # Should return the best option even if it's a poor match
        assert nls_list3 == [0.0]
        # The closest GT could be either option since both are equally bad matches
        assert closest_gt3 in ("hello", "world")


class TestANLSListScoreRange:
    """The message names the pair's score, not a value the comparator returned."""

    def test_an_out_of_range_pair_score_is_named_as_a_pair_score(self):
        from stickler.comparators.base import BaseComparator

        class Weird(BaseComparator):
            def _compare(self, a, b):
                return 1e30 if a != b else 1.0

        comparator = Weird()
        gt = ANLSList([{"k": "a", "m": "b"}], is_gt=True, comparator=comparator)
        pred = ANLSList([{"k": "x", "m": "y"}], is_gt=False, comparator=comparator)

        with pytest.raises(ValueError) as excinfo:
            gt.nls_list(pred, (), [])

        message = str(excinfo.value)
        assert "Weird scored" in message
        assert "ground truth element 0 and prediction element 0" in message
        assert "average over their keys" in message
        assert "between 0.0 and 1.0" in message
