"""Tests for ExactComparator."""

from decimal import Decimal
from enum import Enum
from fractions import Fraction

import numpy as np
import pytest

from stickler.comparators import ExactComparator

# np.float64 subclasses float, so the two are one family for the missing-value
# policy. Both orders are pinned, because a marker keyed on type() breaks them
# independently.
_FLOAT_SUBCLASS_NAN_PAIRS = [
    (lambda: np.float64("nan"), lambda: float("nan")),
    (lambda: float("nan"), lambda: np.float64("nan")),
]


class StringLevel(str, Enum):
    A = "A"
    __str__ = str.__str__


class TestExactComparator:
    """Test the ExactComparator.

    As of 0.7.0, ExactComparator is truly exact:
    - Default is case_sensitive=True
    - No punctuation/whitespace normalization
    """

    def setup_method(self):
        """Set up test fixtures."""
        # Default: case-sensitive, no normalization
        self.comparator = ExactComparator()
        # Case-insensitive variant
        self.case_insensitive = ExactComparator(case_sensitive=False)

    def test_exact_match(self):
        """Test that exact matches return 1.0."""
        assert self.comparator.compare("hello", "hello") == 1.0
        assert self.comparator.compare("123", "123") == 1.0
        assert self.comparator.compare("", "") == 1.0
        assert self.comparator.compare("SHP-2024-001", "SHP-2024-001") == 1.0

    def test_case_sensitive_by_default(self):
        """Test that case matters by default (the #199 fix)."""
        # Default is now case-sensitive
        assert self.comparator.compare("Hello", "hello") == 0.0
        assert self.comparator.compare("WORLD", "world") == 0.0
        assert self.comparator.compare("SHP-2024-001", "shp-2024-001") == 0.0

    def test_case_insensitive_option(self):
        """Test that case_sensitive=False uses casefold for matching."""
        assert self.case_insensitive.compare("Hello", "hello") == 1.0
        assert self.case_insensitive.compare("WORLD", "world") == 1.0
        assert self.case_insensitive.compare("Hello World", "hello world") == 1.0
        # casefold handles German ß correctly
        assert self.case_insensitive.compare("STRASSE", "straße") == 1.0

    def test_no_punctuation_normalization(self):
        """Test that punctuation is NOT stripped (the #199 fix).

        This is the key behavior change: "SHP-2024-001" must NOT match
        "shp 2024 001" because they are different strings.
        """
        # These should NOT match - punctuation matters
        assert self.comparator.compare("hello, world", "hello world") == 0.0
        assert self.comparator.compare("hello-world", "hello world") == 0.0
        assert self.comparator.compare("hello.world", "hello world") == 0.0
        assert self.comparator.compare("hello  world", "hello world") == 0.0
        # The #199 bug case
        assert self.comparator.compare("SHP-2024-001", "SHP 2024 001") == 0.0
        assert self.comparator.compare("ID-123", "ID 123") == 0.0

    def test_non_matching(self):
        """Test that non-matching strings return 0.0."""
        assert self.comparator.compare("hello", "world") == 0.0
        assert self.comparator.compare("123", "456") == 0.0
        assert self.comparator.compare("hello", "hello world") == 0.0

    def test_none_values(self):
        """Test that None values are handled correctly."""
        assert self.comparator.compare(None, None) == 1.0
        assert self.comparator.compare("hello", None) == 0.0
        assert self.comparator.compare(None, "world") == 0.0

    def test_non_string_values(self):
        """Test that non-string values are converted to strings."""
        assert self.comparator.compare(123, "123") == 1.0
        assert self.comparator.compare("456", 456) == 1.0
        assert self.comparator.compare(789, 789) == 1.0

    def test_binary_compare_match(self):
        """Test that binary_compare returns (1, 0) for match."""
        assert self.comparator.binary_compare("hello", "hello") == (1, 0)
        # Case mismatch is now a non-match by default
        assert self.comparator.binary_compare("Hello", "hello") == (0, 1)
        # Case-insensitive comparator matches
        assert self.case_insensitive.binary_compare("Hello", "hello") == (1, 0)

    def test_binary_compare_no_match(self):
        """Test that binary_compare returns (0, 1) for no match."""
        assert self.comparator.binary_compare("hello", "world") == (0, 1)
        assert self.comparator.binary_compare("Hello", "hello") == (0, 1)

    def test_custom_threshold(self):
        """Test that the threshold is applied correctly.

        ExactComparator only returns 0.0 or 1.0, so thresholds below 1.0
        effectively treat any non-null pair as a match in binary_compare.
        """
        comparator = ExactComparator(threshold=0.5)
        assert comparator.binary_compare("hello", "hello") == (1, 0)
        assert comparator.binary_compare("hello", "world") == (0, 1)

    def test_config_property(self):
        """Test that config only includes non-default values."""
        # Default config is None (all defaults)
        assert ExactComparator().config is None
        assert ExactComparator(case_sensitive=True).config is None

        # Non-default config is serialized
        assert ExactComparator(case_sensitive=False).config == {"case_sensitive": False}

    def test_name_property(self):
        """Test the name property."""
        assert self.comparator.name == "exact"

    def test_repr(self):
        """Test string representation."""
        assert "threshold=1.0" in repr(self.comparator)
        assert "case_sensitive=False" not in repr(self.comparator)
        assert "case_sensitive=False" in repr(self.case_insensitive)


class TestExactComparatorIdentifiers:
    """Test ExactComparator with real-world identifier patterns.

    This class specifically tests the #199 fix: identifiers must match exactly.
    """

    def setup_method(self):
        """Set up test fixtures."""
        self.comparator = ExactComparator()

    def test_invoice_ids(self):
        """Invoice IDs must match exactly."""
        assert self.comparator.compare("INV-2024-001", "INV-2024-001") == 1.0
        assert self.comparator.compare("INV-2024-001", "inv-2024-001") == 0.0
        assert self.comparator.compare("INV-2024-001", "INV 2024 001") == 0.0

    def test_uuids(self):
        """UUIDs must match exactly."""
        uuid = "550e8400-e29b-41d4-a716-446655440000"
        assert self.comparator.compare(uuid, uuid) == 1.0
        assert self.comparator.compare(uuid, uuid.upper()) == 0.0
        assert self.comparator.compare(uuid, uuid.replace("-", "")) == 0.0

    def test_skus(self):
        """SKUs must match exactly."""
        assert self.comparator.compare("SKU-ABC-123", "SKU-ABC-123") == 1.0
        assert self.comparator.compare("SKU-ABC-123", "sku-abc-123") == 0.0
        assert self.comparator.compare("SKU-ABC-123", "SKU ABC 123") == 0.0

    def test_phone_numbers(self):
        """Phone numbers: different formats are different strings.

        Note: For phone number semantic equivalence, use a specialized
        comparator or pre-normalize to E.164 format.
        """
        assert self.comparator.compare("555-123-4567", "555-123-4567") == 1.0
        assert self.comparator.compare("555-123-4567", "(555) 123-4567") == 0.0
        assert self.comparator.compare("555-123-4567", "5551234567") == 0.0

    def test_emails(self):
        """Emails: ExactComparator is case-sensitive by default.

        Note: For RFC-compliant email matching (domain case-insensitive),
        use case_sensitive=False or a specialized email comparator.
        """
        assert self.comparator.compare("user@example.com", "user@example.com") == 1.0
        assert self.comparator.compare("user@example.com", "USER@EXAMPLE.COM") == 0.0

        # Case-insensitive option for emails
        ci = ExactComparator(case_sensitive=False)
        assert ci.compare("user@example.com", "USER@EXAMPLE.COM") == 1.0


class TestExactComparatorSets:
    """A set is compared by membership, not by its iteration order.

    `str(set)` follows iteration order, which depends on PYTHONHASHSEED and on
    how the set was built. Before this was fixed, two equal sets scored 0.0 on
    most hash seeds and 1.0 on a few, so the same comparison changed from one
    run to the next (#656).
    """

    def setup_method(self):
        """Set up test fixtures."""
        self.comparator = ExactComparator()
        self.case_insensitive = ExactComparator(case_sensitive=False)

    def test_equal_sets_score_one_whatever_the_build_order(self):
        """Two equal sets score 1.0 however each was built."""
        items = [f"item{i}" for i in range(12)]
        forward = set(items)
        backward = set(reversed(items))

        assert self.comparator.compare(forward, backward) == 1.0
        assert self.comparator.compare(forward, set(items)) == 1.0
        assert self.comparator.compare(backward, forward) == 1.0

    def test_equal_frozensets_score_one(self):
        """A frozenset is the same kind of container as a set."""
        assert self.comparator.compare({"a", "b"}, frozenset({"b", "a"})) == 1.0
        assert (
            self.comparator.compare(frozenset({"x", "y"}), frozenset({"y", "x"})) == 1.0
        )

    def test_unorderable_members_are_compared(self):
        """Members that cannot be sorted, such as a mix of int and str."""
        assert self.comparator.compare({1, "a"}, {"a", 1}) == 1.0
        assert self.comparator.compare({1, "a"}, {"a", 2}) == 0.0

    def test_different_sets_score_zero(self):
        """Sets that differ score 0.0, including a subset of the other."""
        assert self.comparator.compare({"a", "b", "c"}, {"a", "b", "d"}) == 0.0
        assert self.comparator.compare({"a", "b"}, {"a", "b", "c"}) == 0.0
        assert self.comparator.compare(set(), {"a"}) == 0.0

    def test_empty_sets_match(self):
        """Two empty sets are equal."""
        assert self.comparator.compare(set(), set()) == 1.0
        assert self.comparator.compare(set(), frozenset()) == 1.0

    def test_a_set_is_not_a_list(self):
        """A set and a list are different shapes, as a mapping and a string are."""
        assert self.comparator.compare({"a", "b"}, ["b", "a"]) == 0.0

    def test_case_insensitive_folds_the_members(self):
        """Case folding applies to each string member, not to the repr."""
        assert self.case_insensitive.compare({"A", "B"}, {"a", "b"}) == 1.0
        assert self.case_insensitive.compare({"A", "B"}, {"a", "c"}) == 0.0
        # Non-string members are left as they are.
        assert self.case_insensitive.compare({1, 2}, {2, 1}) == 1.0

    def test_case_sensitive_sets_differ_by_case(self):
        """By default, members that differ only by case are different."""
        assert self.comparator.compare({"A", "B"}, {"a", "b"}) == 0.0

    def test_members_keep_their_type(self):
        """`1`, `1.0` and `True` are as different inside a set as as scalars.

        Plain set equality uses `==`, which treats all three as equal. The scalar
        path compares their text, which keeps them apart.
        """
        assert self.comparator.compare(1, 1.0) == 0.0
        assert self.comparator.compare({1}, {1.0}) == 0.0
        assert self.comparator.compare({1}, {True}) == 0.0
        assert self.comparator.compare({1}, {1}) == 1.0
        assert self.comparator.compare({1.0}, {1.0}) == 1.0

    # The same rule, for the pairs `==` merges and the scalar path still keeps
    # apart, because it compares their text.

    @pytest.mark.parametrize(
        "left, right",
        [
            pytest.param(0.0, -0.0, id="0.0--0.0"),
            pytest.param(Decimal("1"), Decimal("1.0"), id="Decimal-1-1.0"),
        ],
    )
    def test_members_that_compare_equal_but_are_written_differently_stay_apart(
        self, left, right
    ):
        assert left == right  # the set's `==` would merge them
        assert self.comparator.compare(left, right) == 0.0
        assert self.comparator.compare({left}, {right}) == 0.0
        assert self.comparator.compare({left}, {left}) == 1.0

    def test_a_str_enum_member_is_not_its_plain_string(self):
        """A str-mixin enum member is a str, so `==` and the fold both merge it with
        its plain value. The scalar path compares its str(), which is "SE.A", not
        "A", so it stays apart there, and so it does as a member."""

        class SE(str, Enum):
            A = "A"

        for comparator in (self.comparator, self.case_insensitive):
            assert comparator.compare(SE.A, "A") == 0.0
            assert comparator.compare({SE.A}, {"A"}) == 0.0
            assert comparator.compare({SE.A}, {SE.A}) == 1.0

    @pytest.mark.parametrize(
        "member",
        [
            pytest.param(StringLevel.A, id="StrEnum"),
            pytest.param(np.str_("A"), id="np.str_"),
        ],
    )
    def test_a_str_subclass_member_is_its_plain_string(self, member):
        """A str subclass whose `str()` is its text is that text as a scalar, in
        both case modes, because the scalar path compares only `str()`. So it is
        as a member. The str-mixin enum above differs: its `str()` is "SE.A".
        """
        for comparator in (self.comparator, self.case_insensitive):
            assert str(member) == "A"
            assert comparator.compare(member, "A") == 1.0
            assert comparator.compare({member}, {"A"}) == 1.0
            assert comparator.compare({member}, {member}) == 1.0

    def test_case_insensitive_folds_a_str_subclass_member(self):
        """The fold reaches the text of a str subclass, as it reaches a plain str."""
        member = np.str_("A")
        assert self.case_insensitive.compare(member, "a") == 1.0
        assert self.case_insensitive.compare({member}, {"a"}) == 1.0
        assert self.comparator.compare({member}, {"a"}) == 0.0

    @pytest.mark.parametrize(
        "left, right",
        [
            pytest.param(1, Fraction(1), id="int-Fraction"),
            pytest.param(1, np.int64(1), id="int-np.int64"),
        ],
    )
    def test_members_with_the_same_text_and_different_types_stay_apart(
        self, left, right
    ):
        """`1` and `Fraction(1)` have the same text, so the scalar path, which
        compares text only, scores them 1.0. As members they score 0.0, because
        the key keeps the type. Both are non-strings, so both take the same
        line of `_normalize_member`, and only the type in the key separates
        them. The pairs `1`, `1.0` and `True` do not pin this: their text
        already differs. `{1}` against `{"1"}` does not either: `"1"` leaves
        by an earlier line, as a tuple.
        """
        assert not isinstance(left, str) and not isinstance(right, str)
        assert str(left) == str(right)
        assert self.comparator.compare(left, right) == 1.0
        assert self.comparator.compare({left}, {right}) == 0.0

    @pytest.mark.parametrize("member", [StringLevel.A, np.str_("A"), "a", "A"])
    @pytest.mark.parametrize("depth", [1, 2, 3])
    def test_tuple_string_members_follow_the_scalar_tuple_representation(
        self, member, depth
    ):
        for comparator in (self.comparator, self.case_insensitive):
            left, right = member, "A"
            for _ in range(depth):
                left, right = (left,), (right,)
            assert comparator.compare({left}, {right}) == comparator.compare(
                left, right
            )

    @pytest.mark.parametrize("member", [StringLevel.A, np.str_("A")])
    @pytest.mark.parametrize("case_sensitive", [True, False])
    @pytest.mark.parametrize("depth", [1, 2, 3])
    def test_tuple_representation_reaches_strings_in_nested_sets(
        self, member, case_sensitive, depth
    ):
        comparator = ExactComparator(case_sensitive=case_sensitive)
        left, right = member, "A"
        for _ in range(depth):
            left, right = frozenset({left}), frozenset({right})
        left, right = (left,), (right,)
        assert comparator.compare({left}, {right}) == comparator.compare(left, right)
        assert comparator.compare({left}, {left}) == 1.0

    def test_case_insensitive_folds_non_string_member_text(self):
        assert self.case_insensitive.compare({b"ABC"}, {b"abc"}) == 1.0
        assert self.comparator.compare({b"ABC"}, {b"abc"}) == 0.0

    def test_case_insensitive_folds_nested_sets(self):
        """Case folding reaches a set inside the set, whatever the inner order."""
        assert (
            self.case_insensitive.compare({frozenset({"A"})}, {frozenset({"a"})}) == 1.0
        )
        assert (
            self.case_insensitive.compare(
                {frozenset({"A", "B"})}, {frozenset({"b", "a"})}
            )
            == 1.0
        )
        assert (
            self.case_insensitive.compare({frozenset({"A"})}, {frozenset({"a", "x"})})
            == 0.0
        )
        # Case-sensitive, the same inner difference stays a difference.
        assert self.comparator.compare({frozenset({"A"})}, {frozenset({"a"})}) == 0.0

    def test_case_folding_preserves_tuple_structure_in_sets(self):
        assert self.case_insensitive.compare({("ABC",)}, {("abc",)}) == 1.0
        assert self.comparator.compare({("ABC",)}, {("abc",)}) == 0.0
        assert self.case_insensitive.compare({("A", "B")}, {("b", "a")}) == 0.0

    def test_two_nan_members_compare_equal_as_two_nan_values_do(self):
        # compare() reads a float NaN as absent, and two absent values score 1.0.
        # A set member must not change that: NaN != NaN under ==, so before the
        # marker every NaN was distinct and {nan} against {nan} scored 0.0.
        nan = float("nan")
        assert self.comparator.compare(nan, float("nan")) == 1.0
        assert self.comparator.compare({nan}, {float("nan")}) == 1.0
        assert self.comparator.compare({("a", nan)}, {("a", float("nan"))}) == 1.0

    def test_a_nan_member_is_still_not_a_number(self):
        nan = float("nan")
        assert self.comparator.compare({nan}, {1.0}) == 0.0
        assert self.comparator.compare({nan, 1.0}, {1.0}) == 0.0

    def test_a_none_member_is_not_the_nan_marker(self):
        assert self.comparator.compare({None}, {float("nan")}) == 0.0
        assert self.comparator.compare({None}, {None}) == 1.0

    # A NaN of any real-number type gets the marker, not only a Python float. The
    # marker lets two NaNs of one type match even though NaN != NaN.

    @pytest.mark.parametrize(
        "nan_of",
        [
            pytest.param(lambda: float("nan"), id="float"),
            pytest.param(lambda: np.float16("nan"), id="np.float16"),
            pytest.param(lambda: np.float32("nan"), id="np.float32"),
            pytest.param(lambda: np.float64("nan"), id="np.float64"),
            pytest.param(lambda: np.longdouble("nan"), id="np.longdouble"),
            pytest.param(lambda: Decimal("NaN"), id="Decimal"),
        ],
    )
    def test_two_nan_members_of_one_type_compare_equal(self, nan_of):
        nan = nan_of()
        assert self.comparator.compare(nan, nan_of()) == 1.0
        assert self.comparator.compare({nan}, {nan_of()}) == 1.0
        assert self.comparator.compare({("a", nan)}, {("a", nan_of())}) == 1.0

    def test_numpy_nan_members_keep_their_type_when_the_scalar_text_matches(self):
        a, b = np.float16("nan"), np.float32("nan")
        assert self.comparator.compare(a, b) == 1.0
        assert self.comparator.compare({a}, {b}) == 0.0

    def test_a_numpy_or_decimal_nan_member_is_still_not_a_number(self):
        nan = np.float32("nan")
        assert self.comparator.compare({nan}, {1.0}) == 0.0
        assert self.comparator.compare({nan, 1.0}, {1.0}) == 0.0
        assert self.comparator.compare({Decimal("NaN")}, {1.0}) == 0.0

    @pytest.mark.parametrize(
        "left, right",
        [
            pytest.param(
                lambda: np.float32("nan"), lambda: float("nan"), id="np32-float"
            ),
            pytest.param(
                lambda: np.float32("nan"), lambda: np.float64("nan"), id="np32-np64"
            ),
            pytest.param(
                lambda: float("nan"), lambda: Decimal("NaN"), id="float-Decimal"
            ),
            pytest.param(
                lambda: np.float32("nan"), lambda: Decimal("NaN"), id="np32-Decimal"
            ),
        ],
    )
    def test_nan_members_of_different_types_stay_apart(self, left, right):
        """The scalar distinguishes these pairs by missingness or Decimal text."""
        a, b = left(), right()
        assert self.comparator.compare(a, b) == 0.0
        assert self.comparator.compare({a}, {b}) == 0.0

    @pytest.mark.parametrize(
        "left, right", _FLOAT_SUBCLASS_NAN_PAIRS, ids=["np64-float", "float-np64"]
    )
    def test_an_np_float64_nan_member_matches_a_float_nan_member(self, left, right):
        """``np.float64`` is a ``float`` subclass, so both are absent values under
        the shared policy and score 1.0 as scalars. A numpy float array yields
        ``np.float64``, so this pair is the common one, and on 1.1.0 it scored
        1.0 as members."""
        a, b = left(), right()
        assert self.comparator.compare(a, b) == 1.0
        assert self.comparator.compare({a}, {b}) == 1.0
        assert self.comparator.compare({("a", a)}, {("a", b)}) == 1.0

    @pytest.mark.parametrize(
        "other",
        [
            pytest.param(lambda: Decimal("-NaN"), id="negative"),
            pytest.param(lambda: Decimal("NaN123"), id="payload"),
        ],
    )
    def test_decimal_nan_members_that_differ_in_sign_or_payload_stay_apart(self, other):
        """The scalar path keeps these apart, and so did 1.1.0 for members."""
        a, b = Decimal("NaN"), other()
        assert self.comparator.compare(a, b) == 0.0
        assert self.comparator.compare({a}, {b}) == 0.0
