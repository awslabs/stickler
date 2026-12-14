"""Exact string comparison comparator."""

import math
from collections.abc import Mapping as abc_Mapping
from collections.abc import Set as abc_Set
from decimal import Decimal
from typing import Any, Dict, Optional

import numpy as np

from stickler.comparators.base import BaseComparator
from stickler.utils.canonical import canonicalize_json_sorted


class ExactComparator(BaseComparator):
    """Comparator that checks for exact string equality.

    Returns 1.0 if the two values are identical, 0.0 otherwise. By default,
    comparison is case-sensitive: ``"Hello"`` does not match ``"hello"``.
    Set ``case_sensitive=False`` for case-insensitive matching using Unicode
    case folding.

    No normalization (punctuation or whitespace stripping) is performed.
    ``"SHP-2024-001"`` does not match ``"SHP 2024 001"`` — they are different
    strings. This is the correct behavior for identifiers, codes, and any
    field where the exact character sequence matters.

    Example:
        ```python
        # Default: case-sensitive exact matching
        comparator = ExactComparator()
        comparator.compare("Hello", "Hello")  # Returns 1.0
        comparator.compare("Hello", "hello")  # Returns 0.0
        comparator.compare("ID-123", "ID 123")  # Returns 0.0

        # Case-insensitive matching (uses Unicode casefold)
        ci = ExactComparator(case_sensitive=False)
        ci.compare("Hello", "hello")  # Returns 1.0
        ci.compare("STRASSE", "straße")  # Returns 1.0 (casefold handles this)
        ```

    Args:
        threshold: Similarity threshold (default 1.0). Since this comparator
            only returns 0.0 or 1.0, values below 1.0 effectively accept any
            non-null value as a match.
        case_sensitive: If True (default), comparison distinguishes case.
            If False, uses ``str.casefold()`` for Unicode-aware case folding.

    .. versionchanged:: 0.7.0
        Default changed to ``case_sensitive=True``. Punctuation and whitespace
        stripping removed — use ``LevenshteinComparator`` or ``FuzzyComparator``
        for normalized text matching. This makes ``ExactComparator`` truly exact,
        fixing #199 where ``"SHP-2024-001"`` incorrectly matched ``"shp 2024 001"``.
    """

    DEFAULT_THRESHOLD = 1.0

    def __init__(self, threshold: Optional[float] = None, case_sensitive: bool = True):
        """Initialize the comparator.

        Args:
            threshold: Similarity threshold (default 1.0)
            case_sensitive: Whether comparison is case sensitive (default True)
        """
        super().__init__(threshold=threshold)
        self.case_sensitive = case_sensitive

    @property
    def name(self) -> str:
        """Return the name of the comparator."""
        return "exact"

    @property
    def config(self) -> Optional[Dict[str, Any]]:
        """Return configuration parameters for serialization.

        Only includes non-default values to keep serialized output minimal.
        """
        cfg: Dict[str, Any] = {}
        if not self.case_sensitive:
            cfg["case_sensitive"] = False
        return cfg if cfg else None

    def _compare(self, str1: Any, str2: Any) -> float:
        """Compare two values with exact string matching.

        Args:
            str1: First value
            str2: Second value

        Returns:
            1.0 if the strings match exactly, 0.0 otherwise
        """
        # A mapping is canonicalised, not stringified. `str(dict)` preserves
        # insertion order, so two mappings with identical content scored 0.0
        # whenever their keys happened to be ordered differently -- and 1.0 when
        # they happened to agree, which is worse than a consistent answer because
        # it depends on how the JSON arrived.
        # BOTH sides, not either. Canonicalising a lone mapping made a dict equal
        # to its own JSON-string spelling, so `compare()` said 1.0 while
        # `compare_with()` classified the same pair as a false discovery (its dict
        # branch requires two dicts). A mapping and a string are different shapes.
        if isinstance(str1, abc_Mapping) and isinstance(str2, abc_Mapping):
            str1 = canonicalize_json_sorted(str1)
            str2 = canonicalize_json_sorted(str2)

        # A set is compared as a set, not stringified. `str(set)` follows
        # iteration order, which depends on PYTHONHASHSEED and on how the set was
        # built, so two equal sets scored 0.0 or 1.0 from one run to the next.
        # BOTH sides, for the same reason as the mapping branch above.
        # Compare members by their text and retain the type for non-strings.
        # Plain set equality merges members such as 1, 1.0 and True.
        if isinstance(str1, abc_Set) and isinstance(str2, abc_Set):
            fold = not self.case_sensitive
            left = {_normalize_member(value, fold) for value in str1}
            right = {_normalize_member(value, fold) for value in str2}
            return 1.0 if left == right else 0.0

        # Convert to strings if they aren't already
        str1 = str(str1)
        str2 = str(str2)

        # Apply case folding if case-insensitive
        if not self.case_sensitive:
            str1 = str1.casefold()
            str2 = str2.casefold()

        return 1.0 if str1 == str2 else 0.0

    def __repr__(self) -> str:
        """Detailed string representation."""
        parts = [f"threshold={self.threshold}"]
        if not self.case_sensitive:
            parts.append("case_sensitive=False")
        return f"ExactComparator({', '.join(parts)})"


def _normalize_member(value: Any, fold: bool, *, tuple_context: bool = False) -> tuple:
    """Make one set member comparable without depending on iteration order.

    String members use their text, and non-strings also retain their type:
    1 and Fraction(1) have the same text but distinct keys. String items
    inside tuples, including nested sets, use their printed representation.
    Nested sets remain order-independent. Text keys are folded on request.
    NumPy NaNs outside the float family retain their concrete type even when
    their scalar text matches. Python float NaNs and their subclasses share
    a marker. Decimal NaNs keep their sign and payload.
    """
    if isinstance(value, abc_Set):
        return (
            frozenset,
            frozenset(
                _normalize_member(item, fold, tuple_context=tuple_context)
                for item in value
            ),
        )
    if isinstance(value, tuple):
        return (
            type(value),
            tuple(_normalize_member(item, fold, tuple_context=True) for item in value),
        )
    if isinstance(value, str):
        # Every str is keyed by its text, a str subclass too. The scalar path
        # runs str() and compares the result, so a StrEnum member and an
        # np.str_ equal their plain string there. The str-mixin enum does not:
        # its str() is "SE.A", so its text already keeps it apart.
        # A tuple prints the repr of its contents, including strings inside
        # nested sets. Preserve that context through each container.
        text = repr(value) if tuple_context else str(value)
        return (str, text.casefold() if fold else text)
    if _is_nan(value):
        # A float NaN is absent under the shared policy (BaseComparator.compare),
        # and two absent values score 1.0. A set tests membership with ==, and
        # NaN != NaN, so give every NaN one marker to make that hold for members.
        # Keep numpy families distinct even when their printed text is "nan".
        if isinstance(value, float):
            # np.float64 subclasses float, so the two read as one absent value.
            return (float, "nan")
        if isinstance(value, Decimal):
            # The text keeps -NaN and NaN123 apart from NaN, as the scalar does.
            return (Decimal, str(value))
        return (type(value), "nan")
    text = str(value)
    return (type(value), text.casefold() if fold else text)


def _is_nan(value: Any) -> bool:
    """A NaN of any real-number type: a Python float, a numpy float scalar or 0-d
    array, or a ``Decimal``. ``isinstance(value, float)`` misses the last two
    families, as it misses ``np.float32`` everywhere else.
    """
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, Decimal):
        return value.is_nan()
    dtype = getattr(value, "dtype", None)
    if getattr(value, "ndim", None) == 0 and getattr(dtype, "kind", None) == "f":
        return bool(np.isnan(value))
    return False
