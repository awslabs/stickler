"""ANLS* comparison for structured values whose shape is not declared.

ANLS* generalizes ANLS (Average Normalized Levenshtein Similarity, a string
metric from the scene-text VQA literature) to hierarchical values: dicts,
lists, and nesting of both. Leaves are compared as strings, container scores
are averaged over the union of both sides, and list elements are paired
optimally rather than positionally.

Attribution
-----------
The ANLS* metric, and the approach of scoring structured output whose shape is
not declared by walking it as a tree, are taken from the ``anls_star`` project
(https://pypi.org/project/anls_star/), Apache-2.0. See the repository NOTICE.
Stickler's implementation lives in
``stickler.structured_object_evaluator.trees``.

One divergence: the per-leaf cutoff (tau) is a parameter here, ``leaf_threshold``,
rather than a fixed constant, because whether a near match at a leaf should earn
partial credit depends on the data being evaluated. It is deliberately not called
``threshold``: that name means "the score at which this counts as a match" on
every comparator, and a cutoff applied inside the recursion is a different thing.
"""

from collections.abc import Mapping
from typing import Any, Dict, Optional

import numpy as np
from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from stickler.comparators.base import BaseComparator
from stickler.utils.deprecation import warn_once

# Tau applied at each leaf during the recursion: the standard ANLS value.
#
# This is an algorithm parameter, NOT a verdict about the field. It changes the
# score the comparator returns, by discarding leaf similarities below it as
# noise. `threshold` is the verdict, and means here exactly what it means on
# every other comparator.
#
# Not raised above this. Tau is what separates "close enough to count" from
# noise, and a stricter cutoff collapses distinct outcomes into the same score.
# At 0.85, an abbreviated value and a missing key both score 0.6667 on a
# three-key mapping -- indistinguishable, which is the exact ranking failure
# this comparator exists to remove. At 0.5 they are 0.8542 and 0.6667.
DEFAULT_LEAF_THRESHOLD = 0.5

# Verdict threshold: at what overall ANLS* score does a mapping count as a match.
#
# The same value as BaseComparator's default.
DEFAULT_VERDICT_THRESHOLD = 0.7

# Marker for a value with no JSON representation, which is outside this
# comparator's domain. ANLS* scores JSON values: dicts, lists, and string,
# numeric or boolean leaves. An arbitrary Python object is none of those.
#
# It exists because the alternative was worse. `to_jsonable_python(fallback=str)`
# invents a text form for such a value, and for an object without a value-based
# `__repr__` that text is `<module.Class object at 0xADDRESS>`. Two of those share
# a long prefix, so edit distance rated two UNRELATED objects 0.8684 and two
# EQUAL ones 0.8857 -- it was measuring how similar two memory addresses look, and
# scoring higher for longer class names.
#
# Note the marker cannot simply be a constant string that flows into the metric:
# two identical markers would score 1.0, making every out-of-domain object match
# every other. `ANLSLeaf` short-circuits on it instead. See `_UNSCOREABLE` there.
_UNSCOREABLE = "\x00stickler:unscoreable\x00"


def _jsonable_or_unscoreable(value: Any) -> Any:
    """Fallback for `to_jsonable_python`: refuse rather than invent text.

    Only reached for types pydantic cannot represent in JSON. Everything with a
    JSON form -- `date`, `datetime`, `time`, `Decimal`, `UUID`, `Enum`, `set`,
    `tuple`, `bytes`, `Path` -- is handled natively and never arrives here.
    The exception is a NumPy number or boolean such as `numpy.int64`: pydantic
    has no serializer for it, but it does have a JSON form, its Python value.

    Warns once per type, because a value silently scoring 0.0 is indistinguishable
    from a wrong extraction. The caller needs to know the difference between "your
    prediction was wrong" and "we could not score this at all".
    """
    if isinstance(value, np.floating):
        # `.item()` widens float32(12.99) to 12.989999771118164, which misses
        # "12.99". `str` gives the shortest text that round-trips.
        return float(str(value))
    # A date or duration is left to the warning: `.item()` on a nanosecond one is
    # a bare count. `timedelta64` has to be named, NumPy files it under `np.number`.
    if isinstance(value, (np.number, np.bool_)) and not isinstance(
        value, np.timedelta64
    ):
        item = value.item()
        # `clongdouble.item()` can be another NumPy scalar, which would come
        # straight back here until pydantic gives up.
        if not isinstance(item, np.generic):
            return item
    warn_once(
        "anls-unscoreable-value",
        f"{type(value).__module__}.{type(value).__qualname__}",
        f"ANLSStarComparator cannot score a value of type "
        f"'{type(value).__qualname__}': it has no JSON representation, so there "
        "is nothing to compare. Every such value scores 0.0, whether or not the "
        "two sides are equal. Convert it to a JSON type before evaluating, give "
        "the field a nested StructuredModel if you know its shape, or declare a "
        "comparator that understands it.",
        category=UserWarning,
    )
    return _UNSCOREABLE


def _refuse_secrets(value: Any) -> Any:
    """Replace every pydantic secret leaf with ``_UNSCOREABLE``.

    Run before ``to_jsonable_python`` because that call is where the value is
    lost: pydantic masks a secret to the constant ``'**********'`` there, so two
    DIFFERENT secrets arrive at the metric byte-identical and score a perfect
    match on a mismatch (#320). The masked form is a valid JSON string, so
    ``_jsonable_or_unscoreable`` never fires for it -- a secret has to be caught
    here, while the real value is still intact.

    Detected by ``get_secret_value``, not by ``isinstance``. ``SecretStr``,
    ``SecretBytes`` and ``Secret[T]`` are SIBLINGS under a private base, so
    ``isinstance(v, Secret)`` does not match a ``SecretStr`` and naming the two
    concrete classes misses every ``Secret[T]``. The duck-type is the only public
    spelling that covers all three, and ``pydantic.types._SecretBase`` is private
    so it carries no compatibility promise.

    A secret is refused, not unwrapped: scoring it would require holding
    plaintext in the comparison and its ``non_matches`` payload, which is the
    opposite of what a secret field exists to guarantee. ``_UNSCOREABLE``
    routes it to the same refusal ANLS* already uses for out-of-domain values
    (``ANLSLeaf`` short-circuits to 0.0 without consulting equality), so an
    identical pair is refused too -- the honest signal is "not scored", not
    "matched".

    Recurses mappings, lists, tuples, sets and plain ``BaseModel`` values. A
    model is dumped with ``model_dump()`` (python mode, NOT ``mode="json"``)
    precisely because that keeps secrets as secret objects instead of masking
    them, while still lowering nested models to dicts and preserving computed
    fields. ``by_alias=True`` because ``to_jsonable_python`` keys a model by
    ALIAS: without it, inserting this function in front of that call silently
    changed the key convention for every aliased model, secrets or not.

    A set is rebuilt as a LIST, not a set. The tuple branch returns a list, and
    lists are unhashable, so ``{...}`` here raised ``TypeError`` on any
    ``Set[Tuple[...]]``. Nothing is lost: ``to_jsonable_python`` lowers a set to
    a list regardless.

    NOT reached: a secret held by a plain ``dataclass``, which falls through to
    ``return value`` and is masked downstream like before. Out of scope here;
    handle it by declaring the field on a ``BaseModel``.
    """
    if hasattr(value, "get_secret_value"):
        warn_once(
            "anls-secret-unscoreable",
            type(value).__qualname__,
            f"ANLSStarComparator refused a '{type(value).__qualname__}' value "
            "(scored 0.0): pydantic masks it to a constant before comparison, "
            "so two different secrets are indistinguishable and would score a "
            "perfect match. Unwrap it with .get_secret_value() before "
            "evaluating, or exclude the field.",
            category=UserWarning,
        )
        return _UNSCOREABLE
    if isinstance(value, BaseModel):
        return _refuse_secrets(value.model_dump(by_alias=True))
    if isinstance(value, Mapping):
        return {key: _refuse_secrets(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_refuse_secrets(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_refuse_secrets(item) for item in value]
    return value


class ANLSStarComparator(BaseComparator):
    """Score two structured values (dicts, lists, nesting) by ANLS*.

    For values whose keys are not known when the model is written, so no
    per-key comparison config can be declared. Where the keys *are* known,
    a nested ``StructuredModel`` is the better tool: it lets each field carry
    its own comparator and threshold, and it reports per-field results.

    Unlike whole-object equality, this gives partial credit and therefore
    ranks two extractors. On a three-key dict with one abbreviated value:

        ``{"vendor": "Acme Corporation", ...}`` vs ``{"vendor": "Acme Corp", ...}``

        whole-object ``==``                   -> 0.0
        ANLS* at leaf_threshold 0.5 (default) -> 0.8542
        ANLS* at leaf_threshold 0.85          -> 0.6667  (abbreviation rejected)

    Key-set differences are charged on both sides: a renamed key counts once as
    missing from the prediction and once as unexpected in it, because the score
    is normalized over the union of both key sets. A dict compared against
    itself is 1.0, and key order never matters.

    Example:
        ```python
        comparator = ANLSStarComparator()
        comparator.compare({"a": "x", "b": "y"}, {"b": "y", "a": "x"})   # 1.0
        comparator.compare({"a": "x"}, {"a": "x", "b": "y"})             # 0.5

        # Demand a closer match before a mapping counts as one
        strict = ANLSStarComparator(threshold=0.9)

        # Reject looser leaf matches when scoring
        picky = ANLSStarComparator(leaf_threshold=0.85)
        ```

    Args:
        threshold: The verdict threshold, meaning what it means on every other
            comparator: the score at or above which a field using this comparator
            counts as a match, unless the field states its own via
            ``ComparableField(threshold=...)``. Default
            ``DEFAULT_VERDICT_THRESHOLD``, 0.7.
        leaf_threshold: Tau, the per-leaf cutoff below which a leaf's string
            similarity is discarded as noise (default
            ``DEFAULT_LEAF_THRESHOLD``, 0.5).

            This is an algorithm parameter, not a verdict. It changes the score
            this comparator returns, by deciding which leaf similarities are
            signal, and it is applied at every leaf of the recursion. Keeping it
            under its own name is deliberate: ``threshold`` means one thing
            across every comparator, and an internal cutoff is a different thing.

            It is not safe to set to 0.0. Without a cutoff, an unrelated string
            earns credit for incidental character overlap, so a wholly wrong
            value scores above zero.

            Character similarity scales with length, so the same cutoff is
            lenient for a short value and strict for a long one::

                kind         | gt                    | pred                 | 0.5    | 0.7    | 0.85
                -------------|-----------------------|----------------------|--------|--------|-------
                state code   | "CA"                  | "CO"                 | 0.5000 | 0.0000 | 0.0000
                status       | "PAID"                | "PEND"               | 0.5000 | 0.0000 | 0.0000
                vendor name  | "Acme Corporation"    | "Acme Corp"          | 0.5625 | 0.0000 | 0.0000
                description  | "blue widget, 3 inch" | "blue widget 3in"    | 0.7895 | 0.7895 | 0.0000

            Raise it toward 0.7 if the dict holds short codes; keep the default
            for names or free text. Because the 0.5 and 0.7 columns disagree,
            declare the fields you care about if one dict holds both kinds.

    Leaves are text:
        Every leaf is compared as a string, whatever its Python type. That is
        canonical ANLS*: the metric comes from scene-text VQA, where every answer
        is text. What ANLS* generalises is the STRUCTURE -- aligning dict keys,
        normalising over the union of both key sets, and pairing list elements by
        Hungarian assignment.

        The cost is real and is documented rather than patched. Incidental
        character overlap on a long numeric or identifier value scores high, and
        scores ABOVE a genuine text near-miss::

            account number, 1 of 22 chars    0.9545
            date one day off                 0.9000
            amount 2x wrong                  0.8571
            "Acme Corporation"/"Acme Corp"   0.5625

        So ``leaf_threshold`` does not separate them: a cutoff high enough to
        reject that account number also deletes the partial credit this exists to
        award. **Declare a field whose values you care about**, where it gets a
        comparator chosen for its type. This comparator is for values whose shape
        you could not declare.

        A future ``infer_types=True`` would make leaves type-aware. It must
        delegate to ``stickler.auto.inference`` rather than define its own rules:
        a dict key is a field name, so ``{"amount": 1000}`` would route through
        ``infer_field_config("amount", ...)`` and get the same
        ``NumericComparator@0.95`` with ``relative_tolerance`` that a declared
        ``amount: float`` gets. Hand-rolled leaf rules would be a second
        inference table contradicting the first, which is the divergence
        https://github.com/awslabs/stickler/issues/239 exists to remove.

        The open question blocking it: inference needs a type, and the two sides
        can disagree about theirs (ground truth ``Decimal("10.50")`` against a
        prediction's string ``"10.50"``), so something must decide which side is
        authoritative. That is coercion, unresolved in
        https://github.com/awslabs/stickler/issues/49.

    Cost:
        Scoring a mapping structurally is not free, and it is dramatically more
        expensive than the whole-object equality it replaces. A 200-key flat
        dict with 18-character values and one substituted character per value
        took **2.05 ms** per comparison, against 0.00036 ms for
        ``ExactComparator`` over precomputed canonical JSON strings.

        These are medians of seven repeats on Linux, Python 3.12.14,
        RapidFuzz 3.14.3, AMD EPYC 9V74; input construction is excluded.
        Timings depend on string lengths, contents, and hardware.

        The case to watch is a dict field inside a ``List[Model]``, where
        Hungarian matching builds an n x m matrix and every cell pays the cost:

            20 line items, 30-key dict  ->  155 ms for ONE document

        Here each value has 16 characters, the prediction appends one character,
        and the predicted items are reversed. That is roughly 26 minutes over a
        10,000-document corpus for that one field. If that bites, the remedies
        are to declare a nested ``StructuredModel`` for the keys you actually
        score, or to follow
        https://github.com/awslabs/stickler/issues/204, which proposes a batch
        comparator hook and a prefilter for exactly this n x m blow-up.

    .. versionadded:: 1.0
    """

    DEFAULT_THRESHOLD = DEFAULT_VERDICT_THRESHOLD

    def __init__(
        self,
        threshold: Optional[float] = None,
        leaf_threshold: float = DEFAULT_LEAF_THRESHOLD,
    ):
        """Initialize the comparator.

        Args:
            threshold: The verdict threshold, meaning the same thing it means on
                every other comparator: the score at or above which a field
                using this comparator counts as a match, unless the field states
                its own. Default ``DEFAULT_VERDICT_THRESHOLD`` (0.7).
            leaf_threshold: Tau, the per-leaf cutoff applied during the
                recursion. An algorithm parameter, not a verdict: it changes the
                score returned. Default ``DEFAULT_LEAF_THRESHOLD`` (0.5).
        """
        super().__init__(threshold=threshold)
        self.leaf_threshold = leaf_threshold

    @property
    def name(self) -> str:
        """Comparator name for registry and export."""
        return "ANLSStarComparator"

    def _compare(self, str1: Any, str2: Any) -> float:
        """Score two structured values. Neither is None.

        Args:
            str1: Ground truth value (dict, list, or primitive).
            str2: Predicted value.

        Returns:
            ANLS* score in [0.0, 1.0].
        """
        # Imported here rather than at module scope: the trees package imports
        # comparators, so a top-level import would be circular.
        from stickler.structured_object_evaluator.trees.base import ANLSTree

        # Normalize to JSON form FIRST rather than catching the tree's
        # ValueError afterwards. `make_tree` raises for any type it has no node
        # for, and separately for a tuple on the prediction side (tuples are
        # reserved for 1-of-n ground truths). Both are reachable through
        # `Dict[str, Any]`, which can hold arbitrary objects.
        #
        # Catching ValueError around the construction would work, but it would
        # also convert a genuine bug inside tree building into a silent 0.0 --
        # the failure mode rejected in #281 for the equivalent TypeError catch.
        # Normalizing up front means the tree only ever sees types it handles,
        # so no catch is needed and a real error still surfaces.
        #
        # BOTH sides normalize identically, which means a tuple becomes a list
        # on both. ANLS*'s 1-of-n-alternatives contract (a tuple in the ground
        # truth meaning "any one of these is correct") deliberately does NOT
        # apply here: a tuple reached through a pydantic field is a tuple, not a
        # set of alternatives. Preserving it on the ground-truth side only made
        # the normalization asymmetric, so `Dict[str, Tuple[int, int]]` scored
        # 0.0 against an identical copy and 1.0 against a truncated prediction.
        # The 1-of-n contract lives on `anls_score`, which normalizes nothing.
        # Refuse secrets BEFORE coercion: to_jsonable_python masks a SecretStr
        # to a constant, which destroys the difference it is supposed to score
        # (#320). _refuse_secrets marks each secret leaf so the tree refuses it,
        # the same treatment an out-of-domain value already gets below.
        gt_value = to_jsonable_python(
            _refuse_secrets(str1), fallback=_jsonable_or_unscoreable
        )
        pred_value = to_jsonable_python(
            _refuse_secrets(str2), fallback=_jsonable_or_unscoreable
        )

        gt_tree = ANLSTree.make_tree(
            gt_value, is_gt=True, threshold=self.leaf_threshold
        )
        pred_tree = ANLSTree.make_tree(
            pred_value, is_gt=False, threshold=self.leaf_threshold
        )

        score, _closest_gt, _key_scores = gt_tree.anls(pred_tree)
        return float(score)

    @property
    def config(self) -> Optional[Dict[str, Any]]:
        """Round-trippable config for JSON-schema export.

        Only non-default values are emitted, and an all-default instance returns
        ``None``, matching ``NumericComparator.config`` and ``DateComparator``
        so an unremarkable instance adds no
        ``x-aws-stickler-comparator-config`` block to every exported schema.
        """
        config: Dict[str, Any] = {}
        if self.threshold != DEFAULT_VERDICT_THRESHOLD:
            config["threshold"] = self.threshold
        if self.leaf_threshold != DEFAULT_LEAF_THRESHOLD:
            config["leaf_threshold"] = self.leaf_threshold
        return config or None

    def __repr__(self) -> str:
        """Detailed string representation."""
        return (
            f"ANLSStarComparator(threshold={self.threshold}, "
            f"leaf_threshold={self.leaf_threshold})"
        )
