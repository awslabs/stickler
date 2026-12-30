"""A tuple or set field with no comparator named is scored as one value (#391).

The inferred comparator was ``LevenshteinComparator``. ``compare_with()`` then
classified two identical tuples or sets as a false discovery and scored 0.0,
while ``compare()`` scored edit distance over the two reprs, which for a set
follows PYTHONHASHSEED:

    t: Tuple[int, int], s: Set[str], identical  ->  compare_with 0.0, compare 1.0

The inferred comparator is now ``ExactComparator``, for the field and for a list
of them: 1.0 when the two values are equal, 0.0 otherwise. It is installed at
class-definition time, like the list of tuples in #659, so the export names it.
A comparator named with ``comparator=`` is never replaced.
"""

import collections.abc as abc
import datetime
import os
import subprocess
import sys
from typing import (
    AbstractSet,
    Annotated,
    Any,
    FrozenSet,
    ItemsView,
    KeysView,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import pytest
from pydantic import ConfigDict

from stickler import (
    BaseComparator,
    BBoxIoUComparator,
    ComparableField,
    ExactComparator,
    LevenshteinComparator,
    PointDistanceComparator,
    StructuredModel,
)


class Coord(NamedTuple):
    x: float
    y: float


class _NestedPayload(StructuredModel):
    value: int


def _holder(annotation, field=None):
    attrs = {"__annotations__": {"f": annotation}}
    if field is not None:
        attrs["f"] = field
    return type("Holder", (StructuredModel,), attrs)


def _readers(model, gt, pred):
    """The field score from ``compare_with()``, its class, and ``compare()``'s."""
    result = model(f=gt).compare_with(model(f=pred), include_confusion_matrix=True)
    counts = result["confusion_matrix"]["fields"]["f"]["overall"]
    label = [k for k in ("tp", "fd", "fa", "fn", "tn") if counts[k]]
    raw = model(f=gt).compare_field_raw("f", model(f=pred).f)
    return result["field_scores"]["f"], label, raw


class TestTheIssueReproduction:
    def test_identical_tuple_and_set_fields_score_one_in_both_readers(self):
        class Model(StructuredModel):
            t: Tuple[int, int] = ComparableField()
            s: Set[str] = ComparableField()

        gt = Model(t=(1, 2), s={"a", "b"})
        pred = Model(t=(1, 2), s={"b", "a"})
        assert gt.compare_with(pred)["field_scores"] == {"t": 1.0, "s": 1.0}
        assert gt.compare(pred) == 1.0


class TestTheInferredComparatorIsExact:
    @pytest.mark.parametrize(
        "annotation",
        [
            Tuple[int, int],
            tuple,
            Tuple[int, ...],
            Optional[Tuple[int, int]],
            Annotated[Tuple[int, int], "a point"],
            Set[str],
            set,
            FrozenSet[str],
            Optional[Set[str]],
            List[Set[str]],
            List[FrozenSet[str]],
            Coord,
            AbstractSet[str],
        ],
    )
    def test_with_comparable_field(self, annotation):
        info = _holder(annotation, ComparableField())._get_comparison_info("f")
        assert type(info.comparator) is ExactComparator
        assert info.comparator_explicit is True

    @pytest.mark.parametrize(
        "annotation", [Tuple[int, int], Set[str], List[Tuple[int, int]]]
    )
    def test_with_a_bare_annotation(self, annotation):
        info = _holder(annotation)._get_comparison_info("f")
        assert type(info.comparator) is ExactComparator
        assert info.comparator_explicit is True


class TestEachPairIsOneValue:
    @pytest.mark.parametrize(
        "annotation, gt, pred, score, label",
        [
            (Tuple[int, int], (1, 2), (1, 2), 1.0, ["tp"]),
            (Tuple[int, int], (1, 2), (1, 3), 0.0, ["fd"]),
            (Tuple[int, int], (1, 2), (2, 1), 0.0, ["fd"]),
            (Set[str], {"a", "b"}, {"b", "a"}, 1.0, ["tp"]),
            (Set[str], {"a", "b"}, {"a", "c"}, 0.0, ["fd"]),
            (Set[str], {"a", "b"}, {"a"}, 0.0, ["fd"]),
            (FrozenSet[str], frozenset({"a"}), {"a"}, 1.0, ["tp"]),
            (Optional[Tuple[int, ...]], (), (), 1.0, ["tp"]),
            (Optional[Set[str]], set(), set(), 1.0, ["tp"]),
            (Optional[Tuple[int, ...]], (), None, 0.0, ["fn"]),
            (Optional[Tuple[int, ...]], None, (), 0.0, ["fa"]),
            (Optional[Set[str]], set(), None, 0.0, ["fn"]),
            (Coord, Coord(1.0, 2.0), Coord(1.0, 2.0), 1.0, ["tp"]),
            (Coord, Coord(1.0, 2.0), Coord(2.0, 1.0), 0.0, ["fd"]),
            (AbstractSet[str], {"a", "b"}, {"b", "a"}, 1.0, ["tp"]),
            # A typed field converts its members first.
            (Tuple[float, float], (1, 2), (1.0, 2.0), 1.0, ["tp"]),
            # An untyped one keeps them, so `1` and `1.0` differ.
            (tuple, (1,), (1.0,), 0.0, ["fd"]),
            (Tuple[float, ...], (float("nan"),), (float("nan"),), 1.0, ["tp"]),
        ],
    )
    def test_compare_with_and_compare_agree(self, annotation, gt, pred, score, label):
        model = _holder(annotation, ComparableField())
        field_score, field_label, raw = _readers(model, gt, pred)
        assert (field_score, field_label) == (score, label)
        if gt is not None and pred is not None:
            assert raw == score


def test_a_forward_reference_resolved_later_is_inferred_too():
    # The annotation is a string at class definition, so the install path
    # cannot see the tuple or set; the read-time copy of it decides instead.
    class Model(StructuredModel):
        t: "Tuple[int, Later]" = ComparableField()
        s: "Set[Later]" = ComparableField()

    Later = int  # noqa: F841, read by model_rebuild() from this frame
    Model.model_rebuild()
    for name in ("t", "s"):
        info = Model._get_comparison_info(name)
        assert type(info.comparator) is ExactComparator
        assert info.comparator_explicit is True
    gt = Model(t=(1, 2), s={1, 2})
    pred = Model(t=(1, 2), s={2, 1})
    assert gt.compare_with(pred)["field_scores"] == {"t": 1.0, "s": 1.0}
    assert gt.compare(pred) == 1.0


class TestEveryPathGivesOneVerdict:
    """A tuple field, a tuple in a list and ``comparator: auto`` agree."""

    TUPLE_PAIRS = [((1, 2), (1, 2)), ((1, 2), (2, 1)), ((), ()), ((1,), (1.0,))]
    SET_PAIRS = [({"a", "b"}, {"b", "a"}), ({1}, {1.0}), ({1}, {True}), (set(), set())]

    def _paths(self, element, auto_type):
        field = _holder(element, ComparableField(threshold=0.5))
        listed = _holder(List[element], ComparableField(threshold=0.5))
        auto = StructuredModel.model_from_json(
            {
                "model_name": "Cfg",
                "fields": {"f": {"type": auto_type, "comparator": "auto"}},
            }
        )
        return field, listed, auto

    def _verdicts(self, element, auto_type, gt, pred):
        field, listed, auto = self._paths(element, auto_type)

        def score(model, a, b):
            return model(f=a).compare_with(model(f=b))["field_scores"]["f"]

        return {
            "field": score(field, gt, pred),
            "list": score(listed, [gt], [pred]),
            "auto": score(auto, gt, pred),
            "exact": ExactComparator().compare(gt, pred),
        }

    @pytest.mark.parametrize("gt, pred", TUPLE_PAIRS)
    def test_tuples(self, gt, pred):
        verdicts = self._verdicts(tuple, "tuple", gt, pred)
        assert len(set(verdicts.values())) == 1, verdicts

    @pytest.mark.parametrize("gt, pred", SET_PAIRS)
    def test_sets(self, gt, pred):
        verdicts = self._verdicts(set, "set", gt, pred)
        assert len(set(verdicts.values())) == 1, verdicts


@pytest.mark.parametrize("seed", ["0", "1", "2", "3", "5", "42"])
def test_the_verdict_does_not_depend_on_the_hash_seed(seed):
    # A subprocess, because the hash seed is fixed when Python starts.
    code = """
from typing import Set
from stickler import ComparableField, StructuredModel

class Model(StructuredModel):
    s: Set[str] = ComparableField()

items = [f"item{i}" for i in range(12)]
gt, pred = Model(s=set(items)), Model(s=set(reversed(items)))
print(gt.compare_with(pred)["field_scores"]["s"], gt.compare(pred))
"""
    env = {**os.environ, "PYTHONHASHSEED": seed}
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["1.0", "1.0"]


class TestATupleInsideAListedModel:
    """An identical ``List[StructuredModel]`` with a tuple sub-field scored 0.5."""

    class Point(StructuredModel):
        name: str = ComparableField()
        loc: Tuple[float, float] = ComparableField()

    class Doc(StructuredModel):
        pts: List["TestATupleInsideAListedModel.Point"] = ComparableField()

    def _doc(self, *locs):
        return self.Doc(
            pts=[self.Point(name=f"p{i}", loc=loc) for i, loc in enumerate(locs)]
        )

    def test_identical_lists_score_one(self):
        gt = self._doc((40.7128, -74.006), (51.5, -0.12))
        pred = self._doc((40.7128, -74.006), (51.5, -0.12))
        assert gt.compare_with(pred)["overall_score"] == 1.0
        assert gt.compare(pred) == 1.0

    def test_one_flipped_longitude_costs_that_item(self):
        gt = self._doc((40.7128, -74.006), (51.5, -0.12))
        pred = self._doc((40.7128, 74.006), (51.5, -0.12))
        result = gt.compare_with(pred, include_confusion_matrix=True)
        counts = result["confusion_matrix"]["fields"]["pts"]["overall"]
        assert (counts["tp"], counts["fd"]) == (1, 1)
        assert result["overall_score"] == pytest.approx(0.75)
        assert gt.compare(pred) == pytest.approx(0.75)


class TestATupleOrSetValueIsOneValueInAnyField:
    """With an inferred comparator, the value decides, not only the annotation.

    An ``Any`` field holding two identical tuples scored 0.0 in
    ``compare_with()``, and 1.0 in ``compare()`` through the inferred
    Levenshtein. Two tuples, or two sets, now go to ``ExactComparator`` in both.
    A ``Sequence[int]`` field treats tuples as lists instead (#664).
    """

    @pytest.mark.parametrize("annotation", [Any, Optional[Any]])
    @pytest.mark.parametrize(
        "gt, pred, score, label",
        [
            ((1, 2), (1, 2), 1.0, ["tp"]),
            ((1, 2), (2, 1), 0.0, ["fd"]),
            ((1, 2), [1, 2], 0.0, ["fd"]),
            ((), (), 1.0, ["tp"]),
            ((), None, 0.0, ["fn"]),
        ],
    )
    def test_a_tuple(self, annotation, gt, pred, score, label):
        model = _holder(annotation, ComparableField())
        field_score, field_label, raw = _readers(model, gt, pred)
        assert (field_score, field_label) == (score, label)
        assert raw == score

    @pytest.mark.parametrize(
        "gt, pred, score, label",
        [
            ((1, 2), (1, 2), 1.0, ["tp"]),
            ((1, 2), (2, 1), 1.0, ["tp"]),
            ((1, 2), [1, 2], 1.0, ["tp"]),
            ((), (), 1.0, ["tn"]),
            ((), None, 1.0, ["tn"]),
        ],
    )
    def test_a_tuple_in_sequence_int_field(self, gt, pred, score, label):
        model = _holder(Optional[Sequence[int]], ComparableField())
        field_score, field_label, raw = _readers(model, gt, pred)
        assert field_score == score
        assert field_label == label
        assert raw == score

    @pytest.mark.parametrize(
        "gt, pred, score, label",
        [
            ({"a", "b"}, {"b", "a"}, 1.0, ["tp"]),
            ({"a"}, frozenset({"a"}), 1.0, ["tp"]),
            ({"a", "b"}, {"a"}, 0.0, ["fd"]),
            (set(), set(), 1.0, ["tp"]),
            ((1, 2), {1, 2}, 0.0, ["fd"]),
        ],
    )
    def test_a_set(self, gt, pred, score, label):
        model = _holder(Any, ComparableField())
        assert _readers(model, gt, pred) == (score, label, score)

    @pytest.mark.parametrize(
        "gt, pred, score, label",
        [
            ((1, 2), "(1, 2)", 0.0, ["fd"]),
            ({"a"}, "{'a'}", 0.0, ["fd"]),
            (frozenset({"a"}), "frozenset({'a'})", 0.0, ["fd"]),
            (("A",), ("a",), 0.0, ["fd"]),
            (datetime.date(2020, 1, 2), datetime.date(2020, 1, 2), 1.0, ["tp"]),
            (datetime.timedelta(3), datetime.timedelta(3), 1.0, ["tp"]),
        ],
    )
    def test_any_other_pair_keeps_its_rule(self, gt, pred, score, label):
        # A tuple or set against its own repr is still a mismatch, the
        # comparator is case sensitive, and scalars still reach the inferred one.
        model = _holder(Any, ComparableField())
        assert _readers(model, gt, pred) == (score, label, score)

    def test_a_dict_view_keeps_its_rule(self):
        # A dict view is an abstract set whose members need not be hashable.
        items = {"a": bytearray(b"x")}.items()
        model = _holder(Any, ComparableField())
        assert _readers(model, items, items) == (0.0, ["fd"], 0.0)

    @pytest.mark.parametrize(
        "annotation, view",
        [(ItemsView, {"k": [1]}.items()), (KeysView, {"k": [1]}.keys())],
    )
    def test_a_dict_view_annotation_keeps_its_rule(self, annotation, view):
        # An `ItemsView` of unhashable values raised in both readers.
        model = _holder(annotation, ComparableField())
        assert _readers(model, view, view) == (0.0, ["fd"], 0.0)

    def test_a_user_abstract_set_annotation_keeps_its_rule(self):
        # Like a dict view, its members need not be hashable.
        class Bag(abc.Set):
            def __init__(self, items):
                self._items = list(items)

            def __contains__(self, item):
                return item in self._items

            def __iter__(self):
                return iter(self._items)

            def __len__(self):
                return len(self._items)

        model = type(
            "Holder",
            (StructuredModel,),
            {
                "__annotations__": {"f": Bag},
                "f": ComparableField(),
                "model_config": ConfigDict(arbitrary_types_allowed=True),
            },
        )
        assert _readers(model, Bag([[1]]), Bag([[1]])) == (0.0, ["fd"], 0.0)

    def test_a_declared_comparator_is_kept(self):
        model = _holder(Any, ComparableField(comparator=LevenshteinComparator()))
        field_score, label, raw = _readers(model, (1, 2), (2, 1))
        assert label == ["tp"]
        assert field_score == raw == pytest.approx(0.6667, abs=1e-4)

    def test_a_nested_model_and_a_list_item_agree(self):
        inner = _holder(Any, ComparableField())

        class Outer(StructuredModel):
            one: inner = ComparableField()
            many: List[inner] = ComparableField()

        gt = Outer(one=inner(f=(1, 2)), many=[inner(f=(1, 2)), inner(f=(5, 6))])
        same = Outer(one=inner(f=(1, 2)), many=[inner(f=(5, 6)), inner(f=(1, 2))])
        assert gt.compare_with(same)["field_scores"] == {"one": 1.0, "many": 1.0}
        assert gt.compare(same) == 1.0

        flipped = Outer(one=inner(f=(2, 1)), many=[inner(f=(5, 6)), inner(f=(2, 1))])
        result = gt.compare_with(flipped, include_confusion_matrix=True)
        counts = result["confusion_matrix"]["fields"]["many"]["overall"]
        assert (counts["tp"], counts["fd"]) == (1, 1)
        assert result["field_scores"] == {"one": 0.0, "many": 0.5}
        assert gt.compare(flipped) == result["overall_score"] == 0.25

    @pytest.mark.parametrize("seed", ["0", "1", "2", "3", "5", "42"])
    def test_a_set_does_not_depend_on_the_hash_seed(self, seed):
        code = """
from typing import Any
from stickler import ComparableField, StructuredModel

class Model(StructuredModel):
    s: Any = ComparableField()

items = [f"item{i}" for i in range(12)]
gt, pred = Model(s=set(items)), Model(s=set(reversed(items)))
print(gt.compare_with(pred)["field_scores"]["s"], gt.compare(pred))
"""
        env = {**os.environ, "PYTHONHASHSEED": seed}
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.split() == ["1.0", "1.0"]


class TestADeclaredComparatorIsKept:
    def test_levenshtein_still_scores_the_repr(self):
        model = _holder(
            Tuple[int, int], ComparableField(comparator=LevenshteinComparator())
        )
        info = model._get_comparison_info("f")
        assert type(info.comparator) is LevenshteinComparator
        assert info.comparator_explicit is True
        field_score, _, raw = _readers(model, (1, 2), (2, 1))
        assert field_score == raw == pytest.approx(0.6667, abs=1e-4)

    def test_point_distance_is_kept(self):
        comparator = PointDistanceComparator(max_distance=1.0)
        model = _holder(Tuple[float, float], ComparableField(comparator=comparator))
        assert model._get_comparison_info("f").comparator is comparator
        field_score, _, raw = _readers(model, (0.0, 0.0), (0.0, 0.5))
        assert field_score == raw == comparator.compare((0.0, 0.0), (0.0, 0.5))


class _FixedScore(BaseComparator):
    def _compare(self, a, b):
        return 0.42


class TestADeclaredComparatorFollowsOneGateInCompare:
    """compare() calls a declared comparator on a tuple against a set, as
    compare_with() does, and an inferred one on neither. A tuple or set against
    a structured value (list, dict, or model) is a mismatch in both readers
    (#719): compare() used to call the declared comparator there, while
    compare_with() reported a false discovery.
    """

    @pytest.mark.parametrize(
        "annotation, comparator, gt, pred, score",
        [
            (Any, _FixedScore(), {1, 2}, (1, 2), 0.42),
            (Any, LevenshteinComparator(), (1, 2), {1, 2}, 0.6667),
        ],
    )
    def test_compare_calls_it(self, annotation, comparator, gt, pred, score):
        model = _holder(annotation, ComparableField(comparator=comparator))
        assert model(f=gt).compare_field_raw("f", pred) == pytest.approx(
            score, abs=1e-4
        )
        assert model(f=gt).compare(model(f=pred)) == pytest.approx(score, abs=1e-4)

    @pytest.mark.parametrize(
        "annotation, comparator, gt, pred",
        [
            (
                Any,
                PointDistanceComparator(max_distance=1.0),
                (1.0, 2.0),
                [1.0, 2.0],
            ),
            (Any, _FixedScore(), (1.0, 2.0), [1.0, 2.0]),
            (Any, _FixedScore(), [1.0, 2.0], (1.0, 2.0)),
            (Any, _FixedScore(), {1, 2}, [1, 2]),
            (Any, _FixedScore(), (1, 2), {"a": 1}),
            (Any, _FixedScore(), {1, 2}, _NestedPayload(value=1)),
            (Any, BBoxIoUComparator(), (0, 0, 10, 10), [0, 0, 10, 10]),
        ],
    )
    def test_a_structured_value_against_a_tuple_or_set_mismatches_in_both_readers(
        self, annotation, comparator, gt, pred
    ):
        model = _holder(annotation, ComparableField(comparator=comparator))
        assert _readers(model, gt, pred) == (0.0, ["fd"], 0.0)
        assert model(f=gt).compare(model(f=pred)) == 0.0

    def test_listed_models_do_not_pair_on_a_tuple_against_a_list(self):
        """Pairing reads compare(), so the item paired at 1.0 and counted as a
        true positive whose only field compare_with() scored 0.0."""

        class Point(StructuredModel):
            pt: Any = ComparableField(
                comparator=PointDistanceComparator(max_distance=1.0)
            )

        class Scene(StructuredModel):
            pts: List[Point] = ComparableField()

        gt = Scene(pts=[Point(pt=(1.0, 2.0))])
        pred = Scene(pts=[Point(pt=[1.0, 2.0])])
        assert gt.pts[0].compare(pred.pts[0]) == 0.0
        result = gt.compare_with(pred, include_confusion_matrix=True)
        counts = result["confusion_matrix"]["fields"]["pts"]["overall"]
        assert (counts["tp"], counts["fd"]) == (0, 1)
        assert result["field_scores"]["pts"] == 0.0

    @pytest.mark.parametrize("gt, pred", [((1.0, 2.0), [1.0, 2.0]), ((1, 2), {1, 2})])
    def test_an_inferred_one_is_not_called(self, gt, pred):
        model = _holder(Any, ComparableField())
        assert _readers(model, gt, pred) == (0.0, ["fd"], 0.0)


class _TypeAware(BaseComparator):
    def _compare(self, a, b):
        return 0.3 if type(a) is type(b) else 0.7


_DECLARED_PAIRS = [
    ((1.0, 2.0), [1.0, 2.0]),
    ([1.0, 2.0], (1.0, 2.0)),
    ((1.0, 2.0), (1.0, 2.0)),
    ((1.0, 2.0), (2.0, 1.0)),
    ((1, 2), {1, 2}),
    ({1, 2}, (1, 2)),
    ({"a"}, {"a", "b"}),
    ((0, 0, 10, 10), [0, 0, 10, 10]),
    ((), []),
]


class TestADeclaredComparatorScoresAsBefore:
    """A declared comparator on an ``Any`` field, measured before #391.

    Each row is ``(compare(), compare_with())`` for the pairs above, in order.
    The rows that hold a list are the exception: ``compare()`` scored them, and
    since #719 it gives 0.0 as ``compare_with()`` does. Where the two numbers
    still differ, the raw score is under the field's threshold.
    """

    @pytest.mark.parametrize(
        "comparator, expected",
        [
            pytest.param(
                PointDistanceComparator(max_distance=1.0),
                [
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (1.0, 1.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                ],
                id="point-distance",
            ),
            pytest.param(
                _TypeAware(),
                [
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (0.3, 0.0),
                    (0.3, 0.0),
                    (0.7, 0.7),
                    (0.7, 0.7),
                    (0.3, 0.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                ],
                id="custom",
            ),
            pytest.param(
                LevenshteinComparator(),
                [
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (1.0, 1.0),
                    (0.8, 0.8),
                    (0.6667, 0.6667),
                    (0.6667, 0.6667),
                    (0.5, 0.5),
                    (0.0, 0.0),
                    (0.0, 0.0),
                ],
                id="levenshtein",
            ),
            pytest.param(
                BBoxIoUComparator(),
                [(0.0, 0.0)] * 9,
                id="bbox-iou",
            ),
        ],
    )
    def test_both_readers(self, comparator, expected):
        model = _holder(Any, ComparableField(comparator=comparator))
        measured = []
        for gt, pred in _DECLARED_PAIRS:
            left, right = model(f=gt), model(f=pred)
            measured.append(
                (
                    round(left.compare(right), 4),
                    round(left.compare_with(right)["field_scores"]["f"], 4),
                )
            )
        assert measured == expected


class TestTheExportNamesTheComparatorThatScores:
    def _model(self):
        class Model(StructuredModel):
            t: Tuple[int, int] = ComparableField(threshold=0.5)

        return Model

    def test_to_stickler_config_names_exact(self):
        config = self._model().to_stickler_config()
        assert config["fields"]["t"]["comparator"] == "ExactComparator"

    def test_the_json_schema_names_exact(self):
        schema = self._model().to_json_schema()
        prop = schema["properties"]["t"]
        assert prop["x-aws-stickler-comparator"] == "ExactComparator"

    def test_a_re_imported_model_scores_as_the_original(self):
        model = self._model()
        reimported = StructuredModel.model_from_json(model.to_stickler_config())
        for gt, pred in (((1, 2), (1, 2)), ((1, 2), (2, 1)), ((1, 2), (1, 3))):
            scores = [
                m(t=gt).compare_with(m(t=pred))["field_scores"]["t"]
                for m in (model, reimported)
            ]
            assert scores[0] == scores[1], (gt, pred)


class TestTheReportSaysTuplesAndSetsAreExact:
    """The reported comparator names the one rule an inferred one adds (#718).

    A field typed ``Any`` names no comparator, so the
    inferred one is what the report shows: Levenshtein. The bare name claims a
    score the field never produces for a whole value that is two tuples or two
    sets, which is scored exactly, so the report says that too.

    Only where the rule can apply: a ``str`` or ``int`` field cannot hold a tuple
    at all, so it carries neither the line nor the suffix.
    """

    @pytest.mark.parametrize(
        "annotation", [Any, object, Sequence, Optional[Any]]
    )
    def test_the_comparison_info_says_it(self, annotation):
        info = _holder(annotation, ComparableField())._get_comparison_info("f")
        assert info.comparator_explicit is False
        assert info.per_value_exact is True
        assert info.comparator_description == (
            "LevenshteinComparator (tuples and sets compared exactly)"
        )

    @pytest.mark.parametrize("annotation", [Tuple[int, int], Set[str]])
    def test_a_tuple_or_set_field_is_reported_by_name_alone(self, annotation):
        # The install path names ExactComparator and marks it explicit, so its
        # name is the whole answer.
        info = _holder(annotation, ComparableField())._get_comparison_info("f")
        assert info.comparator_explicit is True
        assert info.per_value_exact is False
        assert info.comparator_description == "ExactComparator"

    def test_a_declared_comparator_is_reported_by_name_alone(self):
        model = _holder(Any, ComparableField(comparator=LevenshteinComparator()))
        info = model._get_comparison_info("f")
        assert info.comparator_explicit is True
        assert info.per_value_exact is False
        assert info.comparator_description == "LevenshteinComparator"

    @pytest.mark.parametrize("annotation", [Any, object, Sequence])
    def test_explain_carries_the_line(self, annotation):
        from stickler.auto import eval_for

        why = eval_for(_holder(annotation, ComparableField())).explain()["f"]["why"]
        assert why[-1] == (
            "value:tuple|set -> ExactComparator per value "
            "(two tuples, or two sets, are compared exactly)"
        )

    @pytest.mark.parametrize(
        "annotation",
        [
            List[Any],
            Sequence[Any],
            List[Sequence[int]],
            Sequence[Sequence[int]],
            Sequence[Tuple[int, int]],
        ],
    )
    def test_a_list_says_it_about_its_elements(self, annotation):
        # A tuple inside a `List[Any]` is compared exactly too (#717). A
        # `Sequence[...]` field is a list, whose elements stay tuples (#664).
        from stickler.auto import eval_for

        model = _holder(annotation, ComparableField())
        why = eval_for(model).explain()["f"]["why"]
        assert why[-1].startswith("value:tuple|set -> ExactComparator")
        assert model(f=[(1, 2)]).compare(model(f=[(2, 1)])) == 0.0

    @pytest.mark.parametrize(
        "annotation",
        [
            str,
            int,
            float,
            Union[int, str],
            List[str],
            List[Tuple[int, int]],
            Sequence[int],
            Optional[Sequence[str]],
        ],
    )
    def test_a_field_that_cannot_hold_a_tuple_carries_no_line(self, annotation):
        from stickler.auto import eval_for

        model = _holder(annotation, ComparableField())
        info = model._get_comparison_info("f")
        assert info.per_value_exact is False
        assert "compared exactly" not in info.comparator_description
        why = eval_for(model).explain()["f"]["why"]
        assert not [w for w in why if w.startswith("value:tuple|set")]

    def test_scoring_does_not_ask(self, monkeypatch):
        # Only reports read it. Working it out for every field of every pair made
        # `compare_with` measurably slower (#718 review, M2).
        from stickler.structured_object_evaluator.models import comparison_info

        def fail(annotation):
            raise AssertionError("asked while scoring")

        monkeypatch.setattr(comparison_info, "_may_hold_a_tuple_or_set", fail)
        model = _holder(Any, ComparableField())
        assert model(f=(1, 2)).compare_with(model(f=(1, 2)))["overall_score"] == 1.0

    def test_a_forward_reference_is_read_after_it_resolves(self):
        model = _holder("Later", ComparableField())
        assert model._get_comparison_info("f").per_value_exact is False
        model.model_rebuild(_types_namespace={"Later": Any})
        assert model._get_comparison_info("f").per_value_exact is True

    def test_a_declared_comparator_carries_no_line(self):
        # A declared comparator is called for a tuple pair too, so the inferred
        # rule is not what scores it.
        from stickler.auto import eval_for

        model = _holder(Any, ComparableField(comparator=LevenshteinComparator()))
        why = eval_for(model).explain()["f"]["why"]
        assert not [w for w in why if w.startswith("value:tuple|set")]

    def test_a_nested_model_field_does_not_carry_the_line(self):
        from stickler.auto import eval_for

        class Inner(StructuredModel):
            x: int = ComparableField()

        class Outer(StructuredModel):
            inner: Inner = ComparableField()
            inners: List[Inner] = ComparableField()

        explained = eval_for(Outer).explain()
        for name in ("inner", "inners"):
            why = explained[name]["why"]
            assert not [w for w in why if w.startswith("value:tuple|set")]


class TestCollectionsInsideListOfAny:
    """Tuples and sets inside List[Any] score as one value under an inferred comparator (#717)."""

    @pytest.mark.parametrize("field", [ComparableField(), None], ids=["field", "bare"])
    @pytest.mark.parametrize(
        "gt, pred, expected_score",
        [
            ([(1, 2)], [(1, 2)], 1.0),
            ([(1, 2)], [(2, 1)], 0.0),
            ([{"a", "b"}], [{"b", "a"}], 1.0),
            ([{"a", "b"}], [{"a", "c"}], 0.0),
            ([frozenset({"a", "b"})], [{"b", "a"}], 1.0),
            ([(1, 2)], [{1, 2}], 0.0),
            ([(1, 2)], ["(1, 2)"], 0.0),
            ([(1, 2), {"a", "b"}], [{"b", "a"}, (1, 2)], 1.0),
            ([(1, 2), "hello"], [(2, 1), "hello"], 0.5),
        ],
    )
    def test_both_readers_agree(self, field, gt, pred, expected_score):
        model = _holder(List[Any], field)
        left, right = model(f=gt), model(f=pred)
        assert left.compare_with(right)["overall_score"] == expected_score
        assert left.compare(right) == expected_score

    @pytest.mark.parametrize("seed", ["5", "24", "30"])
    def test_equal_sets_score_one_under_any_hash_seed(self, seed):
        script = (
            "from typing import Any, List\n"
            "from stickler import ComparableField, StructuredModel\n"
            "class L(StructuredModel):\n"
            "    f: List[Any] = ComparableField()\n"
            "a, b = L(f=[{'a', 'b'}]), L(f=[{'b', 'a'}])\n"
            "assert a.compare_with(b)['overall_score'] == 1.0\n"
            "assert a.compare(b) == 1.0\n"
        )
        env = dict(os.environ, PYTHONHASHSEED=seed)
        subprocess.run([sys.executable, "-c", script], env=env, check=True)

    def test_explicit_comparator_is_not_overridden(self):
        model = _holder(List[Any], ComparableField(comparator=LevenshteinComparator()))
        left, right = model(f=[(1, 2)]), model(f=[(2, 1)])
        assert left.compare_with(right)["overall_score"] > 0.0
        assert left.compare(right) > 0.0

    def test_mixed_tuple_and_plain_model_keeps_class_gate(self):
        from pydantic import BaseModel

        class PlainItem(BaseModel):
            quantity: int
            currency: str

        model = _holder(List[Any], ComparableField())
        gt = model(f=[(1, 2), PlainItem(quantity=2, currency="USD")])
        pred = model(f=[(1, 2), PlainItem(quantity=9, currency="EUR")])
        res = gt.compare_with(pred, include_confusion_matrix=True)
        assert res["overall_score"] == 0.5
        assert res["confusion_matrix"]["overall"]["tp"] == 1
        assert res["confusion_matrix"]["overall"]["fd"] == 1
        assert gt.compare(pred) == 0.5
