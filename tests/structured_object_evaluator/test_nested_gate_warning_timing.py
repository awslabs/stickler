"""The class gate on a nested field warns only about pairs the matcher kept.

`compare()` is the cost function for a list of `StructuredModel` rows. The
Hungarian matcher scores every cell and keeps one per row, so a gate that warned
while the cost matrix was being filled reported mismatches for discarded pairs.
`warn_once` then spent its one message per field on that, and the genuine
mismatch that followed said nothing (#336). The element gate had the same defect
and was fixed in #319; see `TestTheGateDoesNotWarnAboutDiscardedPairs`.
"""

import warnings
from typing import Any, List, Optional, Union

import pytest
from pydantic import BaseModel

from stickler.algorithms.hungarian import HungarianMatcher
from stickler.comparators import StructuredModelComparator
from stickler.comparators.anls import ANLSStarComparator
from stickler.structured_object_evaluator.models.comparable_field import (
    ComparableField,
)
from stickler.structured_object_evaluator.models.hungarian_helper import (
    HungarianHelper,
)
from stickler.structured_object_evaluator.models.structured_model import (
    StructuredModel,
)
from stickler.utils import pair_warnings
from stickler.utils.pair_warnings import hold_pair_warnings, warn_if_kept


class Cat(BaseModel):
    name: Optional[str] = None


class Dog(BaseModel):
    name: Optional[str] = None


class Holder(StructuredModel):
    pet: Optional[Union[Cat, Dog]] = ComparableField(
        comparator=ANLSStarComparator(), default=None
    )


class Doc(StructuredModel):
    rows: Optional[List[Holder]] = None


class Labelled(StructuredModel):
    label: Optional[str] = None
    pet: Optional[Union[Cat, Dog]] = ComparableField(
        comparator=ANLSStarComparator(), default=None
    )


class LabelledDoc(StructuredModel):
    rows: Optional[List[Labelled]] = None


class Row(StructuredModel):
    holder: Optional[Holder] = None


class Deep(StructuredModel):
    rows: Optional[List[Row]] = None


class Loose(StructuredModel):
    rows: Any = ComparableField(comparator=StructuredModelComparator())


class Tagged(StructuredModel):
    meta: Any = None
    key: Optional[str] = None


class TaggedDoc(StructuredModel):
    rows: Optional[List[Tagged]] = None


def _mismatch_warnings(caught):
    return [w for w in caught if "Different classes are scored" in str(w.message)]


def _mapping_warnings(caught):
    return [w for w in caught if "holds a mapping" in str(w.message)]


def _rows():
    return [Holder(pet=Cat(name="a")), Holder(pet=Dog(name="b"))]


def _only_kept_pairs_cross_classes():
    """Rows the matcher pairs by ``label``, where only the kept pairs cross classes.

    The kept pairs are (0, 0) and (1, 1), both Cat-vs-Dog. Every discarded cell
    is Cat-vs-Cat or Dog-vs-Dog, so a class-mismatch warning can only come from
    a kept pair. A fixture with a Cat-vs-Dog discarded cell passes on that
    cell's warning even if the kept pair never warns.
    """
    gt = [
        Labelled(label="xavier", pet=Cat(name="a")),
        Labelled(label="yolanda", pet=Dog(name="b")),
    ]
    pred = [
        Labelled(label="xavier", pet=Dog(name="a")),
        Labelled(label="yolanda", pet=Cat(name="b")),
    ]
    discarded = [(0, 1), (1, 0)]
    assert all(type(gt[i].pet) is type(pred[j].pet) for i, j in discarded)
    return gt, pred


@pytest.fixture(autouse=True)
def _pair_warnings_are_not_held_around_each_test():
    assert pair_warnings._HELD.get() is None
    yield
    assert pair_warnings._HELD.get() is None


class TestADiscardedCellDoesNotWarn:
    def test_an_all_correct_list_does_not_report_a_mismatch(self):
        """The measurement in #336: tp=2, fd=0, and it warned anyway."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = Doc(rows=_rows()).compare_with(
                Doc(rows=_rows()), include_confusion_matrix=True
            )
        node = result["confusion_matrix"]["fields"]["rows"]["overall"]
        assert (node["tp"], node["fd"]) == (2, 0)
        assert result["field_scores"]["rows"] == pytest.approx(1.0)
        assert not _mismatch_warnings(caught)

    def test_compare_does_not_report_one_either(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            score = Doc(rows=_rows()).compare(Doc(rows=_rows()))
        assert score == pytest.approx(1.0)
        assert not _mismatch_warnings(caught)

    def test_a_nested_row_one_level_deeper_does_not_either(self):
        """`compare()` reaches a nested model through `compare_with`, inside the matrix."""

        def deep():
            return Deep(rows=[Row(holder=h) for h in _rows()])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = deep().compare_with(deep())
        assert result["field_scores"]["rows"] == pytest.approx(1.0)
        assert not _mismatch_warnings(caught)

    def test_an_any_list_that_starts_with_a_scalar_does_not_either(self):
        """The matcher's own scores are the result here; nothing scores again."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = Loose(rows=["s", *_rows()]).compare_with(
                Loose(rows=["s", *_rows()])
            )
            assert result["overall_score"] == pytest.approx(1.0)
            assert not _mismatch_warnings(caught)
            # The field's one message is still there for the real mismatch.
            Loose(rows=["s", Holder(pet=Cat(name="x"))]).compare_with(
                Loose(rows=["s", Holder(pet=Dog(name="x"))])
            )
        assert len(_mismatch_warnings(caught)) == 1

    @pytest.mark.parametrize("method", ["match", "calculate_metrics"])
    def test_a_bare_matcher_does_not_either(self, method):
        matcher = HungarianMatcher(StructuredModelComparator())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            getattr(matcher, method)(_rows(), _rows())
        assert not _mismatch_warnings(caught)

    def test_a_pair_that_may_never_be_matched_does_not_either(self):
        matcher = HungarianMatcher(
            StructuredModelComparator(), is_pair_excluded=lambda a, b: True
        )
        gt, pred = [Holder(pet=Cat(name="a"))], [Holder(pet=Dog(name="a"))]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert matcher.calculate_metrics(gt, pred)["matched_pairs"] == []
        assert not _mismatch_warnings(caught)


class TestASelectedMismatchStillWarns:
    def test_the_probe_does_not_spend_the_one_warning_the_field_gets(self):
        """The sequence from #336: a clean list, then the real Cat-vs-Dog pair.

        Only the second call is recorded. The defect was that the first call
        spent the warning, so the second had none left to give.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            Doc(rows=_rows()).compare_with(Doc(rows=_rows()))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = Doc(rows=[Holder(pet=Cat(name="x"))]).compare_with(
                Doc(rows=[Holder(pet=Dog(name="x"))]), include_confusion_matrix=True
            )
        node = result["confusion_matrix"]["fields"]["rows"]["overall"]
        assert (node["tp"], node["fd"]) == (0, 1)
        assert _mismatch_warnings(caught)

    def test_a_mismatch_selected_from_a_full_matrix_warns(self):
        """Two rows go through the matrix rather than the one-pair fast path."""
        gt, pred = _only_kept_pairs_cross_classes()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = LabelledDoc(rows=gt).compare_with(LabelledDoc(rows=pred))
        assert result["field_scores"]["rows"] == pytest.approx(0.5)
        assert len(_mismatch_warnings(caught)) == 1

    def test_compare_warns_for_it_too(self):
        gt, pred = _only_kept_pairs_cross_classes()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            score = LabelledDoc(rows=gt).compare(LabelledDoc(rows=pred))
        assert score == pytest.approx(0.5)
        assert len(_mismatch_warnings(caught)) == 1


class TestAPairNothingScoresAgainStillWarns:
    """The matcher warns for the pairs it keeps, whoever calls it.

    A bare matcher, an `Any` field's list and a direct `HungarianHelper` call
    return the cell scores as the result, so nothing else would warn.
    """

    @pytest.mark.parametrize("rows", [1, 2])
    def test_a_direct_helper_call_warns_for_the_pair_it_keeps(self, rows):
        gt, pred = _only_kept_pairs_cross_classes()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            HungarianHelper().get_complete_matching_info(gt[:rows], pred[:rows])
        assert len(_mismatch_warnings(caught)) == 1

    def test_a_bare_matcher_warns_for_the_pair_it_keeps(self):
        gt, pred = _only_kept_pairs_cross_classes()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            metrics = HungarianMatcher(StructuredModelComparator()).calculate_metrics(
                gt, pred
            )
        assert [(i, j) for i, j, _ in metrics["matched_pairs"]] == [(0, 0), (1, 1)]
        assert [s for _, _, s in metrics["matched_pairs"]] == pytest.approx([0.5, 0.5])
        assert len(_mismatch_warnings(caught)) == 1

    def test_an_any_field_with_a_structured_comparator_warns(self):
        """The list starts with a scalar, so it is not matched by `HungarianHelper`."""
        gt, pred = _only_kept_pairs_cross_classes()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = Loose(rows=["s", *gt]).compare_with(Loose(rows=["s", *pred]))
        assert result["field_scores"]["rows"] == pytest.approx(2 / 3)
        assert len(_mismatch_warnings(caught)) == 1

    def test_a_mapping_the_comparator_cannot_score_still_warns(self):
        """Deferring the mapping warning to the kept pairs did not silence it.

        This guards against over-silencing only. It does not reproduce #336: the
        mapping warning is keyed per field, and every cell here holds a mapping,
        so a discarded cell and a kept pair spend the same message. It passes
        with or without the deferral, and fails only if nothing warns.
        """

        def doc():
            return TaggedDoc(
                rows=[Tagged(meta={"a": 1}, key="x"), Tagged(meta={"b": 2}, key="y")]
            )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            doc().compare_with(doc())
        assert len(_mapping_warnings(caught)) == 1


class TestHoldingIsScoped:
    @pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
    def test_it_ends_when_a_cell_raises(self, error):
        def scorer(a, b):
            raise error("boom")

        with pytest.raises(error):
            HungarianMatcher(scorer).match(["a", "b"], ["a", "b"])
        assert pair_warnings._HELD.get() is None

    def test_a_matcher_inside_a_matcher_leaves_the_decision_to_the_outer_one(self):
        """The inner list's kept pair belongs to an outer cell that may be discarded."""
        said = []

        def inner(a, b):
            warn_if_kept(lambda: said.append((a, b)))
            return float(a == b)

        def outer(a, b):
            pairs = HungarianMatcher(inner).calculate_metrics(a, b)["matched_pairs"]
            return pairs[0][2]

        HungarianMatcher(outer, normalize_values=False).match(
            [["a"], ["b"]], [["b"], ["a"]]
        )
        assert sorted(said) == [("a", "a"), ("b", "b")]

    def test_a_warning_outside_any_matcher_is_given_at_once(self):
        said = []
        warn_if_kept(lambda: said.append(1))
        assert said == [1]

    def test_an_interrupt_raised_by_the_set_itself_is_restored(self, monkeypatch):
        """A pending signal is raised when ``ContextVar.set`` returns, after the
        value has changed but before a token could be stored."""
        real = pair_warnings._HELD

        class InterruptedOnSet:
            get = staticmethod(real.get)

            @staticmethod
            def set(value):
                real.set(value)
                if value is not None:
                    raise KeyboardInterrupt

        monkeypatch.setattr(pair_warnings, "_HELD", InterruptedOnSet)
        with pytest.raises(KeyboardInterrupt):
            with hold_pair_warnings():
                pass
        assert real.get() is None
