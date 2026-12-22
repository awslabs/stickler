"""`clip_under_threshold` on a `List[StructuredModel]` field (#415).

A pair below the element class's `match_threshold` is an FD. With
`clip_under_threshold=True` it contributes 0.0 to the list's score; with
`False` it keeps its partial score. The default is `False`, as on dict and
plain-model fields and lists of them, so a list that does not set the flag
scores as it did before. The list's own counts do not move, and its
`raw_similarity_score` stays unclipped at the list level (#437).
"""

from types import SimpleNamespace
from typing import Annotated, Any, List, Optional, Sequence, Union

import pytest
from pydantic import BaseModel

from stickler import ComparableField, StructuredModel, eval_for, evaluate
from stickler.comparators import ExactComparator, LevenshteinComparator
from stickler.structured_object_evaluator.models.configuration_helper import (
    ConfigurationHelper,
)


class LineItem(StructuredModel):
    match_threshold = 0.8
    sku: str = ComparableField(comparator=ExactComparator())
    amount: float = ComparableField(comparator=ExactComparator())
    qty: int = ComparableField(comparator=ExactComparator())


def _invoice(clip):
    """The repro from the issue, with the vendor and the list set alike."""

    class Invoice(StructuredModel):
        vendor: str = ComparableField(
            comparator=LevenshteinComparator(),
            threshold=0.8,
            clip_under_threshold=clip,
        )
        line_items: List[LineItem] = ComparableField(clip_under_threshold=clip)

    return Invoice


def _repro_pair(cls):
    gt = cls(vendor="Initech", line_items=[LineItem(sku="A-100", amount=40, qty=1)])
    pred = cls(vendor="Initrode", line_items=[LineItem(sku="A-100", amount=45, qty=2)])
    return gt, pred


@pytest.mark.parametrize(
    "clip, vendor, line_items, overall",
    [(True, 0.0, 0.0, 0.0), (False, 0.5, 1 / 3, 0.5 * (0.5 + 1 / 3))],
)
def test_the_issue_repro_honours_the_flag(clip, vendor, line_items, overall):
    gt, pred = _repro_pair(_invoice(clip))
    result = gt.compare_with(pred)

    assert result["field_scores"]["vendor"] == pytest.approx(vendor)
    assert result["field_scores"]["line_items"] == pytest.approx(line_items)
    assert result["overall_score"] == pytest.approx(overall)


class DefaultList(StructuredModel):
    line_items: List[LineItem] = ComparableField()


class BareList(StructuredModel):
    line_items: List[LineItem]


class OptionalList(StructuredModel):
    line_items: Optional[List[LineItem]] = ComparableField(default=None)


class Pep604List(StructuredModel):
    line_items: List[LineItem] | None = ComparableField(default=None)


@pytest.mark.parametrize("cls", [DefaultList, BareList, OptionalList, Pep604List])
def test_a_list_that_does_not_set_the_flag_keeps_partial_credit(cls):
    gt = cls(line_items=[LineItem(sku="A-100", amount=40, qty=1)])
    pred = cls(line_items=[LineItem(sku="A-100", amount=45, qty=2)])

    assert gt.compare_with(pred)["field_scores"]["line_items"] == pytest.approx(1 / 3)
    assert cls._get_comparison_info("line_items").clip_under_threshold is False


class ClipOptional(StructuredModel):
    line_items: Optional[List[LineItem]] = ComparableField(
        default=None, clip_under_threshold=True
    )


def test_an_explicit_true_is_honoured_on_an_optional_list():
    gt = ClipOptional(line_items=[LineItem(sku="A-100", amount=40, qty=1)])
    pred = ClipOptional(line_items=[LineItem(sku="A-100", amount=45, qty=2)])

    assert gt.compare_with(pred)["field_scores"]["line_items"] == 0.0
    assert ClipOptional._get_comparison_info("line_items").clip_under_threshold


class Row(StructuredModel):
    """Seven exact fields, so one wrong field scores 6/7, above 0.8 (a TP)."""

    match_threshold = 0.8
    a: str = ComparableField(comparator=ExactComparator())
    b: str = ComparableField(comparator=ExactComparator())
    c: str = ComparableField(comparator=ExactComparator())
    d: str = ComparableField(comparator=ExactComparator())
    e: str = ComparableField(comparator=ExactComparator())
    f: str = ComparableField(comparator=ExactComparator())
    g: str = ComparableField(comparator=ExactComparator())


def _row(**changes):
    values = dict(a="a", b="b", c="c", d="d", e="e", f="f", g="g")
    values.update(changes)
    return Row(**values)


class Rows(StructuredModel):
    rows: List[Row] = ComparableField(clip_under_threshold=True)


class RowsKeep(StructuredModel):
    rows: List[Row] = ComparableField(clip_under_threshold=False)


def _node(gt, pred):
    result = gt.compare_with(pred, include_confusion_matrix=True)
    return result, result["confusion_matrix"]["fields"]["rows"]


def test_clipping_zeroes_only_the_rejected_pair():
    """One TP at 6/7 and one FD at 4/7 (below 0.8): only the FD is zeroed."""
    gt_rows = [_row(), _row(a="x1")]
    pred_rows = [_row(g="z"), _row(a="y1", b="q", c="q")]

    clipped, clipped_node = _node(Rows(rows=gt_rows), Rows(rows=pred_rows))
    kept, kept_node = _node(RowsKeep(rows=gt_rows), RowsKeep(rows=pred_rows))

    assert kept["field_scores"]["rows"] == pytest.approx((6 / 7 + 4 / 7) / 2)
    assert clipped["field_scores"]["rows"] == pytest.approx((6 / 7 + 0.0) / 2)
    # Counts are settled before the score and do not depend on the flag.
    for node in (clipped_node, kept_node):
        assert node["overall"]["tp"] == 1
        assert node["overall"]["fd"] == 1


def test_a_matched_pair_keeps_its_score_with_clipping_on():
    clipped, _ = _node(Rows(rows=[_row()]), Rows(rows=[_row(g="z")]))

    assert clipped["field_scores"]["rows"] == pytest.approx(6 / 7)


def test_coverage_scaling_still_applies_when_clipping():
    """An unmatched GT row still counts in `max(n_gt, n_pred)`."""
    gt = Rows(
        rows=[_row(), _row(a="x1", b="x2", c="x3", d="x4", e="x5", f="x6", g="x7")]
    )
    pred = Rows(rows=[_row(g="z")])

    score = gt.compare_with(pred)["field_scores"]["rows"]

    assert score == pytest.approx((6 / 7) / 2)


def test_raw_similarity_stays_unclipped_at_the_list_level():
    gt_rows = [_row(a="x1")]
    pred_rows = [_row(a="y1", b="q", c="q")]

    _, clipped_node = _node(Rows(rows=gt_rows), Rows(rows=pred_rows))
    _, kept_node = _node(RowsKeep(rows=gt_rows), RowsKeep(rows=pred_rows))

    assert clipped_node["threshold_applied_score"] == 0.0
    assert clipped_node["raw_similarity_score"] == pytest.approx(4 / 7)
    assert kept_node["raw_similarity_score"] == pytest.approx(4 / 7)


def _schema(clip=None):
    items = {
        "type": "object",
        "x-aws-stickler-match-threshold": 0.8,
        "properties": {
            "sku": {"type": "string", "x-aws-stickler-comparator": "ExactComparator"},
            "amount": {
                "type": "number",
                "x-aws-stickler-comparator": "ExactComparator",
            },
            "qty": {"type": "integer", "x-aws-stickler-comparator": "ExactComparator"},
        },
    }
    line_items = {"type": "array", "items": items}
    if clip is not None:
        line_items["x-aws-stickler-clip-under-threshold"] = clip
    return {
        "type": "object",
        "title": "Inv",
        "properties": {"line_items": line_items},
    }


_ITEMS_GT = {"line_items": [{"sku": "A-100", "amount": 40, "qty": 1}]}
_ITEMS_PRED = {"line_items": [{"sku": "A-100", "amount": 45, "qty": 2}]}


@pytest.mark.parametrize("clip, expected", [(None, 1 / 3), (False, 1 / 3), (True, 0.0)])
def test_json_schema_array_of_objects(clip, expected):
    model = StructuredModel.from_json_schema(_schema(clip))
    score = model(**_ITEMS_GT).compare_with(model(**_ITEMS_PRED))["field_scores"]

    assert score["line_items"] == pytest.approx(expected)


@pytest.mark.parametrize("cls, expected", [(DefaultList, 1 / 3), (ClipOptional, 0.0)])
def test_a_schema_round_trip_keeps_the_score(cls, expected):
    rebuilt = StructuredModel.from_json_schema(cls.to_json_schema())
    gt = rebuilt(line_items=[{"sku": "A-100", "amount": 40, "qty": 1}])
    pred = rebuilt(line_items=[{"sku": "A-100", "amount": 45, "qty": 2}])

    assert gt.compare_with(pred)["field_scores"]["line_items"] == pytest.approx(
        expected
    )


@pytest.mark.parametrize("cls, expected", [(DefaultList, False), (ClipOptional, True)])
def test_the_exported_clip_is_the_resolved_clip(cls, expected):
    prop = cls.to_json_schema()["properties"]["line_items"]

    assert prop["x-aws-stickler-clip-under-threshold"] is expected


def test_a_shared_comparable_field_is_not_rewritten_for_its_sibling():
    """Amending the list field's clip must copy, not mutate, a shared field."""
    shared = ComparableField(weight=2.0)

    class Scalar(StructuredModel):
        name: str = shared

    class Listed(StructuredModel):
        line_items: List[LineItem] = shared

    assert Scalar._get_comparison_info("name").clip_under_threshold is True
    assert Listed._get_comparison_info("line_items").clip_under_threshold is False


class PlainItem(BaseModel):
    sku: str
    amount: float
    qty: int


class PlainInvoice(BaseModel):
    line_items: List[PlainItem]


def test_zero_config_evaluate_is_unchanged():
    gt = PlainInvoice(line_items=[PlainItem(sku="A-100", amount=40, qty=1)])
    pred = PlainInvoice(line_items=[PlainItem(sku="A-100", amount=45, qty=2)])
    before = evaluate(gt, pred)

    assert before.field_scores["line_items"] > 0.0


def test_object_grade_helper_is_unchanged_for_a_model_list():
    """`List[StructuredModel]` is not object-grade: no comparator is substituted."""
    info = DefaultList.model_fields["line_items"]

    assert not ConfigurationHelper.is_object_grade_annotation(info)


class OtherItem(StructuredModel):
    match_threshold = 0.8
    sku: str = ComparableField(comparator=ExactComparator())
    amount: float = ComparableField(comparator=ExactComparator())
    qty: int = ComparableField(comparator=ExactComparator())


class UnionList(StructuredModel):
    line_items: List[Union[LineItem, OtherItem]] = ComparableField()


class UnionListClip(StructuredModel):
    line_items: List[Union[LineItem, OtherItem]] = ComparableField(
        clip_under_threshold=True
    )


class OptionalElementList(StructuredModel):
    line_items: List[Optional[LineItem]] = ComparableField()


class AnyList(StructuredModel):
    line_items: List[Any] = ComparableField()


class AnyListClip(StructuredModel):
    line_items: List[Any] = ComparableField(clip_under_threshold=True)


class SequenceList(StructuredModel):
    line_items: Sequence[LineItem] = ComparableField()


class AnnotatedElementList(StructuredModel):
    line_items: List[Annotated[LineItem, "m"]] = ComparableField()


class OptionalAnnotatedElementList(StructuredModel):
    line_items: List[Optional[Annotated[LineItem, "m"]]] = ComparableField()


class AnnotatedElementOptionalList(StructuredModel):
    line_items: Optional[List[Annotated[LineItem, "m"]]] = ComparableField(default=None)


ANNOTATED_SPELLINGS = [
    AnnotatedElementList,
    OptionalAnnotatedElementList,
    AnnotatedElementOptionalList,
]


@pytest.mark.parametrize(
    "cls, expected",
    [
        (UnionList, 1 / 3),
        (OptionalElementList, 1 / 3),
        (AnyList, 1 / 3),
        (SequenceList, 1 / 3),
        (AnnotatedElementList, 1 / 3),
        (OptionalAnnotatedElementList, 1 / 3),
        (AnnotatedElementOptionalList, 1 / 3),
        (UnionListClip, 0.0),
        (AnyListClip, 0.0),
    ],
)
def test_every_spelling_of_a_list_of_models(cls, expected):
    """Unset keeps partial credit; an explicit True zeroes the FD pair."""
    gt = cls(line_items=[LineItem(sku="A-100", amount=40, qty=1)])
    pred = cls(line_items=[LineItem(sku="A-100", amount=45, qty=2)])

    score = gt.compare_with(pred)["field_scores"]["line_items"]

    assert score == pytest.approx(expected)


@pytest.mark.parametrize("cls", [OptionalElementList, *ANNOTATED_SPELLINGS])
def test_an_optional_element_reports_the_default_it_scores_with(cls):
    assert cls._get_comparison_info("line_items").clip_under_threshold is False


@pytest.mark.parametrize("cls", ANNOTATED_SPELLINGS)
def test_an_annotated_element_exports_and_round_trips_its_default(cls):
    """Export strips `Annotated` from the element, so the clip default must
    recognise it too, or the exported `true` turns clipping on."""
    schema = cls.to_json_schema()
    config = cls.to_stickler_config()

    assert (
        schema["properties"]["line_items"]["x-aws-stickler-clip-under-threshold"]
        is False
    )
    assert config["fields"]["line_items"]["clip_under_threshold"] is False
    assert _imported_scores(schema, config) == pytest.approx([1 / 3, 1 / 3])


def test_a_model_config_list_honours_an_explicit_clip():
    config = {
        "model_name": "Inv",
        "fields": {
            "line_items": {
                "type": "list_structured_model",
                "clip_under_threshold": True,
                "fields": {
                    "sku": {"type": "str", "comparator": "ExactComparator"},
                    "amount": {"type": "float", "comparator": "ExactComparator"},
                    "qty": {"type": "int", "comparator": "ExactComparator"},
                },
                "match_threshold": 0.8,
            }
        },
    }
    model = StructuredModel.model_from_json(config)
    score = model(**_ITEMS_GT).compare_with(model(**_ITEMS_PRED))["field_scores"]

    assert score["line_items"] == 0.0
    config["fields"]["line_items"].pop("clip_under_threshold")
    model = StructuredModel.model_from_json(config)
    score = model(**_ITEMS_GT).compare_with(model(**_ITEMS_PRED))["field_scores"]

    assert score["line_items"] == pytest.approx(1 / 3)


class LateHolder(StructuredModel):
    line_items: List["LateItem"] = ComparableField()


class LateItem(StructuredModel):
    match_threshold = 0.8
    sku: str = ComparableField(comparator=ExactComparator())
    amount: float = ComparableField(comparator=ExactComparator())
    qty: int = ComparableField(comparator=ExactComparator())


LateHolder.model_rebuild()


def test_a_forward_referenced_list_reports_the_default_it_scores_with():
    """The element class is not defined yet when the holder is, so the
    class-definition amendment cannot see the list; the read path must."""
    gt = LateHolder(line_items=[LateItem(sku="A-100", amount=40, qty=1)])
    pred = LateHolder(line_items=[LateItem(sku="A-100", amount=45, qty=2)])

    assert LateHolder._get_comparison_info("line_items").clip_under_threshold is False
    explained = eval_for(LateHolder).explain()["line_items"]["clip_under_threshold"]
    assert explained is False
    assert gt.compare_with(pred)["field_scores"]["line_items"] == pytest.approx(1 / 3)


def test_a_forward_referenced_list_exports_and_round_trips_its_default():
    """The raw attribute could not be amended at class definition, so export
    must write the resolved clip, or a round trip turns clipping on."""
    schema = LateHolder.to_json_schema()
    config = LateHolder.to_stickler_config()

    assert (
        schema["properties"]["line_items"]["x-aws-stickler-clip-under-threshold"]
        is False
    )
    assert config["fields"]["line_items"]["clip_under_threshold"] is False
    assert _imported_scores(schema, config) == pytest.approx([1 / 3, 1 / 3])


def test_an_unresolved_forward_reference_is_not_cached_as_not_a_list():
    """Reading the field before the element class exists must not pin the
    answer: once the class is rebuilt the same field reads as a list of
    models, and repeat reads stay stable."""
    ns = {}
    exec(  # nosec B102: fixed source that defines test classes in a local namespace
        "from typing import List\n"
        "from stickler import ComparableField, StructuredModel\n"
        "class EarlyHolder(StructuredModel):\n"
        "    items: List['EarlyItem'] = ComparableField(clip_under_threshold=True)\n",
        ns,
    )
    holder = ns["EarlyHolder"]
    field_info = holder.model_fields["items"]
    read = ConfigurationHelper._model_list_clip_cached

    assert read(holder, "items", field_info) is None
    assert "_stickler_model_list_clip_cache" not in holder.__dict__

    exec(  # nosec B102: fixed source that defines test classes in a local namespace
        "class EarlyItem(StructuredModel):\n    sku: str = ComparableField()\n",
        ns,
    )
    holder.model_rebuild(_types_namespace=ns)
    field_info = holder.model_fields["items"]

    assert read(holder, "items", field_info) is True

    # A completed class answers repeat reads from its cache, not the annotation.
    calls = []
    original = ConfigurationHelper.model_list_clip
    ConfigurationHelper.model_list_clip = staticmethod(
        lambda info: calls.append(info) or original(info)
    )
    try:
        assert read(holder, "items", field_info) is True
        assert calls == []

        # An entry remembers what it was computed from; a different
        # ``json_schema_extra`` or a different annotation misses.
        other = SimpleNamespace(
            annotation=field_info.annotation, json_schema_extra=None
        )
        assert read(holder, "items", other) is False
        assert len(calls) == 1
        other = SimpleNamespace(annotation=int, json_schema_extra=None)
        assert read(holder, "items", other) is None
        assert len(calls) == 2
    finally:
        ConfigurationHelper.model_list_clip = staticmethod(original)


def _exported_by_1_0_x():
    """What 1.0.x wrote for `DefaultList`: `true` on an array of models that
    never set the flag (measured on v1.0.2)."""
    schema = DefaultList.to_json_schema()
    schema["properties"]["line_items"]["x-aws-stickler-clip-under-threshold"] = True
    config = DefaultList.to_stickler_config()
    config["fields"]["line_items"]["clip_under_threshold"] = True
    return schema, config


def _imported_scores(schema, config):
    scores = []
    for model in (
        StructuredModel.from_json_schema(schema),
        StructuredModel.model_from_json(config),
    ):
        gt, pred = model(**_ITEMS_GT), model(**_ITEMS_PRED)
        scores.append(gt.compare_with(pred)["field_scores"]["line_items"])
    return scores


def test_a_1_0_x_export_now_clips():
    """1.0.x exported `true` for an unset list, and that `true` now takes effect."""
    schema, config = _exported_by_1_0_x()

    assert _imported_scores(schema, config) == [0.0, 0.0]


def test_a_1_0_x_export_with_the_key_removed_keeps_its_1_0_x_score():
    schema, config = _exported_by_1_0_x()
    del schema["properties"]["line_items"]["x-aws-stickler-clip-under-threshold"]
    del config["fields"]["line_items"]["clip_under_threshold"]

    assert _imported_scores(schema, config) == pytest.approx([1 / 3, 1 / 3])


def test_a_1_0_x_export_with_false_keeps_its_1_0_x_score():
    schema, config = _exported_by_1_0_x()
    schema["properties"]["line_items"]["x-aws-stickler-clip-under-threshold"] = False
    config["fields"]["line_items"]["clip_under_threshold"] = False

    assert _imported_scores(schema, config) == pytest.approx([1 / 3, 1 / 3])


@pytest.mark.parametrize("cls", [UnionList, SequenceList])
def test_explain_matches_the_score_for_an_unrecognised_list_of_models(cls):
    """``List[Union[A, B]]`` and ``Sequence[A]`` score with an unset clip off. ``explain()`` reports that same value (#691)."""
    gt = cls(line_items=[LineItem(sku="A-100", amount=40, qty=1)])
    pred = cls(line_items=[LineItem(sku="A-100", amount=45, qty=2)])

    assert eval_for(cls).explain()["line_items"]["clip_under_threshold"] is False
    assert cls._get_comparison_info("line_items").clip_under_threshold is False
    assert gt.compare_with(pred)["field_scores"]["line_items"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("cls", [SequenceList])
def test_an_unrecognised_list_exports_the_clip_it_scores_with(cls):
    """``Sequence[A]`` is not written as a list of models, but the clip key
    it already exports is the resolved one."""
    schema = cls.to_json_schema()
    config = cls.to_stickler_config()

    assert (
        schema["properties"]["line_items"]["x-aws-stickler-clip-under-threshold"]
        is False
    )
    assert config["fields"]["line_items"]["clip_under_threshold"] is False


class AnyValues(StructuredModel):
    tags: List[Any] = ComparableField(comparator=LevenshteinComparator(), threshold=0.9)


class SequenceAnyValues(StructuredModel):
    line_items: Sequence[Any] = ComparableField()


def test_a_list_of_any_scores_its_primitives_as_before():
    """``List[Any]`` can hold primitives, so its default clip stays on: the
    near-miss ``invoce`` is zeroed below the 0.9 bar and the list scores 0.5,
    as it did before #691."""
    gt = AnyValues(tags=["invoice", "receipt"])
    pred = AnyValues(tags=["invoce", "receipt"])

    assert gt.compare_with(pred)["overall_score"] == pytest.approx(0.5)


@pytest.mark.parametrize("cls", [AnyList, SequenceAnyValues])
def test_explain_cannot_tell_what_an_any_list_holds(cls):
    """Known gap: the annotation does not say whether ``List[Any]`` or
    ``Sequence[Any]`` holds models, so ``explain()`` keeps reporting the raw
    default (``True``) for it."""
    assert eval_for(cls).explain()["line_items"]["clip_under_threshold"] is True


class Person(StructuredModel):
    match_threshold = 0.8
    name: str = ComparableField(comparator=LevenshteinComparator(), threshold=0.95)
    id: str = ComparableField(comparator=ExactComparator())


class People(StructuredModel):
    people: List[Person] = ComparableField(clip_under_threshold=True)


def test_a_matched_pair_keeps_a_score_below_the_match_threshold():
    """Zeroing follows the pairing verdict, not the item's own score.

    "Jonathan"/"1" against "Jonathon"/"1" pairs at 0.9375 (a TP at 0.8), but
    the item's own `compare_with` clips `name` (0.875 < 0.95) and scores 0.5.
    With clipping on, the TP keeps that 0.5 rather than being zeroed.
    """
    gt = People(people=[Person(name="Jonathan", id="1"), Person(name="Ann", id="2")])
    pred = People(people=[Person(name="Jonathon", id="1"), Person(name="Zed", id="9")])
    result = gt.compare_with(pred, include_confusion_matrix=True)
    node = result["confusion_matrix"]["fields"]["people"]

    assert result["field_scores"]["people"] == pytest.approx(0.25)
    assert node["overall"]["tp"] == 1
    assert node["overall"]["fd"] == 1


class EarlyHolder(StructuredModel):
    line_items: List["EarlyItem"] = ComparableField()


# Read before `EarlyItem` exists, so the per-class cache first sees the
# unresolved annotation. It must not keep that answer once pydantic resolves it.
_READ_BEFORE_RESOLUTION = EarlyHolder._get_comparison_info("line_items")


class EarlyItem(StructuredModel):
    match_threshold = 0.8
    sku: str = ComparableField(comparator=ExactComparator())
    amount: float = ComparableField(comparator=ExactComparator())
    qty: int = ComparableField(comparator=ExactComparator())


def test_a_read_before_the_element_is_defined_does_not_stick():
    """Instantiating resolves the forward reference implicitly; the setting,
    the export and both round trips then follow the resolved annotation."""
    gt = EarlyHolder(line_items=[{"sku": "A-100", "amount": 40, "qty": 1}])
    pred = EarlyHolder(line_items=[{"sku": "A-100", "amount": 45, "qty": 2}])
    schema = EarlyHolder.to_json_schema()
    config = EarlyHolder.to_stickler_config()

    assert _READ_BEFORE_RESOLUTION.clip_under_threshold is True
    assert EarlyHolder._get_comparison_info("line_items").clip_under_threshold is False
    assert gt.compare_with(pred)["field_scores"]["line_items"] == pytest.approx(1 / 3)
    assert (
        schema["properties"]["line_items"]["x-aws-stickler-clip-under-threshold"]
        is False
    )
    assert config["fields"]["line_items"]["clip_under_threshold"] is False
    assert _imported_scores(schema, config) == pytest.approx([1 / 3, 1 / 3])


class BareOptionalElement(StructuredModel):
    line_items: List[Optional[LineItem]]


class BareAnnotatedElement(StructuredModel):
    line_items: List[Annotated[LineItem, "m"]]


class BareOptionalList(StructuredModel):
    line_items: Optional[List[LineItem]] = None


@pytest.mark.parametrize(
    "cls, reported",
    [
        (BareList, False),
        (BareOptionalList, False),
        # A bare `List[Optional[A]]` or `List[Annotated[A, ...]]` used to reach
        # the primitive fallback and report the global default. It scores with
        # the clip off, and the report now says so (#691).
        (BareOptionalElement, False),
        (BareAnnotatedElement, False),
    ],
)
def test_bare_list_of_models_spellings(cls, reported):
    gt = cls(line_items=[LineItem(sku="A-100", amount=40, qty=1)])
    pred = cls(line_items=[LineItem(sku="A-100", amount=45, qty=2)])

    assert eval_for(cls).explain()["line_items"]["clip_under_threshold"] is reported
    assert cls._get_comparison_info("line_items").clip_under_threshold is reported
    assert gt.compare_with(pred)["field_scores"]["line_items"] == pytest.approx(1 / 3)


class BareAddress(StructuredModel):
    a: str = ComparableField(comparator=ExactComparator())
    b: str = ComparableField(comparator=ExactComparator())


class BareNested(StructuredModel):
    addr: BareAddress


def test_a_bare_single_nested_model_still_clips():
    """Only a list of models takes the off default; a single nested model
    keeps clipping on, as on 1.0.x."""
    gt = BareNested(addr=BareAddress(a="1", b="2"))
    pred = BareNested(addr=BareAddress(a="1", b="x"))

    assert BareNested._get_comparison_info("addr").clip_under_threshold is True
    assert gt.compare_with(pred)["field_scores"]["addr"] == 0.0


class SubHolder(StructuredModel):
    sub: Optional["LateSub"] = ComparableField(default=None)


class LateSub(StructuredModel):
    a: str = ComparableField(comparator=ExactComparator())
    b: str = ComparableField(comparator=ExactComparator())


SubHolder.model_rebuild()


def test_settling_leaves_a_forward_referenced_single_model_alone():
    """A forward-referenced single model is not a list, so reading its clip
    must not give it the list default."""
    gt = SubHolder(sub=LateSub(a="1", b="2"))
    pred = SubHolder(sub=LateSub(a="1", b="x"))
    score = gt.compare_with(pred)["field_scores"]["sub"]

    assert SubHolder._get_comparison_info("sub").clip_under_threshold is True
    assert score == pytest.approx(0.5)


def test_a_bare_list_of_models_exports_no_clip():
    """The export writes the resolved clip only where it already wrote one."""
    schema = BareList.to_json_schema()["properties"]["line_items"]
    config = BareList.to_stickler_config()["fields"]["line_items"]

    assert "x-aws-stickler-clip-under-threshold" not in schema
    assert "clip_under_threshold" not in config


def test_the_deferred_clip_registry_is_gone():
    """No per-class clip registry, lock, fork hook or finalizer (#691)."""
    from stickler.structured_object_evaluator.models import (
        configuration_helper as helper,
    )

    removed = (
        "_DEFERRED_CLIP_CLASSES",
        "_DEFERRED_CLIP_LOCK",
        "_DEFERRED_CLIP_SEEN",
        "note_deferred_clip_fields",
        "_settle_deferred_clip_fields",
        "_reset_deferred_clip_lock_after_fork",
        "_on_deferred_class_collected",
        "_refresh_deferred_clip_flag",
    )
    for name in removed:
        assert not hasattr(helper, name), name
    assert not hasattr(StructuredModel, "_stickler_deferred_clip_fields")
