"""No field is reported as matched when ``evaluate()`` never read it.

``serialize_by_alias`` renames the keys of ``model_dump()`` and ``exclude``
drops them. A field the eval model declares but cannot read is blank on both
sides, and blank against blank is a perfect match.
"""

from typing import Any, Dict, List, Optional, Union

import pytest
from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator
from pydantic.alias_generators import to_camel

import stickler
from stickler import ComparableField, StructuredModel

CAMEL = ConfigDict(
    alias_generator=to_camel, populate_by_name=True, serialize_by_alias=True
)


class AliasedRequired(BaseModel):
    model_config = CAMEL
    invoice_id: str


class AliasedOptional(BaseModel):
    model_config = CAMEL
    invoice_id: Optional[str] = None
    vendor_name: Optional[str] = None


class AliasedLine(BaseModel):
    model_config = CAMEL
    sku_code: Optional[str] = None


class AliasedLines(BaseModel):
    lines: List[AliasedLine] = []


class TestSerializeByAlias:
    def test_a_required_field_is_read(self):
        same = AliasedRequired(invoice_id="A")
        assert stickler.evaluate(same, same).overall_score == 1.0
        wrong = AliasedRequired(invoice_id="ZZZ")
        assert stickler.evaluate(same, wrong).overall_score == 0.0

    def test_a_wrong_optional_value_scores_zero(self):
        result = stickler.evaluate(
            AliasedOptional(invoice_id="A"), AliasedOptional(invoice_id="ZZZ")
        )
        assert result.field_scores == {"invoice_id": 0.0, "vendor_name": 1.0}

    def test_an_aliased_list_element_is_read(self):
        gt = AliasedLines(lines=[AliasedLine(sku_code="A")])
        pred = AliasedLines(lines=[AliasedLine(sku_code="ZZZ")])
        assert stickler.evaluate(gt, pred).overall_score == 0.0
        assert stickler.evaluate(gt, gt).overall_score == 1.0

    @pytest.mark.parametrize("serialize_by_alias", [True, False])
    @pytest.mark.parametrize("populate_by_name", [True, False])
    def test_an_aliased_structured_model_is_read(
        self, serialize_by_alias, populate_by_name
    ):
        class Configured(StructuredModel):
            model_config = ConfigDict(
                alias_generator=to_camel,
                populate_by_name=populate_by_name,
                serialize_by_alias=serialize_by_alias,
            )
            invoice_id: Optional[str] = ComparableField(default=None)

        class Holder(BaseModel):
            doc: Optional[Configured] = None
            docs: List[Configured] = []

        gt, wrong = (Configured(**{"invoiceId": v}) for v in ("A", "ZZZ"))
        assert stickler.evaluate(gt, gt).overall_score == 1.0
        assert stickler.evaluate(gt, wrong).overall_score == 0.0
        gt, wrong = Holder(doc=gt, docs=[gt]), Holder(doc=wrong, docs=[wrong])
        assert stickler.evaluate(gt, gt).overall_score == 1.0
        assert stickler.evaluate(gt, wrong).overall_score == 0.0

    def test_a_serialization_alias_is_not_followed(self):
        class Code(StructuredModel):
            model_config = ConfigDict(serialize_by_alias=True)
            code: str = ComparableField(default="", serialization_alias="Code")

        class Parent(StructuredModel):
            child: Code = ComparableField()

        gt, wrong = Parent(child=Code(code="a")), Parent(child=Code(code="b"))
        assert stickler.evaluate(gt, wrong).field_scores == {"child": 0.0}


class Answer(BaseModel):
    value: str
    reasoning: str = Field(exclude=True)


class Trace(BaseModel):
    steps: str = Field(default="", exclude=True)


class Secret(StructuredModel):
    name: str = ComparableField()
    token: Optional[str] = ComparableField(default=None, exclude=True)


def counts(result):
    overall = result.confusion_matrix["overall"]
    return {key: overall[key] for key in ("fa", "fd", "fn")}


CLEAN = {"fa": 0, "fd": 0, "fn": 0}


class TestExcludedFieldsOfAPlainModel:
    """They are outside the model's output: not scored, listed or published."""

    def test_one_is_left_out_everywhere(self):
        result = stickler.evaluate(
            Answer(value="42", reasoning="GT-TEXT"),
            Answer(value="42", reasoning="PRED-TEXT"),
        )
        assert result.field_scores == {"value": 1.0}
        assert set(result.explain()) == {"value"}
        assert result.non_matches == []
        assert "TEXT" not in str(result.raw)

    @pytest.mark.parametrize(
        "annotation, wrap",
        [
            (Optional[Answer], lambda item: item),
            (List[Answer], lambda item: [item]),
            (Dict[str, Answer], lambda item: {"k": item}),
            (Any, lambda item: item),
        ],
        ids=["model", "list", "dict", "any"],
    )
    def test_one_inside_a_nested_model_is_left_out(self, annotation, wrap):
        class Outer(BaseModel):
            child: annotation = None

        gt, pred, wrong = (
            Outer(child=wrap(Answer(value=value, reasoning=reasoning)))
            for value, reasoning in (("42", "GT-TEXT"), ("42", "x"), ("zz", "GT-TEXT"))
        )
        assert stickler.evaluate(gt, pred).overall_score == 1.0
        result = stickler.evaluate(gt, wrong)
        assert result.overall_score < 1.0
        assert "GT-TEXT" not in str(result.non_matches)
        assert not any("reasoning" in path for path in result.explain())

    def test_a_nested_model_with_nothing_else_is_scored_on_presence(self):
        class Out(BaseModel):
            answer: str
            trace: Optional[Trace] = None
            traces: List[Trace] = []

        full = Out(answer="a", trace=Trace(steps="x"), traces=[Trace(steps="y")])
        for doc in (full, Out(answer="a")):
            result = stickler.evaluate(doc, doc)
            assert (result.overall_score, counts(result)) == (1.0, CLEAN)
            model = StructuredModel.from_pydantic(Out)
            row = model.from_json(doc.model_dump())
            overall = row.compare_with(row, include_confusion_matrix=True)[
                "confusion_matrix"
            ]["overall"]
            assert (overall["fa"], overall["fd"], overall["fn"]) == (0, 0, 0)
        missing = stickler.evaluate(full, Out(answer="a", traces=full.traces))
        assert missing.field_scores["trace"] == 0.0

    def test_a_model_with_nothing_else_raises(self):
        with pytest.raises(TypeError, match="Trace defines none outside"):
            stickler.evaluate(Trace(), Trace())

    def test_a_custom_serializer_adds_no_false_alarm(self):
        class Lead(BaseModel):
            answer: str = "a"
            trace: Trace = Trace()

            @model_serializer(mode="wrap")
            def ser(self, handler):
                return handler(self)

        result = stickler.evaluate(Lead(), Lead())
        assert (result.overall_score, counts(result)) == (1.0, CLEAN)


class TestExcludeIf:
    """Decided per value: a kept value is scored, an omitted one is absent."""

    @pytest.fixture(params=[Optional[str], str], ids=["optional", "required"])
    def doc(self, request):
        try:
            field = Field(exclude_if=lambda v: v in (None, "omit"))
        except TypeError:
            pytest.skip("exclude_if needs pydantic 2.12")

        class Doc(BaseModel):
            name: str
            note: request.param = field

        return lambda note: Doc(name="a", note=note)

    def test_each_value_counts_as_pydantic_dumps_it(self, doc):
        def note(gt, pred):
            result = stickler.evaluate(doc(gt), doc(pred))
            return result.field_scores["note"], counts(result)

        assert note("alpha", "alpha") == (1.0, CLEAN)
        assert note("alpha", "zzzzz") == (0.0, {**CLEAN, "fd": 1})
        assert note("alpha", "omit") == (0.0, {**CLEAN, "fn": 1})
        assert note("omit", "omit") == (1.0, CLEAN)


class TestExcludedFieldsOfAStructuredModel:
    """It is used as configured, so ``evaluate()`` agrees with ``compare_with()``."""

    def test_a_nested_one_agrees_with_compare_with(self):
        class Doc(StructuredModel):
            inner: Optional[Secret] = ComparableField(default=None)
            by_key: Dict[str, Secret] = ComparableField(default_factory=dict)
            token: Optional[str] = ComparableField(default=None, exclude=True)

        gt, wrong = (
            Doc(inner=Secret(name="a", token=t), by_key={}, token=t)
            for t in ("abc", "xyz")
        )
        expected = gt.compare_with(wrong)["field_scores"]
        assert expected["inner"] < 1.0 and expected["token"] == 0.0
        assert stickler.evaluate(gt, wrong).field_scores == expected

    @pytest.mark.parametrize("wrap", [lambda s: s, lambda s: [s]], ids=["one", "list"])
    def test_one_under_a_plain_model_is_compared(self, wrap):
        class Doc(BaseModel):
            item: Union[List[Secret], None] = None
            one: Optional[Secret] = None

        def doc(token):
            value = wrap(Secret(name="a", token=token))
            return Doc(**{"item" if isinstance(value, list) else "one": value})

        assert stickler.evaluate(doc("abc"), doc("abc")).overall_score == 1.0
        assert stickler.evaluate(doc("abc"), doc("xyz")).overall_score < 1.0

    def test_a_plain_model_inside_one_keeps_its_excluded_field_out(self):
        class Cred(BaseModel):
            user: str
            token: Optional[str] = Field(default=None, exclude=True)

        class Account(StructuredModel):
            cred: Optional[Cred] = ComparableField(default=None)

        gt = Account(cred=Cred(user="a", token="SECRET-GT"))
        pred = Account(cred=Cred(user="zz", token="SECRET-PRED"))
        result = stickler.evaluate(gt, pred)
        assert result.field_scores == {"cred": 0.0}
        assert result.non_matches and "SECRET" not in str(result.non_matches)
        assert result.field_comparisons and "SECRET" not in repr(result.field_comparisons)
        assert gt.cred.token == "SECRET-GT"

    def test_a_default_that_does_not_validate_is_not_read_back(self):
        class Party(StructuredModel):
            name: str = ComparableField()
            internal_ref: str = ComparableField(exclude=True)

        class Invoice(BaseModel):
            vendor: Party

        party = Party(name="Acme")
        assert stickler.evaluate(party, party).overall_score == 1.0
        invoice = Invoice(vendor=party)
        assert stickler.evaluate(invoice, invoice).overall_score == 1.0

    def test_a_before_validator_does_not_run_again(self):
        class Doc(StructuredModel):
            name: str = ComparableField()

            @model_validator(mode="before")
            @classmethod
            def upper(cls, data):
                return {"name": data["raw"].upper()}

        doc = Doc(raw="a")
        assert stickler.evaluate(doc, doc).overall_score == 1.0
