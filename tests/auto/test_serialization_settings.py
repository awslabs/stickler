"""No field is reported as matched when ``evaluate()`` never read it.

``serialize_by_alias`` renames the keys of ``model_dump()`` and ``exclude``
drops them. A field the eval model declares but cannot read is blank on both
sides, and blank against blank is a perfect match.
"""

import json
import threading
from typing import Any, Dict, List, Optional, Union

import pytest
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    model_serializer,
    model_validator,
)
from pydantic.alias_generators import to_camel

import stickler
from stickler import ComparableField, StructuredModel
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
    BulkStructuredModelEvaluator,
)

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

    @pytest.mark.parametrize("serialize_by_alias", [True, False])
    @pytest.mark.parametrize("populate_by_name", [True, False])
    def test_a_subclass_instance_is_compared_as_the_declared_class(
        self, serialize_by_alias, populate_by_name
    ):
        class Address(StructuredModel):
            model_config = ConfigDict(
                alias_generator=to_camel,
                populate_by_name=populate_by_name,
                serialize_by_alias=serialize_by_alias,
            )
            zip_code: Optional[str] = ComparableField(default=None)

        class USAddress(Address):
            plus_four: Optional[str] = ComparableField(default=None)

        class Customer(BaseModel):
            address: Optional[Address] = None
            addresses: List[Address] = []

        def held(address):
            return Customer(address=address, addresses=[address])

        gt, note, wrong = (
            USAddress(**{"zipCode": code, "plusFour": four})
            for code, four in (("10001", "1"), ("10001", "2"), ("99999", "1"))
        )
        base = Address(**{"zipCode": "10001"})
        for other in (gt, note, base):
            for pair in ((held(gt), held(other)), (held(other), held(gt))):
                assert stickler.evaluate(*pair).field_scores == {
                    "address": 1.0,
                    "addresses": 1.0,
                }
        assert stickler.evaluate(held(gt), held(wrong)).field_scores == {
            "address": 0.0,
            "addresses": 0.0,
        }
        assert stickler.evaluate(gt, base).field_scores == {"zip_code": 1.0}
        assert stickler.evaluate(base, wrong).field_scores == {"zip_code": 0.0}

    def test_a_subclass_only_field_counts_as_extra(self):
        class Base(StructuredModel):
            name: str = ComparableField()

        class Sub(Base):
            note: str = "n"

        overall = stickler.evaluate(Base(name="a"), Sub(name="a")).confusion_matrix[
            "overall"
        ]
        assert (overall["tp"], overall["fa"]) == (1, 1)

    def test_raw_stays_plain_json(self):
        class Line(StructuredModel):
            sku: str = ComparableField()

        class Order(BaseModel):
            line: Line
            lines: List[Line]

        line = Line(sku="a")
        for doc, dumped in (
            (line, {"sku": "a"}),
            (
                Order(line=line, lines=[line]),
                {"line": {"sku": "a"}, "lines": [{"sku": "a"}]},
            ),
        ):
            raw = json.loads(json.dumps(stickler.evaluate(doc, doc).raw))
            assert raw["prediction_raw"] == dumped

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("subclass", [False, True])
    def test_a_later_change_does_not_reach_the_result(self, subclass, nested):
        class Line(StructuredModel):
            sku: Optional[str] = ComparableField(default=None)
            tags: Dict[str, str] = ComparableField(default_factory=dict)

        class SubLine(Line):
            pass

        class Order(BaseModel):
            line: Line
            lines: List[Line]

        def doc(sku):
            line = (SubLine if subclass else Line)(sku=sku, tags={"k": sku})
            return line, Order(line=line, lines=[line]) if nested else line

        (_, gt), (line, pred) = doc("A"), doc("B")
        gt = Line(sku="A", tags={"k": "A"}) if subclass and not nested else gt
        expected = stickler.evaluate(gt, pred).non_matches
        result = stickler.evaluate(gt, pred)
        line.sku = "A"
        line.tags["k"] = "A"
        assert result.non_matches == expected != []

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("subclass", [False, True])
    def test_a_value_that_cannot_be_copied_is_accepted(self, subclass, nested):
        class Reply(StructuredModel):
            total: str = ComparableField()
            notes: List[str] = ComparableField(default_factory=list)
            raw_response: Any = Field(default=None, exclude=True)
            _lock: Any = PrivateAttr(default_factory=threading.Lock)

        class SubReply(Reply):
            pass

        class Outer(BaseModel):
            reply: Reply

        def doc(total):
            cls = SubReply if subclass else Reply
            # A lock inside a container too: only the lock itself is shared.
            reply = cls(total=total, notes=[total], raw_response=[threading.Lock()])
            return reply, Outer(reply=reply) if nested else reply

        (_, gt), (reply, pred) = doc("1"), doc("2")
        result = stickler.evaluate(gt, pred)
        reply.total = "1"
        reply.notes[0] = "1"
        path = "reply.total" if nested else "total"
        assert result.fields[path].overall.fd == 1
        assert path in [row["field_path"] for row in result.non_matches]

    @pytest.mark.parametrize(
        "wrap",
        [lambda v: v, lambda v: {"child": v}, lambda v: [v], lambda v: (v,)],
        ids=["model", "dict", "list", "tuple"],
    )
    def test_a_model_that_refers_back_to_itself_is_scored(self, wrap):
        class Node(StructuredModel):
            name: str = ComparableField()
            parent: Any = Field(default=None, exclude=True)

        def doc(name):
            node = Node(name=name)
            node.parent = wrap(node)
            return node

        assert stickler.evaluate(doc("a"), doc("b")).field_scores["name"] == 0.0
        assert stickler.evaluate(doc("a"), doc("a")).field_scores["name"] == 1.0

    @pytest.mark.parametrize("nested", [False, True])
    def test_a_child_that_refers_to_its_parent_is_scored(self, nested):
        class Line(StructuredModel):
            name: str = ComparableField()
            parent: Any = Field(default=None, exclude=True)

        class Order(StructuredModel):
            title: str = ComparableField()
            lines: List[Line] = ComparableField(default_factory=list)

        class Outer(BaseModel):
            order: Order

        def doc(name):
            order = Order(title="t", lines=[Line(name=name)])
            order.lines[0].parent = order
            return Outer(order=order) if nested else order

        same = stickler.evaluate(doc("a"), doc("a"))
        assert same.overall_score == 1.0
        differs = stickler.evaluate(doc("a"), doc("b"))
        assert differs.field_scores == (
            {"order": 0.75} if nested else {"title": 1.0, "lines": 0.5}
        )

    @pytest.mark.parametrize("extra", [False, True])
    @pytest.mark.parametrize("container", [list, tuple, dict])
    def test_a_value_beside_one_that_cannot_be_copied_is_copied(self, container, extra):
        class Reply(StructuredModel):
            raw: Any = Field(default=None, exclude=True)

        tags, lock = ["A"], threading.Lock()
        held = {"t": tags, "l": lock} if container is dict else container([tags, lock])
        reply = Reply(**{"other" if extra else "raw": held})
        copied = stickler.auto.facade._as_declared(reply, Reply)
        tags[0] = "B"
        kept = copied.other if extra else copied.raw
        assert kept == (
            {"t": ["A"], "l": lock} if container is dict else container([["A"], lock])
        )

    def test_prediction_raw_of_a_structured_model_keeps_its_own_keys(self):
        class Address(StructuredModel):
            model_config = ConfigDict(alias_generator=to_camel, serialize_by_alias=True)
            zip_code: Optional[str] = ComparableField(default=None)

        raw = stickler.evaluate(Address(zipCode="1"), Address(zipCode="2")).raw
        assert raw["prediction_raw"] == {"zipCode": "2"}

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


class TestFromPydanticKeepsAnExcludedField:
    """Its caller supplies the data, which may hold the field."""

    def test_one_is_declared_and_scored(self):
        model = StructuredModel.from_pydantic(Answer)
        assert "reasoning" in model.model_fields
        gt, wrong = ({"value": "42", "reasoning": r} for r in ("because", "x"))
        gt, wrong = model.from_json(gt), model.from_json(wrong)
        assert gt.compare_with(gt)["overall_score"] == 1.0
        assert gt.compare_with(wrong)["field_scores"]["reasoning"] < 1.0
        # Neither entry point is served the other's cached class.
        assert "reasoning" not in stickler.eval_for(Answer).explain()
        assert StructuredModel.from_pydantic(Answer) is model

    def test_a_nested_model_with_nothing_else_round_trips(self):
        class Out(BaseModel):
            answer: str
            trace: Optional[Trace] = None

        model = StructuredModel.from_pydantic(Out)
        for rebuilt in (
            StructuredModel.model_from_json(model.to_stickler_config()),
            StructuredModel.from_json_schema(model.to_json_schema()),
        ):
            row = rebuilt.from_json({"answer": "a", "trace": {"steps": "x"}})
            assert row.trace.steps == "x"
            assert row.compare_with(row)["overall_score"] == 1.0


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

    def test_from_pydantic_keeps_a_required_one_required(self, doc):
        model = StructuredModel.from_pydantic(type(doc("a")))
        assert model.model_fields["note"].is_required()

    def test_an_omitted_value_is_not_reported(self, doc):
        class Holder(StructuredModel):
            doc: Optional[BaseModel] = ComparableField(default=None)

        gt, pred = doc("omit"), doc("zzzzz")
        gt.name = "b"
        result = stickler.evaluate(Holder(doc=gt), Holder(doc=pred))
        assert result.non_matches and result.field_comparisons
        for reported in (str(result.non_matches), repr(result.field_comparisons)):
            assert "zzzzz" in reported and "omit" not in reported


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
        assert result.field_comparisons and "SECRET" not in repr(
            result.field_comparisons
        )
        assert gt.cred.token == "SECRET-GT"

    @pytest.mark.parametrize("document_non_matches", [False, True])
    def test_a_bulk_result_keeps_it_out_too(self, document_non_matches):
        class Cred(BaseModel):
            user: str
            token: Optional[str] = Field(default=None, exclude=True)

        class Account(StructuredModel):
            cred: Optional[Cred] = ComparableField(default=None)

        bulk = BulkStructuredModelEvaluator(
            target_schema=Account, document_non_matches=document_non_matches
        )
        result = bulk.update(
            Account(cred=Cred(user="a", token="SECRET-GT")),
            Account(cred=Cred(user="zz", token="SECRET-PRED")),
        )
        assert result.non_matches and result.field_comparisons
        for reported in (result.non_matches, result.field_comparisons, result.raw):
            assert "SECRET" not in repr(reported)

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
