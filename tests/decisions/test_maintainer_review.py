"""Regression tests for the maintainer review of #540 (Diego, Harry, Parmida)."""

import json
import warnings
from decimal import Decimal
from fractions import Fraction
from typing import List, Optional

import numpy as np
import pytest

from stickler import ComparableField, StructuredModel
from stickler.decisions import (
    Choice,
    Noul,
    Score,
    accept_or_escalate,
    confidence_intervals,
)
from stickler.decisions.accumulator import MIN_CALIBRATION_N, DecisionAccumulator
from stickler.decisions.arrays import DecisionArrays
from stickler.decisions.metrics import bootstrap_ci, calibration
from stickler.decisions.normalize import AnswerError, normalize_answer
from stickler.decisions.primitives import decision_paths, spec_from_question
from stickler.integrations.systemone import from_systemone, model_from_questions
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
    BulkStructuredModelEvaluator,
)
from stickler.structured_object_evaluator.models.post_comparison_accumulator import (
    DocumentRejected,
    PostComparisonAccumulator,
)

pytestmark = pytest.mark.filterwarnings("ignore:Decision field .* answered decisions")


def noul(p):
    return {"type": "noul", "noul": p}


class YesNo(StructuredModel):
    q: Optional[bool] = Noul()


class Queue(StructuredModel):
    queue: Optional[str] = Choice(["billing", "tech"])


def evaluate(pairs, **kwargs):
    ev = BulkStructuredModelEvaluator(target_schema=YesNo, **kwargs)
    for i, (gold, p) in enumerate(pairs):
        ev.update(YesNo(q=gold), YesNo.from_json({"q": None if p is None else noul(p)}), doc_id=f"d{i}")
    return ev.compute()


# Parmida 1: a "no" at 1 - c must tie with a "yes" at c.


@pytest.mark.parametrize("c", [round(0.51 + i / 100, 2) for i in range(49)])
def test_yes_and_no_at_the_same_confidence_tie(c):
    spec = spec_from_question("noul")
    rows = [
        {"doc": 0, "gold": 1, "probs": list(normalize_answer(spec, noul(c)).probs)},
        {"doc": 1, "gold": 1, "probs": list(normalize_answer(spec, noul(round(1 - c, 2))).probs)},
    ]
    a = DecisionArrays.from_records(spec, rows)
    assert a.conf[0] == a.conf[1]


def test_tied_confidence_auroc_is_one_half():
    res = evaluate([(True, 0.57), (True, 0.43)])  # yes at 0.57 right, no at 0.57 wrong
    assert res.decision_metrics["fields"]["q"]["calibration"]["auroc"] == 0.5


# Harry must-fix 1, Parmida 2: refusing must not improve AURC.


def test_missing_answers_do_not_improve_aurc():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.5, 1.0, 400)
    gold = rng.uniform(size=400) < p
    full = accept_or_escalate(evaluate(list(zip(gold, p)))).fields["q"]
    half = accept_or_escalate(evaluate([(g, x if i % 2 else None) for i, (g, x) in enumerate(zip(gold, p))])).fields["q"]
    assert full["aurc"] == pytest.approx(full["aurc_answered"])
    assert half["aurc"] > full["aurc"]
    assert half["aurc"] > half["aurc_answered"]


def test_aurc_is_the_mean_selective_risk():
    # Confidences 0.9 (right), 0.8 (wrong), 0.7 (right); one missing answer.
    res = evaluate([(True, 0.9), (True, 0.2), (True, 0.7), (True, None)])
    f = accept_or_escalate(res).fields["q"]
    # Answered: risks 0, 1/2, 1/3 at coverage 1/3, 2/3, 1.
    assert f["aurc_answered"] == pytest.approx((0 + 1 / 2 + 1 / 3) / 3)
    # All asked: the missing answer is accepted last, as an error: risk 2/4.
    assert f["aurc"] == pytest.approx((0 + 1 / 2 + 1 / 3 + 2 / 4) / 4)


# Parmida 3: the interval is for the same ece_mass as the point estimate.


def test_confidence_intervals_use_the_accumulators_bins():
    ev = BulkStructuredModelEvaluator(target_schema=YesNo, accumulators=[DecisionAccumulator(YesNo, n_bins=3)])
    rng = np.random.default_rng(1)
    for i, p in enumerate(rng.uniform(0, 1, 60)):
        ev.update(YesNo(q=bool(rng.uniform() < p)), YesNo.from_json({"q": noul(float(p))}), doc_id=i)
    res = ev.compute()
    ci = confidence_intervals(res, n_boot=50)
    assert ci["settings"]["n_bins"] == 3
    a = DecisionArrays.from_records(spec_from_question("noul"), res.decision_metrics["fields"]["q"]["records"])
    expected = bootstrap_ci(a, lambda x: calibration(x, n_bins=3), n_boot=50, keep=["ece_mass"])
    assert ci["q"]["calibration"]["ece_mass"] == expected["ece_mass"]


# Parmida 4: a reused doc_id is not a new document.


def test_reused_doc_id_is_rejected():
    ev = BulkStructuredModelEvaluator(target_schema=YesNo)
    ev.update(YesNo(q=True), YesNo.from_json({"q": noul(0.9)}), doc_id="same")
    ev.update(YesNo(q=True), YesNo.from_json({"q": noul(0.8)}), doc_id="same")
    res = ev.compute()
    assert res.decision_metrics["document_count"] == 1
    assert len(res.decision_metrics["fields"]["q"]["records"]) == 1
    assert res.accumulator_errors == {"decision_metrics": 1}
    assert "already evaluated" in res.errors[0]["error"]


# #704: a rejected repeat is an error only, counted nowhere.


def _counts(res):
    return res.document_count, res.metrics, res.field_metrics, res.decision_metrics


def test_rejected_repeat_counts_nowhere():
    M = model_from_questions({"q": {"type": "choice", "criteria": ["a", "b"]}})
    pred = M.from_json({"q": {"type": "choice", "probabilities": {"a": 0.7, "b": 0.3}}})
    ev, once = (BulkStructuredModelEvaluator(target_schema=M, document_non_matches=True) for _ in range(2))
    ev.update(M(q="a"), pred, doc_id="d0")
    ev.update(M(q="b"), pred, doc_id="d0")
    once.update(M(q="a"), pred, doc_id="d0")
    res = ev.compute()
    assert (res.document_count, res.metrics["tp"], res.metrics["fd"]) == (1, 1, 0)
    assert res.decision_metrics["document_count"] == 1
    assert _counts(res) == _counts(once.compute())
    assert res.non_matches == []
    assert res.accumulator_errors == {"decision_metrics": 1}
    assert len(res.errors) == 1 and "already evaluated" in res.errors[0]["error"]
    assert res.errors[0]["error_type"] == "DocumentRejected"


def test_rejected_repeat_is_not_written_to_jsonl(tmp_path):
    path = tmp_path / "docs.jsonl"
    ev = BulkStructuredModelEvaluator(target_schema=YesNo, individual_results_jsonl=str(path))
    ev.update(YesNo(q=True), YesNo.from_json({"q": noul(0.9)}), doc_id="same")
    ev.update(YesNo(q=False), YesNo.from_json({"q": noul(0.8)}), doc_id="same")
    ev.close()
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["doc_id"] for line in lines] == ["same"]
    assert [line["comparison_result"]["overall_score"] for line in lines] == [1.0]


def test_merged_shards_with_a_rejected_repeat_agree():
    def shard(docs):
        ev = BulkStructuredModelEvaluator(target_schema=YesNo)
        for doc_id, gold in docs:
            ev.update(YesNo(q=gold), YesNo.from_json({"q": noul(0.9)}), doc_id=doc_id)
        return ev

    a, b = shard([("a", True), ("a", False)]), shard([("b", True), ("b", False)])
    a.merge_state(b.get_state())
    res = a.compute()
    assert _counts(res) == _counts(shard([("a", True), ("b", True)]).compute())
    assert res.decision_metrics["document_count"] == res.document_count == 2
    assert res.accumulator_errors == {"decision_metrics": 2}


def test_document_that_fails_to_count_does_not_use_up_its_doc_id():
    gold, pred = YesNo(q=True), YesNo.from_json({"q": noul(0.9)})
    good = gold.compare_with(pred, include_confusion_matrix=True, document_field_comparisons=True)
    ev = BulkStructuredModelEvaluator(target_schema=YesNo)
    ev.update_from_comparison_result({**good, "confusion_matrix": {"overall": None}}, doc_id="d")
    ev.update_from_comparison_result(good, doc_id="d")
    res = ev.compute()
    assert res.decision_metrics["document_count"] == res.document_count == 1
    assert len(res.errors) == 1 and res.accumulator_errors is None


class _RejectsBad:  # duck-typed, as the evaluator allows
    name = "rejects_bad"

    def __init__(self, error):
        self.error, self.n = error, 0

    def reset(self):
        self.n = 0

    def start_document(self, doc_id):
        if doc_id == "bad":
            raise self.error("bad document")

    def accumulate(self, comparison_result, prediction_raw):
        self.n += 1

    def compute(self):
        return {"n": self.n}


@pytest.mark.parametrize("error, counted", [(DocumentRejected, 1), (ValueError, 2)])
def test_only_document_rejected_from_a_hook_drops_the_document(error, counted):
    acc = _RejectsBad(error)
    ev = BulkStructuredModelEvaluator(target_schema=YesNo, accumulators=[DecisionAccumulator(YesNo), acc])
    for doc_id in ("a", "bad"):
        ev.update(YesNo(q=True), YesNo.from_json({"q": noul(0.9)}), doc_id=doc_id)
    res = ev.compute()
    assert res.decision_metrics["document_count"] == res.document_count == res.metrics["tp"] == counted
    assert res.accumulator_errors == {"rejects_bad": 1}
    assert acc.n == 1  # its accumulate is skipped either way


@pytest.mark.parametrize("doc_id", [{1, 2}, np.zeros(3)])
def test_unusable_doc_id_still_counts_the_document(doc_id):
    ev = BulkStructuredModelEvaluator(target_schema=YesNo)
    ev.update(YesNo(q=True), YesNo.from_json({"q": noul(0.9)}), doc_id=doc_id)
    res = ev.compute()
    assert (res.document_count, res.metrics["tp"]) == (1, 1)
    assert res.decision_metrics is None
    assert res.accumulator_errors == {"decision_metrics": 1}
    assert res.errors[0]["error_type"] == "TypeError"


def test_error_rate_counts_rejected_repeats(tmp_path):
    ev = BulkStructuredModelEvaluator(target_schema=YesNo)
    for _ in range(4):
        ev.update(YesNo(q=True), YesNo.from_json({"q": noul(0.9)}), doc_id="same")
    other = BulkStructuredModelEvaluator(target_schema=YesNo)
    other.merge_state(ev.get_state())
    for e in (ev, other):
        e.save_metrics(str(tmp_path / "m.json"))
        summary = json.loads((tmp_path / "m.json").read_text())["evaluation_summary"]
        assert (summary["total_documents_processed"], summary["error_count"]) == (1, 3)
        assert summary["error_rate"] == 0.75


def test_grouped_repeat_counts_everywhere():
    ev = BulkStructuredModelEvaluator(
        target_schema=YesNo, accumulators=[DecisionAccumulator(YesNo, repeated_doc_ids="group")]
    )
    ev.update(YesNo(q=True), YesNo.from_json({"q": noul(0.9)}), doc_id="a")
    ev.update(YesNo(q=False), YesNo.from_json({"q": noul(0.9)}), doc_id="a")
    res = ev.compute()
    assert res.errors == []
    assert (res.document_count, res.metrics["tp"], res.metrics["fd"]) == (2, 1, 1)
    assert len(res.decision_metrics["fields"]["q"]["records"]) == 2


def test_repeated_doc_id_without_decision_fields_counts_twice():
    class Plain(StructuredModel):
        queue: Optional[str] = ComparableField()

    ev = BulkStructuredModelEvaluator(target_schema=Plain)
    ev.update(Plain(queue="billing"), Plain(queue="billing"), doc_id="same")
    ev.update(Plain(queue="billing"), Plain(queue="other"), doc_id="same")
    res = ev.compute()
    assert res.errors == []
    assert (res.document_count, res.metrics["tp"], res.metrics["fd"]) == (2, 1, 1)


def test_repeated_doc_ids_can_be_grouped():
    ev = BulkStructuredModelEvaluator(
        target_schema=YesNo, accumulators=[DecisionAccumulator(YesNo, repeated_doc_ids="group")]
    )
    for doc_id in ("a", "b", "a"):
        ev.update(YesNo(q=True), YesNo.from_json({"q": noul(0.9)}), doc_id=doc_id)
    dm = ev.compute().decision_metrics
    assert dm["document_count"] == 2
    assert [r["doc"] for r in dm["fields"]["q"]["records"]] == [0, 1, 0]


def test_generated_doc_ids_are_not_identities():
    shards = [BulkStructuredModelEvaluator(target_schema=YesNo) for _ in range(2)]
    for ev in shards:
        ev.update(YesNo(q=True), YesNo.from_json({"q": noul(0.9)}))  # no doc_id
    shards[0].merge_state(shards[1].get_state())
    assert shards[0].compute().decision_metrics["document_count"] == 2


def test_merging_shards_that_share_a_doc_id_raises():
    shards = [BulkStructuredModelEvaluator(target_schema=YesNo) for _ in range(2)]
    for ev in shards:
        ev.update(YesNo(q=True), YesNo.from_json({"q": noul(0.9)}), doc_id="x")
    with pytest.raises(ValueError, match="appear in both states"):
        shards[0].merge_state(shards[1].get_state())


# #702: a dict or list doc_id (file metadata) is an identity like any other.


def test_dict_doc_id_gets_decision_metrics():
    M = model_from_questions({"q": {"type": "choice", "criteria": ["a", "b"]}})
    ev = BulkStructuredModelEvaluator(target_schema=M)
    pred = M.from_json({"q": {"type": "choice", "probabilities": {"a": 0.7, "b": 0.3}}})
    ev.update(M(q="a"), pred, doc_id={"file": "x.json"})
    res = ev.compute()
    assert res.errors == []
    assert res.decision_metrics["document_count"] == 1
    assert res.metrics["tp"] == 1


@pytest.mark.parametrize(
    "ids",
    [
        [{"file": "a"}, {"file": "b"}],
        [["a", 1], ["b", 1]],
        [["a"], ("a",)],  # unequal in Python, so two documents
        [{"file": ["a"]}, "a"],
    ],
)
def test_distinct_unhashable_doc_ids_are_distinct_documents(ids):
    ev = BulkStructuredModelEvaluator(target_schema=YesNo)
    for doc_id in ids:
        ev.update(YesNo(q=True), YesNo.from_json({"q": noul(0.9)}), doc_id=doc_id)
    res = ev.compute()
    assert res.errors == []
    assert res.decision_metrics["document_count"] == 2


@pytest.mark.parametrize(
    "doc_id, type_name", [(np.zeros(3), "ndarray"), ({"file": np.zeros(3)}, "ndarray"), ({1, 2}, "set")]
)
def test_other_unhashable_doc_id_is_a_clear_error(doc_id, type_name):
    ev = BulkStructuredModelEvaluator(target_schema=YesNo)
    ev.update(YesNo(q=True), YesNo.from_json({"q": noul(0.9)}), doc_id=doc_id)
    res = ev.compute()
    assert res.accumulator_errors == {"decision_metrics": 1}
    assert f"doc_id of type {type_name} is not hashable" in res.errors[0]["error"]


def test_equal_unhashable_doc_id_is_rejected():
    ev = BulkStructuredModelEvaluator(target_schema=YesNo)
    ev.update(YesNo(q=True), YesNo.from_json({"q": noul(0.9)}), doc_id={"file": "a", "page": 1})
    ev.update(YesNo(q=True), YesNo.from_json({"q": noul(0.8)}), doc_id={"page": 1, "file": "a"})
    res = ev.compute()
    assert res.decision_metrics["document_count"] == 1
    assert res.accumulator_errors == {"decision_metrics": 1}
    assert "doc_id {'page': 1, 'file': 'a'} was already evaluated" in res.errors[0]["error"]


def test_equal_unhashable_doc_ids_can_be_grouped():
    ev = BulkStructuredModelEvaluator(
        target_schema=YesNo, accumulators=[DecisionAccumulator(YesNo, repeated_doc_ids="group")]
    )
    for doc_id in ({"f": "a"}, ["b"], {"f": "a"}, ["b"]):
        ev.update(YesNo(q=True), YesNo.from_json({"q": noul(0.9)}), doc_id=doc_id)
    dm = ev.compute().decision_metrics
    assert dm["document_count"] == 2
    assert [r["doc"] for r in dm["fields"]["q"]["records"]] == [0, 1, 0, 1]


def test_merging_shards_with_unhashable_doc_ids():
    def shard(doc_id, repeated_doc_ids="raise"):
        ev = BulkStructuredModelEvaluator(
            target_schema=YesNo, accumulators=[DecisionAccumulator(YesNo, repeated_doc_ids=repeated_doc_ids)]
        )
        ev.update(YesNo(q=True), YesNo.from_json({"q": noul(0.9)}), doc_id=doc_id)
        return ev

    a, b = shard({"file": "a"}), shard({"file": "b"})
    a.merge_state(b.get_state())
    assert a.compute().decision_metrics["document_count"] == 2
    acc = a._accumulators[0]
    assert acc.get_state()["doc_ids"] == [{"file": "a"}, {"file": "b"}]  # the ids as given

    a, b = shard({"file": "a"}), shard({"file": "a"})
    with pytest.raises(ValueError, match=r"\[\{'file': 'a'\}\] appear in both states"):
        a.merge_state(b.get_state())

    a, b = shard({"file": "a"}, "group"), shard({"file": "a"}, "group")
    a.merge_state(b.get_state())
    dm = a.compute().decision_metrics
    assert dm["document_count"] == 1
    assert [r["doc"] for r in dm["fields"]["q"]["records"]] == [0, 0]


def test_accumulator_without_the_hook_still_runs():
    class DuckTyped:
        name = "duck"

        def __init__(self):
            self.n = 0

        def reset(self):
            self.n = 0

        def accumulate(self, comparison_result, prediction_raw):
            self.n += 1

        def compute(self):
            return {"n": self.n}

    ev = BulkStructuredModelEvaluator(target_schema=Queue, accumulators=[DuckTyped()])
    ev.update(Queue(queue="billing"), Queue(queue=None))
    assert ev.compute().accumulator_metrics["duck"] == {"n": 1}
    assert PostComparisonAccumulator.start_document(DuckTyped(), "x") is None


# Diego 2, Harry must-fix 2: a bare value has no probabilities to score.


def test_bare_value_prediction_is_rejected_not_certain():
    ev = BulkStructuredModelEvaluator(target_schema=Queue)
    ev.update(Queue(queue="billing"), Queue.from_json({"queue": "billing"}), doc_id="a")
    res = ev.compute()
    assert res.decision_metrics is None
    assert res.accumulator_errors == {"decision_metrics": 1}
    assert "bare value" in res.errors[0]["error"]


@pytest.mark.parametrize("response", [{"answers": [1, 2]}, {"answers": "x"}, {"model": "m"}, object()])
def test_from_systemone_rejects_malformed_responses(response):
    with pytest.raises(AnswerError):
        from_systemone(response)


# Harry must-fix 3: the exported schema loads back as decision fields.


class Item(StructuredModel):
    intent: Optional[str] = Choice(["ask", "complain"])


class Ticket(StructuredModel):
    queue: Optional[str] = Choice({"billing": "Money", "tech": None}, weight=2.0, description="Queue")
    severity: Optional[int] = Score(["low", {"name": "high", "what": "Down"}])
    urgent: Optional[bool] = Noul("Act today?")
    items: Optional[List[Item]] = None


def test_schema_round_trip_keeps_decision_fields():
    schema = Ticket.to_json_schema()
    assert schema["properties"]["queue"]["x-aws-stickler-decision"] == {
        "type": "choice", "criteria": {"billing": "Money", "tech": None}
    }
    rebuilt = StructuredModel.from_json_schema(schema)
    original, again = decision_paths(Ticket), decision_paths(rebuilt)
    assert {p: (s.kind, s.labels, s.criteria) for p, s in again.items()} == {
        p: (s.kind, s.labels, s.criteria) for p, s in original.items()
    }
    assert rebuilt.to_json_schema()["properties"]["queue"] == schema["properties"]["queue"]
    pred = rebuilt.from_json({"queue": {"type": "choice", "probabilities": {"billing": 0.3, "tech": 0.7}}})
    assert pred.queue == "tech"


def test_schema_decision_field_with_another_comparator_is_rejected():
    schema = Ticket.to_json_schema()
    schema["properties"]["queue"]["x-aws-stickler-comparator"] = "LevenshteinComparator"
    with pytest.raises(ValueError, match="exact match at threshold 1.0"):
        StructuredModel.from_json_schema(schema)


# Diego 3, Harry: level numbers and level names never disagree.


def test_score_level_named_after_another_number_is_rejected():
    with pytest.raises(ValueError, match="ambiguous"):
        Score(["2", "1", "0"])
    Score(["0", "1", "2"])  # each name is its own position: fine


# Probability keys can be level numbers or names. Score refuses repeated names
# when the question is defined, as Choice refuses duplicate options.


def test_score_with_a_repeated_level_name_is_rejected_when_defined():
    with pytest.raises(ValueError, match="Score level names must be unique"):
        Score(["low", "low", "high"])
    with pytest.raises(
        ValueError,
        match=r"Score level names must be unique, got \['low', 'low', 'high'\]",
    ):
        spec_from_question("score", ["low", "low", "high"])


@pytest.fixture
def saved_score_result():
    class Scores(StructuredModel):
        severity: Optional[int] = Score(["low", "mid", "high"])
        priority: Optional[int] = Score(["low", "mid", "high"])

    evaluator = BulkStructuredModelEvaluator(target_schema=Scores)
    answer = {
        "type": "score",
        "probabilities": {"low": 0.7, "mid": 0.2, "high": 0.1},
    }
    for i in range(3):
        evaluator.update(
            Scores(severity=i, priority=2 - i),
            Scores.from_json({"severity": answer, "priority": answer}),
            doc_id=f"d{i}",
        )
    result = evaluator.compute()
    result.decision_metrics = json.loads(json.dumps(result.decision_metrics))
    return result


@pytest.mark.parametrize("reporter", [accept_or_escalate, confidence_intervals])
@pytest.mark.parametrize("field", ["severity", "priority"])
@pytest.mark.parametrize("as_result", [False, True])
def test_saved_score_reload_error_names_the_field(
    saved_score_result, reporter, field, as_result
):
    saved_score_result.decision_metrics["fields"][field]["labels"] = [
        "low",
        "low",
        "high",
    ]
    stored = saved_score_result if as_result else saved_score_result.decision_metrics
    with pytest.raises(ValueError) as exc:
        reporter(stored)
    assert repr(field) in str(exc.value)
    assert "Score level names must be unique" in str(exc.value)
    assert isinstance(exc.value.__cause__, ValueError)


@pytest.mark.parametrize("reporter", [accept_or_escalate, confidence_intervals])
@pytest.mark.parametrize("as_result", [False, True])
def test_saved_score_reload_keeps_valid_fields_and_field_selection(
    saved_score_result, reporter, as_result
):
    stored = saved_score_result if as_result else saved_score_result.decision_metrics
    kwargs = {"n_boot": 10} if reporter is confidence_intervals else {}
    report = reporter(stored, **kwargs)
    fields = report.fields if reporter is accept_or_escalate else report
    assert "severity" in fields and "priority" in fields

    saved_score_result.decision_metrics["fields"]["priority"]["labels"] = [
        "low",
        "low",
        "high",
    ]
    report = reporter(stored, fields=["severity"], **kwargs)
    fields = report.fields if reporter is accept_or_escalate else report
    assert "severity" in fields and "priority" not in fields


@pytest.mark.parametrize("reporter", [accept_or_escalate, confidence_intervals])
def test_saved_score_reload_preserves_probability_shape_error(saved_score_result, reporter):
    # Two probabilities cannot fill the three levels of the saved score.
    saved_score_result.decision_metrics["fields"]["severity"]["records"][1]["probs"] = [0.5, 0.5]
    with pytest.raises(ValueError) as exc:
        reporter(saved_score_result)
    assert "could not broadcast" in str(exc.value)
    assert "Invalid decision field" not in str(exc.value)
    assert exc.value.__cause__ is None


@pytest.mark.parametrize("reporter", [accept_or_escalate, confidence_intervals])
@pytest.mark.parametrize("field", ["severity", "priority"])
@pytest.mark.parametrize("as_result", [False, True])
@pytest.mark.parametrize("key", ["gold", "doc"])
def test_saved_score_reload_missing_record_key_names_the_field(
    saved_score_result, reporter, field, as_result, key
):
    del saved_score_result.decision_metrics["fields"][field]["records"][1][key]
    stored = saved_score_result if as_result else saved_score_result.decision_metrics
    with pytest.raises(KeyError) as exc:
        reporter(stored)
    assert repr(field) in str(exc.value)
    assert repr(key) in str(exc.value)
    assert isinstance(exc.value.__cause__, KeyError)
    assert exc.value.__cause__.args == (key,)


@pytest.mark.parametrize("reporter", [accept_or_escalate, confidence_intervals])
@pytest.mark.parametrize("as_result", [False, True])
def test_saved_score_reload_ignores_missing_record_keys_in_unselected_fields(
    saved_score_result, reporter, as_result
):
    del saved_score_result.decision_metrics["fields"]["priority"]["records"][1]["gold"]
    stored = saved_score_result if as_result else saved_score_result.decision_metrics
    kwargs = {"n_boot": 10} if reporter is confidence_intervals else {}
    report = reporter(stored, fields=["severity"], **kwargs)
    fields = report.fields if reporter is accept_or_escalate else report
    assert "severity" in fields and "priority" not in fields


def test_score_level_names_reach_the_check_through_dict_levels():
    """A level given as a dict is named by its ``name``; two such of one name are refused."""
    with pytest.raises(ValueError, match="Score level names must be unique"):
        Score([{"name": "low", "points": 0}, {"label": "low", "points": 1}, "high"])


def test_score_levels_without_a_name_never_clash():
    """A level with no name is named by its position, which is unique by construction."""
    spec = spec_from_question("score", [0, 1, 2])
    assert spec.labels == ("0", "1", "2")
    assert spec_from_question("score", [None, None, None]).labels == ("0", "1", "2")


@pytest.mark.parametrize(
    "levels",
    [
        pytest.param(["1", "1"], id="named-levels"),
        pytest.param([{"p": 0}, {"p": 1}, "1"], id="two-named-by-position"),
    ],
)
def test_a_repeated_digit_name_is_reported_by_the_digit_rule(levels):
    """A repeated name made of digits always names a level after another number.
    That rule's message says which level and how to rename it, so it is kept."""
    with pytest.raises(ValueError, match=r"Score level \d+ is named '1'.*Rename it"):
        spec_from_question("score", levels)


def test_choice_options_must_be_unique_is_still_enforced():
    """The check Score is brought in line with."""
    with pytest.raises(
        ValueError, match=r"Choice options must be unique, got \['a', 'a', 'b'\]"
    ):
        spec_from_question("choice", ["a", "a", "b"])


@pytest.mark.parametrize("key", ["²", "٢"])
def test_non_ascii_digit_keys_are_not_level_numbers(key):
    spec = spec_from_question("score", ["low", "mid", "high"])
    with pytest.raises(AnswerError, match="not a level number or level name"):
        normalize_answer(spec, {"type": "score", "probabilities": {key: 1.0, "0": 0.0, "1": 0.0}})


# Diego 4 and 5, Harry: saved files and accumulator names.


def test_saved_metrics_unchanged_without_decision_fields(tmp_path):
    class Plain(StructuredModel):
        name: Optional[str] = None

    ev = BulkStructuredModelEvaluator(target_schema=Plain)
    ev.update(Plain(name="a"), Plain(name="a"))
    ev.save_metrics(str(tmp_path / "m.json"))
    assert "decision_metrics" not in json.loads((tmp_path / "m.json").read_text())


def test_saved_metrics_hold_one_copy_of_the_records(tmp_path):
    ev = BulkStructuredModelEvaluator(target_schema=YesNo)
    ev.update(YesNo(q=True), YesNo.from_json({"q": noul(0.9)}), doc_id="a")
    ev.save_metrics(str(tmp_path / "m.json"))
    text = (tmp_path / "m.json").read_text()
    assert text.count('"records"') == 1


def test_user_accumulator_named_decision_metrics_is_not_read_as_ours():
    class Mine(PostComparisonAccumulator):
        name = "decision_metrics"

        def reset(self):
            pass

        def accumulate(self, comparison_result, prediction_raw):
            pass

        def compute(self):
            return {"mine": True}

        def get_state(self):
            return {}

        def load_state(self, state):
            pass

        def merge_state(self, other_state):
            pass

    class Plain(StructuredModel):
        name: Optional[str] = None

    ev = BulkStructuredModelEvaluator(target_schema=Plain, accumulators=[Mine()])
    ev.update(Plain(name="a"), Plain(name="a"))
    res = ev.compute()
    assert res.decision_metrics is None
    assert res.accumulator_metrics["decision_metrics"] == {"mine": True}
    with pytest.raises(ValueError, match="duplicate accumulator names"):
        BulkStructuredModelEvaluator(target_schema=YesNo, accumulators=[Mine()])


# Harry: undefined is not 0.0; Parmida 6: balanced accuracy and recall of "no".


def test_noul_precision_and_recall_are_undefined_without_positives():
    c = evaluate([(False, 0.2), (False, 0.3)]).decision_metrics["fields"]["q"]["correctness"]
    assert (c["precision"], c["recall"], c["f1"]) == (None, None, None)
    assert c["recall_no"] == 1.0


def test_balanced_accuracy_counts_missing_as_wrong():
    # Gold yes x3 (right, right, missing), gold no x1 (wrong).
    c = evaluate([(True, 0.9), (True, 0.8), (True, None), (False, 0.7)]).decision_metrics["fields"]["q"]["correctness"]
    assert c["balanced_accuracy"] == pytest.approx((2 / 3 + 0) / 2)
    assert c["recall_no"] == 0.0


def test_log_loss_median_resists_one_confident_mistake():
    cal = evaluate([(True, 0.9)] * 9 + [(True, 1e-9)]).decision_metrics["fields"]["q"]["calibration"]
    assert cal["log_loss"] > 2.0
    assert cal["log_loss_median"] == pytest.approx(-np.log(0.9))


# Harry, Parmida 9: intervals on rates only.


def test_confidence_intervals_skip_counts_and_bins():
    ev = BulkStructuredModelEvaluator(target_schema=Queue)
    rng = np.random.default_rng(2)
    for i in range(40):
        a = float(rng.uniform())
        ev.update(Queue(queue=["billing", "tech"][i % 2]),
                  Queue.from_json({"queue": {"type": "choice", "probabilities": {"billing": a, "tech": 1 - a}}}),
                  doc_id=i)
    ci = confidence_intervals(ev.compute(), n_boot=20)["queue"]

    def keys(d):
        for k, v in d.items():
            yield k
            if isinstance(v, dict) and "low" not in v:
                yield from keys(v)

    found = set(keys(ci["correctness"])) | set(keys(ci["calibration"]))
    assert not found & {"support", "confusion", "ece_mass_bins", "ok", "missing", "threshold"}
    assert {"accuracy", "macro_f1", "auroc", "ece_mass", "nll"} <= found
    only = confidence_intervals(ev.compute(), n_boot=20, metrics=["accuracy"])["queue"]
    assert set(only["correctness"]) == {"accuracy"}


# Parmida 10: per-field thresholds.


def test_per_field_taus():
    Two = model_from_questions(
        {"q": {"type": "noul", "instructions": "?"}, "r": {"type": "noul", "instructions": "?"}}, model_name="Two"
    )
    ev = BulkStructuredModelEvaluator(target_schema=Two)
    ev.update(Two(q=True, r=True), Two.from_json({"q": noul(0.9), "r": noul(0.9)}), doc_id="a")
    rep = accept_or_escalate(ev.compute(), taus={"q": [0.5]})
    assert [r["tau"] for r in rep.fields["q"]["rows"]] == [0.5]
    assert len(rep.fields["r"]["rows"]) == 6  # DEFAULT_TAUS
    with pytest.raises(ValueError, match="unknown decision fields"):
        accept_or_escalate(ev.compute(), taus={"nope": [0.5]})
    with pytest.raises(ValueError, match="cannot be pooled"):
        accept_or_escalate(ev.compute(), taus={"q": [0.5]}, pool=True)


# Harry: small samples.


def test_small_sample_warns():
    ev = BulkStructuredModelEvaluator(target_schema=YesNo)
    ev.update(YesNo(q=True), YesNo.from_json({"q": noul(0.9)}), doc_id="a")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ev.compute()
    small = [w for w in caught if f"below {MIN_CALIBRATION_N}" in str(w.message)]
    assert small and small[0].filename == __file__  # points at the caller, not at stickler


# Parmida 5 (decided as a field setting): one bad answer need not drop the document.


class Lenient(StructuredModel):
    queue: Optional[str] = Choice(["billing", "tech"], on_invalid="missing")
    urgent: Optional[bool] = Noul()


GOOD_NOUL = {"type": "noul", "noul": 0.8}
BAD_CHOICE = {"type": "choice", "probabilities": {"billing": 1.7, "tech": 0.0}}


def test_on_invalid_missing_keeps_the_other_answers():
    pred = Lenient.from_json({"queue": BAD_CHOICE, "urgent": GOOD_NOUL})
    assert (pred.queue, pred.urgent) == (None, True)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(np.timedelta64(1, "s"), id="np.timedelta64"),
        pytest.param(Decimal("sNaN"), id="Decimal-sNaN"),
        pytest.param(Fraction(10**400), id="Fraction-overflow"),
    ],
)
def test_on_invalid_missing_covers_a_real_number_float_cannot_read(value):
    """A number ``float()`` cannot convert is as malformed as 1.7: with
    ``on_invalid="missing"`` it is rejected on its own, and the document loads."""
    bad = {"type": "choice", "probabilities": {"billing": value, "tech": 0.0}}
    pred = Lenient.from_json({"queue": bad, "urgent": GOOD_NOUL})
    assert (pred.queue, pred.urgent) == (None, True)


def test_a_real_number_float_cannot_read_raises_an_answer_error_by_default():
    class Strict(StructuredModel):
        queue: Optional[str] = Choice(["billing", "tech"])

    bad = {
        "type": "choice",
        "probabilities": {"billing": np.timedelta64(1, "s"), "tech": 0.0},
    }
    with pytest.raises(AnswerError, match="probability must be a number"):
        Strict.from_json({"queue": bad})


def test_on_invalid_defaults_to_raise():
    class Strict(StructuredModel):
        queue: Optional[str] = Choice(["billing", "tech"])

    with pytest.raises(AnswerError, match="between 0 and 1"):
        Strict.from_json({"queue": BAD_CHOICE})


def test_rejected_answers_are_counted_apart_from_missing():
    ev = BulkStructuredModelEvaluator(target_schema=Lenient)
    ev.update(Lenient(queue="billing", urgent=True), Lenient.from_json({"queue": BAD_CHOICE, "urgent": GOOD_NOUL}), doc_id="a")
    ev.update(Lenient(queue="billing", urgent=True), Lenient.from_json({"queue": "billing", "urgent": GOOD_NOUL}), doc_id="b")
    ev.update(Lenient(queue="tech", urgent=True), Lenient.from_json({"urgent": GOOD_NOUL}), doc_id="c")
    ev.update(Lenient(queue="tech", urgent=True), Lenient.from_json(
        {"queue": {"type": "choice", "probabilities": {"billing": 0.2, "tech": 0.8}}, "urgent": GOOD_NOUL}), doc_id="d")
    res = ev.compute()
    assert res.errors == []
    queue = res.decision_metrics["fields"]["queue"]
    # a: malformed answer, b: bare value, c: no answer, d: answered and right.
    assert queue["correctness"]["coverage"] == {"ratio": 0.25, "ok": 1, "missing": 1, "rejected": 2}
    assert queue["correctness"]["accuracy"] == 0.25  # rejected and missing count as wrong
    assert queue["calibration"]["coverage"]["ok"] == 1
    assert res.decision_metrics["fields"]["urgent"]["correctness"]["coverage"]["ok"] == 4
    rows = accept_or_escalate(res, taus=[0.0]).fields["queue"]["rows"]
    assert rows[0]["accepted"] == 1  # a rejected answer is never accepted


def test_rejected_answers_warn_with_their_share():
    ev = BulkStructuredModelEvaluator(target_schema=Lenient)
    ev.update(Lenient(queue="billing", urgent=True), Lenient.from_json({"queue": BAD_CHOICE, "urgent": GOOD_NOUL}), doc_id="a")
    ev.update(Lenient(queue="tech", urgent=True), Lenient.from_json({"queue": "tech", "urgent": GOOD_NOUL}), doc_id="b")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ev.compute()
    rejected = [w for w in caught if "could not be scored" in str(w.message)]
    assert len(rejected) == 1
    assert "'queue': 2 of 2 answers (100%)" in str(rejected[0].message)
    assert rejected[0].filename == __file__  # points at the caller, not at stickler


def test_rejected_answers_match_missing_answers_in_every_metric():
    """A rejected answer moves every metric as a missing one does; only coverage tells them apart."""
    import random

    rng = random.Random(7)
    docs = []
    for _ in range(60):
        w = [rng.random() for _ in range(2)]
        pred = {"queue": {"type": "choice", "probabilities": {"billing": w[0] / sum(w), "tech": w[1] / sum(w)}},
                "urgent": {"type": "noul", "noul": rng.random()}}
        docs.append((rng.choice(["billing", "tech"]), rng.random() < 0.5, pred, rng.random() < 0.2))

    def run(rejected):
        ev = BulkStructuredModelEvaluator(target_schema=Lenient)
        for i, (queue, urgent, pred, bad) in enumerate(docs):
            p = dict(pred)
            if bad:
                if rejected:
                    p["queue"] = BAD_CHOICE
                else:
                    del p["queue"]
            ev.update(Lenient(queue=queue, urgent=urgent), Lenient.from_json(p), doc_id=f"d{i}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = ev.compute()
        return res, accept_or_escalate(res, taus=[0.0, 0.5, 0.8])

    def drop_split(o):
        if isinstance(o, dict):
            return {k: drop_split(v) for k, v in o.items() if k not in ("missing", "rejected", "records")}
        if isinstance(o, list):
            return [drop_split(v) for v in o]
        return o

    (rr, ar), (rm, am) = run(True), run(False)
    cov_r = rr.decision_metrics["fields"]["queue"]["correctness"]["coverage"]
    cov_m = rm.decision_metrics["fields"]["queue"]["correctness"]["coverage"]
    assert cov_r["rejected"] == cov_m["missing"] > 0 and cov_r["missing"] == cov_m["rejected"] == 0
    assert json.dumps(drop_split(rr.decision_metrics), sort_keys=True) == json.dumps(drop_split(rm.decision_metrics), sort_keys=True)
    assert json.dumps(drop_split(ar.fields), sort_keys=True) == json.dumps(drop_split(am.fields), sort_keys=True)


def test_model_from_questions_applies_on_invalid_to_every_field():
    M = model_from_questions(
        {"q": {"type": "noul", "instructions": "?"}, "r": {"type": "choice", "criteria": ["a", "b"]}},
        on_invalid="missing",
        model_name="M",
    )
    assert {s.on_invalid for s in decision_paths(M).values()} == {"missing"}
    with pytest.raises(ValueError, match="on_invalid"):
        model_from_questions({"q": {"type": "noul"}}, on_invalid="skip")


def test_on_invalid_round_trips_through_json_schema():
    schema = Lenient.to_json_schema()
    assert schema["properties"]["queue"]["x-aws-stickler-decision"]["on_invalid"] == "missing"
    assert "on_invalid" not in schema["properties"]["urgent"]["x-aws-stickler-decision"]
    rebuilt = StructuredModel.from_json_schema(schema)
    assert {p: s.on_invalid for p, s in decision_paths(rebuilt).items()} == {"queue": "missing", "urgent": "raise"}
