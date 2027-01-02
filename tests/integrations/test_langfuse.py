"""Contract tests for the Langfuse integration (issue #373).

Runs the real Langfuse SDK through both of its entry points,
``run_experiment`` and ``run_batched_evaluation``, with only the network
replaced, and checks the scores Langfuse would have sent.

Skips cleanly without Langfuse installed.
"""

import json
import subprocess
import sys
from inspect import signature
from typing import List, Optional

import pytest

pytest.importorskip("langfuse")

import httpx  # noqa: E402
from langfuse import Evaluation, Langfuse  # noqa: E402
from langfuse.batch_evaluation import EvaluatorInputs  # noqa: E402
from pydantic import (  # noqa: E402
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.alias_generators import to_camel  # noqa: E402

from stickler import ComparableField, StructuredModel  # noqa: E402
from stickler.decisions.primitives import Choice  # noqa: E402
from stickler.integrations.langfuse import stickler_evaluator  # noqa: E402


class Invoice(BaseModel):
    shipment_id: str
    amount: float
    tags: List[str]


GROUND_TRUTH = {"shipment_id": "SHP-1", "amount": 10.0, "tags": ["a", "b"]}
WRONG_AMOUNT = {"shipment_id": "SHP-1", "amount": 99.0, "tags": ["a", "b"]}
INVALID = {"shipment_id": "SHP-1"}
NAMES = {
    "stickler.shipment_id",
    "stickler.amount",
    "stickler.tags",
    "stickler.overall",
    "stickler.precision",
    "stickler.recall",
    "stickler.f1",
}


def _score(model, output, expected_output=GROUND_TRUTH, **kwargs):
    """Call the evaluator the way Langfuse does; return evaluations by name."""
    evaluations = stickler_evaluator(model, **kwargs)(
        input="doc", output=output, expected_output=expected_output, metadata=None
    )
    assert all(isinstance(e, Evaluation) for e in evaluations)
    by_name = {e.name: e for e in evaluations}
    assert len(by_name) == len(evaluations)
    return by_name


class TestScores:
    def test_one_numeric_score_per_field_plus_overall_metrics(self):
        scores = _score(Invoice, WRONG_AMOUNT)
        assert set(scores) == NAMES
        assert scores["stickler.shipment_id"].value == 1.0
        assert scores["stickler.amount"].value == 0.0
        assert scores["stickler.overall"].value == pytest.approx(2 / 3)
        assert all(isinstance(e.value, float) for e in scores.values())

    def test_precision_and_recall_are_not_swapped(self):
        # The prediction misses a tag, so it is precise but incomplete.
        # Passing the two sides the wrong way round would swap the values.
        scores = _score(Invoice, dict(GROUND_TRUTH, tags=["a"]))
        assert scores["stickler.precision"].value == 1.0
        assert scores["stickler.recall"].value == pytest.approx(0.75)
        assert scores["stickler.f1"].value == pytest.approx(0.8571, abs=1e-4)

    def test_overall_carries_the_confusion_matrix(self):
        metadata = _score(Invoice, WRONG_AMOUNT)["stickler.overall"].metadata
        assert metadata["confusion_matrix"]["tp"] == 3
        assert metadata["confusion_matrix"]["fd"] == 1
        json.dumps(metadata)  # Langfuse sends metadata as JSON.

    def test_model_instances_are_accepted(self):
        invoice = Invoice(**GROUND_TRUTH)
        assert _score(Invoice, invoice, invoice)["stickler.overall"].value == 1.0

    def test_aliased_model(self):
        class Camel(BaseModel):
            model_config = ConfigDict(alias_generator=to_camel)

            shipment_id: str

        row = {"shipmentId": "SHP-1"}
        assert _score(Camel, row, row)["stickler.shipment_id"].value == 1.0

    def test_prediction_is_validated_once(self):
        # A validator that edits its input fails if it sees it twice.
        class Wrapped(BaseModel):
            amount: float

            @model_validator(mode="before")
            @classmethod
            def _unwrap(cls, data):
                return data.pop("result")

        scores = _score(
            Wrapped, {"result": {"amount": 1.0}}, {"result": {"amount": 1.0}}
        )
        assert scores["stickler.overall"].value == 1.0

    def test_prefix_names_the_scores_and_the_evaluator(self):
        # Langfuse keys its per-evaluator statistics by __name__.
        assert "invoice.overall" in _score(Invoice, GROUND_TRUTH, prefix="invoice")
        assert stickler_evaluator(Invoice, prefix="invoice").__name__ == "invoice"

    @pytest.mark.parametrize("field", ["overall", "precision", "recall", "f1"])
    def test_field_named_like_a_metric_is_rejected(self, field):
        model = type("Clash", (BaseModel,), {"__annotations__": {field: float}})
        with pytest.raises(ValueError, match=field):
            stickler_evaluator(model)


class TestInvalidPrediction:
    """A broken prediction scores 0; raising would drop it from the averages."""

    @pytest.mark.parametrize(
        "output",
        [INVALID, dict(GROUND_TRUTH, amount="n/a"), {}, json.dumps(GROUND_TRUTH), None],
    )
    def test_scores_zero_on_every_name(self, output):
        scores = _score(Invoice, output)
        assert set(scores) == NAMES
        assert all(e.value == 0.0 for e in scores.values())
        assert "prediction failed validation" in scores["stickler.overall"].comment

    def test_missing_expected_output_raises(self):
        with pytest.raises(ValueError, match="expected_output"):
            _score(Invoice, INVALID, None)

    def test_invalid_expected_output_raises(self):
        with pytest.raises(ValidationError):
            _score(Invoice, GROUND_TRUTH, INVALID)

    def test_validator_bug_raises(self):
        class Buggy(BaseModel):
            amount: str

            @field_validator("amount", mode="before")
            @classmethod
            def _bug(cls, value):
                return value + 1

        with pytest.raises(TypeError):
            _score(Buggy, {"amount": "10"}, {"amount": "10"})

    def test_reports_the_same_names_as_a_valid_row(self):
        # An excluded StructuredModel field is graded. A decision field is
        # graded only when the ground truth answers it.
        class Ticket(StructuredModel):
            model_config = ConfigDict(alias_generator=to_camel)

            ticket_queue: Optional[str] = Choice(criteria=["billing", "sales"])
            amount: float = ComparableField(alias="amount")
            secret: str = Field(exclude=True)

        asked = {"ticketQueue": "billing", "amount": 1.0, "secret": "x"}
        not_asked = {"amount": 1.0, "secret": "x"}
        for expected, answered in ((asked, True), (not_asked, False)):
            valid = _score(Ticket, expected, expected)
            invalid = _score(Ticket, dict(expected, amount="n/a"), expected)
            assert list(valid) == list(invalid)
            assert ("stickler.ticket_queue" in valid) is answered
            assert "stickler.secret" in valid


@pytest.fixture
def langfuse(request):
    """A real Langfuse client whose HTTP requests stop at ``handle``.

    ``client.sent`` collects the scores it would have delivered.
    """
    now = "2026-01-01T00:00:00.000Z"
    trace = {
        "id": "a" * 32,
        "timestamp": now,
        "output": WRONG_AMOUNT,
        "tags": [],
        "public": False,
        "environment": "default",
        "htmlPath": "/",
        "latency": 1,
        "totalCost": 0,
        "observations": [],
        "scores": [],
    }
    # Langfuse 5 reads observations, whose output is a JSON string.
    observation = {
        "id": "b" * 16,
        "traceId": "a" * 32,
        "projectId": "p",
        "type": "SPAN",
        "startTime": now,
        "endTime": now,
        "level": "DEFAULT",
        "output": json.dumps(WRONG_AMOUNT),
    }
    page = {"page": 1, "limit": 50, "totalItems": 1, "totalPages": 1}
    sent = {}

    def handle(http):
        if http.method == "GET" and "observations" in http.url.path:
            return httpx.Response(200, json={"data": [observation], "meta": {}})
        if http.method == "GET":
            return httpx.Response(200, json={"data": [trace], "meta": page})
        body = json.loads(http.content)
        events = body if isinstance(body, list) else body.get("batch", [body])
        for event in events:
            score = event.get("body", event)
            sent[score["name"]] = score["value"]
        return httpx.Response(200, json={"successes": [], "errors": []})

    client = Langfuse(
        public_key=request.node.name,  # Langfuse keeps one client per key.
        secret_key="sk-test",
        base_url="http://langfuse.invalid",
        httpx_client=httpx.Client(transport=httpx.MockTransport(handle)),
        span_exporter=_DiscardSpans(),
    )
    client.sent = sent
    yield client
    client.shutdown()


class _DiscardSpans:
    def export(self, spans):
        from opentelemetry.sdk.trace.export import SpanExportResult

        return SpanExportResult.SUCCESS

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis=30000):
        return True


class TestLangfuseEntryPoints:
    def test_run_experiment(self, langfuse):
        result = langfuse.run_experiment(
            name="invoices",
            data=[{"input": "doc", "expected_output": GROUND_TRUTH}],
            task=lambda *, item, **kwargs: WRONG_AMOUNT,
            evaluators=[stickler_evaluator(Invoice)],
        )
        langfuse.flush()
        assert {e.name for e in result.item_results[0].evaluations} == NAMES
        assert set(langfuse.sent) == NAMES
        assert langfuse.sent["stickler.amount"] == 0.0

    def test_run_batched_evaluation(self, langfuse):
        # This path reads attributes off each result, so plain dicts, which
        # run_experiment accepts, fail here.
        def mapper(*, item, **kwargs):
            output = item.output
            if isinstance(output, str):
                output = json.loads(output)
            return EvaluatorInputs(
                input=None, output=output, expected_output=GROUND_TRUTH
            )

        run = langfuse.run_batched_evaluation
        scope = {"scope": "traces"} if "scope" in signature(run).parameters else {}
        result = run(
            mapper=mapper,
            evaluators=[stickler_evaluator(Invoice)],
            max_items=1,
            **scope,
        )
        langfuse.flush()
        assert result.total_items_failed == 0
        assert set(langfuse.sent) == NAMES
        assert langfuse.sent["stickler.amount"] == 0.0


def test_module_imports_without_langfuse():
    code = (
        "import sys; sys.modules['langfuse'] = None;"
        "from stickler.integrations.langfuse import stickler_evaluator;"
        "from pydantic import BaseModel;"
        "stickler_evaluator(type('M', (BaseModel,), {'__annotations__': {'a': int}}))"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
