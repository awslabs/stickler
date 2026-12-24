"""Contract tests for the MLflow integration (issue #372).

Pins the shape MLflow relies on: one numeric Feedback per top-level
field (a single dict-valued Feedback would lose every per-field
aggregate), overall/precision/recall/f1 feedback, confusion-matrix
rollup as JSON metadata, both expectations paths (dataset dict and
trace assessments keyed by expectation name), invalid predictions
scoring 0 instead of dropping out of the means, and the end-to-end
acceptance criteria: per-field metrics and result_df columns from
``mlflow.genai.evaluate``.

Skips cleanly without MLflow installed.
"""

import json
from typing import List

import pytest

pytest.importorskip("mlflow")

import mlflow  # noqa: E402
from pydantic import (  # noqa: E402
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    computed_field,
    field_validator,
)
from pydantic.alias_generators import to_camel  # noqa: E402

from stickler import (  # noqa: E402
    ComparableField,
    ExactComparator,
    LevenshteinComparator,
    NumericComparator,
    StructuredModel,
)
from stickler.integrations.mlflow import SticklerScorer  # noqa: E402


class LineItem(StructuredModel):
    product: str = ComparableField(comparator=LevenshteinComparator(), weight=1.0)
    quantity: int = ComparableField(weight=0.8)
    price: float = ComparableField(
        comparator=NumericComparator(tolerance=0.01), weight=1.2
    )


class Invoice(StructuredModel):
    shipment_id: str = ComparableField(comparator=ExactComparator(), weight=3.0)
    amount: float = ComparableField(
        comparator=NumericComparator(tolerance=0.01), weight=2.0
    )
    line_items: List[LineItem] = ComparableField(weight=2.0)


class PlainInvoice(BaseModel):
    """Required fields, so a missing one fails validation.

    ``Invoice`` is a ``StructuredModel``: since #810 an omitted
    ``ComparableField`` is scored on the fields present, not invalid,
    so the invalid-prediction cases use this plain model instead.
    """

    shipment_id: str
    amount: float
    line_items: List[dict]


GROUND_TRUTH = {
    "shipment_id": "SHP-2024-001",
    "amount": 1247.50,
    "line_items": [
        {"product": "Wireless Mouse", "quantity": 2, "price": 29.99},
        {"product": "USB Cable", "quantity": 5, "price": 12.99},
    ],
}

PREDICTION = {
    "shipment_id": "SHP-2024-001",
    "amount": 1247.495,
    "line_items": [
        {"product": "USB Cord", "quantity": 5, "price": 12.99},
        {"product": "Wireless Mouse", "quantity": 2, "price": 29.99},
    ],
}


def _by_name(feedback):
    return {item.name: item for item in feedback}


class TestSticklerScorer:
    def test_one_numeric_feedback_per_field(self):
        scorer = SticklerScorer(model=Invoice)
        feedback = scorer(outputs=PREDICTION, expectations=GROUND_TRUTH)
        by_name = _by_name(feedback)

        assert by_name["stickler/shipment_id"].value == 1.0
        assert by_name["stickler/amount"].value == 1.0
        assert by_name["stickler/line_items"].value == pytest.approx(0.9259, abs=1e-4)
        # Every value MLflow aggregates must be numeric, never a dict.
        assert all(isinstance(item.value, float) for item in feedback)

    def test_overall_and_derived_metrics(self):
        scorer = SticklerScorer(model=Invoice)
        by_name = _by_name(scorer(outputs=PREDICTION, expectations=GROUND_TRUTH))

        assert by_name["stickler/overall"].value == pytest.approx(0.9788, abs=1e-4)
        assert by_name["stickler/precision"].value == 1.0
        assert by_name["stickler/recall"].value == 1.0
        assert by_name["stickler/f1"].value == 1.0
        # No pass/fail verdict in v1: an empty prediction can clear the
        # match threshold on a sparse schema while recall is 0.
        assert "stickler/matched" not in by_name

    def test_confusion_matrix_rollup_in_metadata_as_json(self):
        scorer = SticklerScorer(model=Invoice)
        by_name = _by_name(scorer(outputs=PREDICTION, expectations=GROUND_TRUTH))

        metadata = by_name["stickler/overall"].metadata
        assert metadata is not None
        rollup = json.loads(metadata["confusion_matrix"])
        assert rollup["tp"] == 4
        assert rollup["fp"] == 0

    def test_plain_pydantic_model_is_accepted(self):
        class PlainInvoice(BaseModel):
            shipment_id: str
            amount: float

        scorer = SticklerScorer(model=PlainInvoice)
        by_name = _by_name(
            scorer(
                outputs={"shipment_id": "SHP-1", "amount": 10.0},
                expectations={"shipment_id": "SHP-1", "amount": 10.0},
            )
        )
        assert by_name["stickler/overall"].value == 1.0

    def test_trace_assessments_expectations_are_keyed_by_name(self):
        # When expectations come from assessments logged on a trace,
        # MLflow passes them keyed by expectation name rather than as
        # the ground-truth dict itself.
        scorer = SticklerScorer(model=Invoice, expectation_key="expected_invoice")
        by_name = _by_name(
            scorer(
                outputs=PREDICTION,
                expectations={"expected_invoice": GROUND_TRUTH},
            )
        )
        assert by_name["stickler/overall"].value == pytest.approx(0.9788, abs=1e-4)

    def test_missing_expectation_key_names_available_keys(self):
        scorer = SticklerScorer(model=Invoice, expectation_key="expected_invoice")
        with pytest.raises(KeyError, match="expected_invoice"):
            scorer(outputs=PREDICTION, expectations={"something_else": GROUND_TRUTH})

    def test_missing_expectations_is_a_clear_error(self):
        scorer = SticklerScorer(model=Invoice)
        with pytest.raises(ValueError, match="expectations"):
            scorer(outputs=PREDICTION, expectations=None)

    def test_precision_recall_f1_pinned_when_they_differ(self):
        # Prediction misses one of the two line items. Precision and
        # recall differ, so swapping ground truth and prediction (or
        # reporting recall as precision) fails here: swapped, precision
        # would be 0.75 and recall 1.0.
        missing_item = dict(
            GROUND_TRUTH,
            line_items=[{"product": "Wireless Mouse", "quantity": 2, "price": 29.99}],
        )
        by_name = _by_name(
            SticklerScorer(model=Invoice)(
                outputs=missing_item, expectations=GROUND_TRUTH
            )
        )
        assert by_name["stickler/precision"].value == pytest.approx(1.0)
        assert by_name["stickler/recall"].value == pytest.approx(0.75)
        assert by_name["stickler/f1"].value == pytest.approx(0.8571, abs=1e-4)

    def test_custom_name_prefixes_feedback_names(self):
        # Two scorers in one evaluate must not average into one metric.
        scorer = SticklerScorer(model=Invoice, name="invoice_check")
        by_name = _by_name(scorer(outputs=PREDICTION, expectations=GROUND_TRUTH))
        assert "invoice_check/shipment_id" in by_name
        assert "invoice_check/overall" in by_name
        assert not any(name.startswith("stickler/") for name in by_name)


class TestInvalidPredictionScoresZero:
    """A broken prediction is a wrong answer, not a missing row.

    Raising would make MLflow average only the rows that scored, so
    3 broken rows out of 4 still reported a mean of 1.0 (review on
    PR #822). Each invalid shape scores 0.0 per field instead.
    """

    @pytest.mark.parametrize(
        "outputs",
        [
            {"shipment_id": "SHP-2024-001"},  # missing fields
            '{"shipment_id": "SHP-2024-001", "amount": 1247.50}',  # JSON string
            dict(GROUND_TRUTH, amount="n/a"),  # wrong type
            {},  # empty prediction
            None,
        ],
    )
    def test_invalid_prediction_scores_zero_per_field(self, outputs):
        by_name = _by_name(
            SticklerScorer(model=PlainInvoice)(
                outputs=outputs, expectations=GROUND_TRUTH
            )
        )
        for field in ("shipment_id", "amount", "line_items"):
            assert by_name[f"stickler/{field}"].value == 0.0
        for metric in ("overall", "precision", "recall", "f1"):
            assert by_name[f"stickler/{metric}"].value == 0.0
        # The row stays explainable in the MLflow UI.
        overall = by_name["stickler/overall"]
        assert "prediction failed validation" in (overall.rationale or "")
        assert "prediction failed validation" in overall.metadata["error"]

    def test_invalid_ground_truth_still_raises(self):
        # Dataset errors must not be masked as model failures. A plain
        # model, so the missing required fields are still invalid: a
        # StructuredModel ground truth omitting a ComparableField is
        # scored since #810, not an error.
        scorer = SticklerScorer(model=PlainInvoice)
        with pytest.raises(ValidationError):
            scorer(outputs=PREDICTION, expectations={"shipment_id": "SHP-1"})


class TestEvaluateEndToEnd:
    def test_metrics_and_result_df_columns_per_field(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        mlflow.set_tracking_uri(f"file://{tmp_path}")
        mlflow.set_experiment("stickler-mlflow-contract")

        wrong_id = dict(PREDICTION, shipment_id="SHP-2024-999")
        data = [
            {"inputs": {"doc": 1}, "outputs": PREDICTION, "expectations": GROUND_TRUTH},
            {"inputs": {"doc": 2}, "outputs": wrong_id, "expectations": GROUND_TRUTH},
        ]
        result = mlflow.genai.evaluate(
            data=data, scorers=[SticklerScorer(model=Invoice)]
        )

        # One aggregated metric per field.
        assert result.metrics["stickler/shipment_id/mean"] == pytest.approx(0.5)
        assert result.metrics["stickler/amount/mean"] == pytest.approx(1.0)
        assert result.metrics["stickler/line_items/mean"] == pytest.approx(
            0.9259, abs=1e-4
        )
        assert result.metrics["stickler/overall/mean"] == pytest.approx(
            0.7646, abs=1e-4
        )

        # A field's score is its own result_df column.
        assert "stickler/shipment_id/value" in result.result_df.columns
        # Row order in result_df is not guaranteed across MLflow versions.
        assert sorted(result.result_df["stickler/shipment_id/value"]) == [0.0, 1.0]

    def test_invalid_rows_drag_the_mean_down(self, tmp_path, monkeypatch):
        # 1 correct row + 3 invalid rows: overall mean is 0.25, not
        # the 1.0 MLflow reported when invalid rows raised and dropped
        # out of the average.
        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        mlflow.set_tracking_uri(f"file://{tmp_path}")
        mlflow.set_experiment("stickler-mlflow-invalid-rows")

        data = [
            {
                "inputs": {"doc": 1},
                "outputs": GROUND_TRUTH,
                "expectations": GROUND_TRUTH,
            },
            {
                "inputs": {"doc": 2},
                "outputs": {"shipment_id": "SHP-2024-001"},
                "expectations": GROUND_TRUTH,
            },
            {
                "inputs": {"doc": 3},
                "outputs": '{"shipment_id": "SHP-2024-001"}',
                "expectations": GROUND_TRUTH,
            },
            {
                "inputs": {"doc": 4},
                "outputs": dict(GROUND_TRUTH, amount="n/a"),
                "expectations": GROUND_TRUTH,
            },
        ]
        result = mlflow.genai.evaluate(
            data=data, scorers=[SticklerScorer(model=PlainInvoice)]
        )
        assert result.metrics["stickler/overall/mean"] == pytest.approx(0.25)
        assert result.metrics["stickler/amount/mean"] == pytest.approx(0.25)


class TestAliasedAndComputedModels:
    """A correct prediction must not score 0 for its model's shape.

    Re-validating the prediction against the source class from its
    ``model_dump()`` broke all three shapes below (review on PR #822):
    the dump writes field names, not aliases; a ``mode="before"``
    validator ran a second time; and a computed field tripped
    ``extra="forbid"``.
    """

    def test_aliased_model_scores_a_correct_prediction(self):
        class Camel(BaseModel):
            model_config = ConfigDict(alias_generator=to_camel)

            shipment_id: str
            total_amount: float

        ground_truth = {"shipmentId": "SHP-1", "totalAmount": 10.0}
        scorer = SticklerScorer(model=Camel)
        for outputs in (dict(ground_truth), Camel(**ground_truth)):
            by_name = _by_name(scorer(outputs=outputs, expectations=ground_truth))
            assert by_name["stickler/shipment_id"].value == 1.0
            assert by_name["stickler/total_amount"].value == 1.0
            assert by_name["stickler/overall"].value == 1.0

    def test_aliased_structured_model_scores_a_correct_prediction(self):
        # Since #810 evaluate() compares a StructuredModel directly;
        # the scorer's validation must use the same conversion, or an
        # aliased StructuredModel scores 0 on an exact prediction
        # (review on PR #822).
        class Camel(StructuredModel):
            model_config = ConfigDict(alias_generator=to_camel)

            shipment_id: str = Field()
            total_amount: float = Field()

        ground_truth = {"shipmentId": "A", "totalAmount": 1.0}
        scorer = SticklerScorer(model=Camel)
        for outputs in (dict(ground_truth), Camel(**ground_truth)):
            by_name = _by_name(scorer(outputs=outputs, expectations=ground_truth))
            assert by_name["stickler/shipment_id"].value == 1.0
            assert by_name["stickler/total_amount"].value == 1.0
            assert by_name["stickler/overall"].value == 1.0

    def test_before_validator_runs_once(self):
        class Cents(BaseModel):
            amount: float

            @field_validator("amount", mode="before")
            @classmethod
            def _cents_to_dollars(cls, value):
                return value / 100

        by_name = _by_name(
            SticklerScorer(model=Cents)(
                outputs={"amount": 1050}, expectations={"amount": 1050}
            )
        )
        assert by_name["stickler/amount"].value == 1.0
        assert by_name["stickler/overall"].value == 1.0

    def test_computed_field_with_extra_forbid(self):
        class WithComputed(BaseModel):
            model_config = ConfigDict(extra="forbid")

            amount: float

            @computed_field
            @property
            def doubled(self) -> float:
                return self.amount * 2

        by_name = _by_name(
            SticklerScorer(model=WithComputed)(
                outputs={"amount": 10.0}, expectations={"amount": 10.0}
            )
        )
        assert by_name["stickler/overall"].value == 1.0

    def test_validator_bug_raises_instead_of_scoring_zero(self):
        # A TypeError inside the user's own validator is a bug in their
        # model, not a wrong prediction.
        class Buggy(BaseModel):
            amount: str

            @field_validator("amount", mode="before")
            @classmethod
            def _bug(cls, value):
                return value + 1

        with pytest.raises(TypeError):
            SticklerScorer(model=Buggy)(
                outputs={"amount": "10"}, expectations={"amount": "10"}
            )

    def test_both_invalid_scores_zero(self):
        # Pins the documented behaviour: the invalid-ground-truth raise
        # applies when the prediction itself is valid.
        by_name = _by_name(
            SticklerScorer(model=PlainInvoice)(
                outputs={}, expectations={"shipment_id": "SHP-1"}
            )
        )
        assert by_name["stickler/overall"].value == 0.0


class TestZeroFeedbackFieldSet:
    """Invalid rows report exactly the field set a valid row reports.

    A field missing from the zero feedback averages only the rows
    that scored -- the point-3 inflation, one field wide
    (self-review on PR #822).
    """

    def test_structured_exclude_true_field_scores_zero_on_invalid_row(self):
        # A StructuredModel exclude=True field is graded on valid
        # rows, so an invalid row must report it as 0 too.
        class Excl(StructuredModel):
            amount: float = ComparableField()
            secret: str = Field(exclude=True)

        scorer = SticklerScorer(model=Excl)
        ground_truth = {"amount": 1.0, "secret": "x"}
        valid = scorer(outputs=ground_truth, expectations=ground_truth)
        invalid = scorer(
            outputs={"amount": "n/a", "secret": "x"}, expectations=ground_truth
        )
        assert [item.name for item in invalid] == [item.name for item in valid]
        assert _by_name(invalid)["stickler/secret"].value == 0.0

    def test_plain_exclude_true_field_reported_by_neither_row(self):
        # Since #810 a plain model's exclude=True field is left out
        # of evaluation, so neither row reports it.
        class Excl(BaseModel):
            amount: float
            secret: str = Field(default="x", exclude=True)

        scorer = SticklerScorer(model=Excl)
        ground_truth = {"amount": 1.0, "secret": "x"}
        valid = scorer(outputs=ground_truth, expectations=ground_truth)
        invalid = scorer(outputs={}, expectations=ground_truth)
        assert [item.name for item in invalid] == [item.name for item in valid]
        assert "stickler/secret" not in _by_name(valid)

    def test_exclude_true_field_mean_dragged_down_end_to_end(
        self, tmp_path, monkeypatch
    ):
        # 1 correct + 1 invalid row: secret/mean is 0.5, not the 1.0
        # reported when the invalid row emitted no secret feedback.
        class Excl(StructuredModel):
            amount: float = ComparableField()
            secret: str = Field(exclude=True)

        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        mlflow.set_tracking_uri(f"file://{tmp_path}")
        mlflow.set_experiment("stickler-mlflow-exclude-field")

        ground_truth = {"amount": 1.0, "secret": "x"}
        data = [
            {
                "inputs": {"doc": 1},
                "outputs": ground_truth,
                "expectations": ground_truth,
            },
            {
                "inputs": {"doc": 2},
                "outputs": {"amount": "n/a", "secret": "x"},
                "expectations": ground_truth,
            },
        ]
        result = mlflow.genai.evaluate(data=data, scorers=[SticklerScorer(model=Excl)])
        assert result.metrics["stickler/secret/mean"] == pytest.approx(0.5)
        assert result.metrics["stickler/amount/mean"] == pytest.approx(0.5)
        assert result.metrics["stickler/overall/mean"] == pytest.approx(0.5)

    def test_decision_field_set_matches_asked_state(self):
        # A decision field whose ground truth is None was not asked:
        # a valid row omits it, so an invalid row must omit it too --
        # and must report it (as 0) when it was asked.
        from typing import Optional

        from stickler.decisions.primitives import Choice, Noul

        class Dec(StructuredModel):
            queue: Optional[str] = Choice(criteria=["billing", "sales"])
            urgent: Optional[bool] = Noul()
            amount: float = ComparableField()

        scorer = SticklerScorer(model=Dec)
        not_asked = {"queue": None, "urgent": None, "amount": 1.0}
        asked = {"queue": "billing", "urgent": True, "amount": 1.0}
        for ground_truth in (not_asked, asked):
            valid = scorer(outputs=ground_truth, expectations=ground_truth)
            invalid = scorer(outputs={"amount": "n/a"}, expectations=ground_truth)
            assert [item.name for item in invalid] == [item.name for item in valid]
        invalid_asked = _by_name(scorer(outputs={"amount": "n/a"}, expectations=asked))
        assert invalid_asked["stickler/queue"].value == 0.0
        assert invalid_asked["stickler/urgent"].value == 0.0

        # Aliased decision field: a dict ground truth is keyed by
        # alias, so reading it by field name reads "not asked" and the
        # invalid row omits the field, inflating its mean (review on
        # PR #822: 1.0 instead of 0.25).
        class DecAliased(StructuredModel):
            model_config = ConfigDict(alias_generator=to_camel)

            ticket_queue: str | None = Choice(criteria=["billing", "sales"])
            amount: float = ComparableField(alias="amount")

        aliased = SticklerScorer(model=DecAliased)
        asked_aliased = {"ticketQueue": "billing", "amount": 1.0}
        not_asked_aliased = {"amount": 1.0}
        for ground_truth in (asked_aliased, not_asked_aliased):
            valid = aliased(outputs=ground_truth, expectations=ground_truth)
            invalid = aliased(
                outputs={"ticketQueue": "billing", "amount": "n/a"},
                expectations=ground_truth,
            )
            assert [item.name for item in invalid] == [item.name for item in valid]
        invalid_aliased = _by_name(
            aliased(
                outputs={"ticketQueue": "billing", "amount": "n/a"},
                expectations=asked_aliased,
            )
        )
        assert invalid_aliased["stickler/ticket_queue"].value == 0.0


class TestReservedFieldNames:
    """A field named like a derived metric would blend two means."""

    @pytest.mark.parametrize("field", ["overall", "precision", "recall", "f1"])
    def test_reserved_field_name_rejected_at_construction(self, field):
        model = type(
            "Collide",
            (BaseModel,),
            {"__annotations__": {field: float, "amount": float}},
        )
        with pytest.raises(ValueError, match=field):
            SticklerScorer(model=model)

    def test_alias_workaround_scores_field_and_derived_separately(self):
        class Review(BaseModel):
            overall_rating: str = Field(alias="overall")
            title: str

        scorer = SticklerScorer(model=Review)
        feedback = _by_name(
            scorer(
                outputs={"overall": "zzzz", "title": "t"},
                expectations={"overall": "good", "title": "t"},
            )
        )
        assert feedback["stickler/overall_rating"].value == 0.0
        assert feedback["stickler/title"].value == 1.0
        assert feedback["stickler/overall"].value == pytest.approx(0.5)
