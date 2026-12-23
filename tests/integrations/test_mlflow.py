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
from pydantic import BaseModel  # noqa: E402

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
            SticklerScorer(model=Invoice)(outputs=outputs, expectations=GROUND_TRUTH)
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
        # Dataset errors must not be masked as model failures.
        scorer = SticklerScorer(model=Invoice)
        with pytest.raises(Exception):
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
            data=data, scorers=[SticklerScorer(model=Invoice)]
        )
        assert result.metrics["stickler/overall/mean"] == pytest.approx(0.25)
        assert result.metrics["stickler/amount/mean"] == pytest.approx(0.25)
