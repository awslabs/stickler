"""
Tests for bounding box mAP (Mean Average Precision) scoring.

Covers:
- BBoxIoUComparator: IoU math, format handling, NaN/inf and edge cases.
- class_key: list-index normalization for per-field-type grouping.
- MAPCalculator: GT/pred join by expected/actual key, real confidence-ranked
  Average Precision, coverage.
- Reordered list fields and FN rows (the join-correctness regression).
- BBoxMAPAccumulator: bulk accumulation, compute, state round-trip/merge,
  coexistence with ConfidenceAccumulator, JSONL round-trip.
- compare_with(add_bbox_metrics=True): single-document integration, the
  pre-extracted bbox maps, evaluator_format warning, empty-list coverage.

Bounding boxes ride on the underscore rich-value keys (_value / _bbox /
_confidence).
"""

import itertools
import json
import warnings
from fractions import Fraction
from typing import List, NamedTuple, Optional

import numpy as np
import pytest

from stickler.comparators import LevenshteinComparator, NumericComparator
from stickler.comparators.bbox import BBoxIoUComparator
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
    BulkStructuredModelEvaluator,
)
from stickler.structured_object_evaluator.models.bbox import (
    BBoxMAPAccumulator,
    BBoxObservation,
    MAPCalculator,
    class_key,
)
from stickler.structured_object_evaluator.models.comparable_field import (
    ComparableField,
)
from stickler.structured_object_evaluator.models.confidence.accumulator import (
    ConfidenceAccumulator,
)
from stickler.structured_object_evaluator.models.structured_model import (
    StructuredModel,
)

# ── Test models ──


class _Box(NamedTuple):
    x1: float
    y1: float
    x2: float
    y2: float


class _Pt(NamedTuple):
    x: float
    y: float


class _Corners(NamedTuple):
    top_left: _Pt
    bottom_right: _Pt


class DocumentField(StructuredModel):
    vendor_name: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.8
    )
    invoice_number: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.9
    )
    total_amount: Optional[float] = ComparableField(
        comparator=NumericComparator(), threshold=0.95
    )


class LineItem(StructuredModel):
    description: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.8
    )


class ItemizedInvoice(StructuredModel):
    items: List[LineItem] = ComparableField(weight=1.0)


# ══════════════════════════════════════════════════════════════════════
# BBoxIoUComparator
# ══════════════════════════════════════════════════════════════════════


class TestBBoxIoUComparator:
    def setup_method(self):
        self.cmp = BBoxIoUComparator(threshold=0.5)

    def test_identical_boxes_two_point(self):
        assert self.cmp.compare([[0, 0], [10, 10]], [[0, 0], [10, 10]]) == 1.0

    def test_identical_boxes_flat(self):
        assert self.cmp.compare([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0

    def test_mixed_formats(self):
        assert self.cmp.compare([[0, 0], [10, 10]], [0, 0, 10, 10]) == 1.0

    def test_no_overlap(self):
        assert self.cmp.compare([[0, 0], [5, 5]], [[10, 10], [20, 20]]) == 0.0

    def test_touching_edges(self):
        assert self.cmp.compare([[0, 0], [5, 5]], [[5, 0], [10, 5]]) == 0.0

    def test_partial_overlap(self):
        iou = self.cmp.compare([[0, 0], [10, 10]], [[5, 5], [15, 15]])
        assert abs(iou - 25 / 175) < 1e-6

    def test_one_box_inside_another(self):
        iou = self.cmp.compare([[0, 0], [20, 20]], [[5, 5], [10, 10]])
        assert abs(iou - 25 / 400) < 1e-6

    def test_reversed_coordinates(self):
        assert self.cmp.compare([[10, 10], [0, 0]], [[0, 0], [10, 10]]) == 1.0

    def test_both_none(self):
        assert self.cmp.compare(None, None) == 1.0

    def test_one_none(self):
        assert self.cmp.compare(None, [[0, 0], [10, 10]]) == 0.0
        assert self.cmp.compare([[0, 0], [10, 10]], None) == 0.0

    def test_invalid_format_returns_zero(self):
        assert self.cmp.compare("not a bbox", [[0, 0], [10, 10]]) == 0.0
        assert self.cmp.compare([[0, 0], [10, 10]], [1, 2, 3]) == 0.0
        assert self.cmp.compare(42, [[0, 0], [10, 10]]) == 0.0

    def test_empty_list_returns_zero(self):
        assert self.cmp.compare([], [[0, 0], [10, 10]]) == 0.0

    def test_zero_area_box(self):
        assert self.cmp.compare([[5, 5], [5, 5]], [[0, 0], [10, 10]]) == 0.0

    def test_nan_coordinates_score_zero(self):
        nan = float("nan")
        iou = self.cmp.compare([[0, 0], [nan, 10]], [[0, 0], [10, 10]])
        assert iou == 0.0

    def test_inf_coordinates_score_zero(self):
        inf = float("inf")
        iou = self.cmp.compare([0, 0, inf, 10], [0, 0, 10, 10])
        assert iou == 0.0

    def test_numpy_scalar_coordinates_flat(self):
        box = [np.int64(0), np.int64(0), np.int64(10), np.int64(10)]
        assert self.cmp.compare(box, [0, 0, 10, 10]) == 1.0
        box = list(np.array([0, 0, 10, 10], dtype=np.float32))
        assert self.cmp.compare(box, [0, 0, 10, 10]) == 1.0

    def test_numpy_array_boxes(self):
        assert self.cmp.compare(np.array([0, 0, 10, 10]), [0, 0, 10, 10]) == 1.0
        assert self.cmp.compare(np.array([[0, 0], [10, 10]]), [0, 0, 10, 10]) == 1.0
        assert self.cmp.compare(np.array([0, 0, 10]), [0, 0, 10, 10]) == 0.0

    def test_two_point_box_of_numpy_rows(self):
        box = [np.array([0, 0]), np.array([10, 10])]
        assert self.cmp.compare(box, [0, 0, 10, 10]) == 1.0
        box = (np.array([0.0, 0.0], dtype=np.float32), [10, 10])
        assert self.cmp.compare(box, [0, 0, 10, 10]) == 1.0
        assert self.cmp.compare([np.array([0, 0, 1]), [10, 10]], [0, 0, 10, 10]) == 0.0

    def test_datetime_coordinates_score_zero(self):
        gt = [0, 0, 100, 20]
        box = np.array(gt, dtype="datetime64[ns]")
        assert self.cmp.compare(gt, box) == 0.0
        assert self.cmp.compare(gt, list(box)) == 0.0
        assert self.cmp.compare(gt, [box[:2], box[2:]]) == 0.0
        assert self.cmp.compare(gt, np.array(gt, dtype="timedelta64[ns]")) == 0.0

    def test_flat_string_coordinates_score_zero(self):
        assert self.cmp.compare(["0", "0", "10", "10"], [0, 0, 10, 10]) == 0.0
        assert self.cmp.compare([0, 0, 10, 10], [0, "0", 10, 10]) == 0.0

    def test_coordinate_too_large_for_float_scores_zero(self):
        assert self.cmp.compare([0, 0, 10**400, 10], [0, 0, 10, 10]) == 0.0
        assert self.cmp.compare([[0, 0], [10**400, 10]], [0, 0, 10, 10]) == 0.0


# ══════════════════════════════════════════════════════════════════════
# class_key
# ══════════════════════════════════════════════════════════════════════


class TestClassKey:
    def test_flat_path_unchanged(self):
        assert class_key("vendor_name") == "vendor_name"

    def test_single_index_normalized(self):
        assert class_key("items[2].description") == "items[].description"

    def test_multiple_indices_normalized(self):
        assert class_key("a[0].b[3].c") == "a[].b[].c"


# ══════════════════════════════════════════════════════════════════════
# MAPCalculator — real Average Precision
# ══════════════════════════════════════════════════════════════════════


def _fc(*pairs):
    """field_comparisons rows from (expected_key, actual_key) pairs."""
    return [
        {"expected_key": e, "actual_key": a, "match": True, "score": 1.0}
        for e, a in pairs
    ]


class TestAveragePrecision:
    def test_all_correct_ap_is_one(self):
        calc = MAPCalculator(0.5)
        # detections are (confidence, iou); both clear the 0.5 threshold.
        assert calc._average_precision([(0.9, 0.9), (0.8, 0.8)], 2, 0.5) == 1.0

    def test_undefined_when_no_gt(self):
        calc = MAPCalculator(0.5)
        assert calc._average_precision([(0.9, 0.9)], 0, 0.5) is None

    def test_no_detections_is_zero(self):
        calc = MAPCalculator(0.5)
        assert calc._average_precision([], 2, 0.5) == 0.0

    def test_confidence_ranking_matters(self):
        """Same TP/FP counts, different ordering by confidence -> different AP."""
        calc = MAPCalculator(0.5)
        # TP (iou 0.9) ranked above FP (iou 0.0) vs. the reverse.
        tp_first = calc._average_precision([(0.9, 0.9), (0.6, 0.0)], 2, 0.5)
        fp_first = calc._average_precision([(0.9, 0.0), (0.6, 0.9)], 2, 0.5)
        # COCO 101-point values: 51/101 vs 25.5/101.
        assert tp_first == pytest.approx(51 / 101)
        assert fp_first == pytest.approx(25.5 / 101)
        assert tp_first > fp_first

    def test_multi_detection_envelope_interpolation(self):
        """Multi-detection curve where the precision envelope changes the result.

        Detections ranked by confidence: FP, TP, TP with num_gt=2.

            rank  label  tp fp  recall  precision
              1   FP     0  1    0.0     0.0
              2   TP     1  1    0.5     0.5
              3   TP     2  1    1.0     0.667

        COCO removes zig-zags (precision envelope) before sampling, lifting the
        precision at recall 0.5 to the later max of 0.667, so the 101-point mean
        is 2/3. Without the envelope (sklearn-style) the same curve gives
        7/12 ≈ 0.583, so this asserts the interpolation is actually applied.
        """
        calc = MAPCalculator(0.5)
        ap = calc._average_precision([(0.9, 0.0), (0.8, 0.9), (0.7, 0.8)], 2, 0.5)
        assert ap == pytest.approx(2 / 3)
        assert ap > 0.5833

    def test_larger_pr_curve(self):
        """A richer alternating curve, hand-derived against COCO 101-point.

        Detections ranked: TP, FP, TP, FP, TP with num_gt=3. After the envelope,
        precision is 1.0 up to recall 1/3, 2/3 up to recall 2/3, and 0.6 up to
        recall 1.0. Sampling at 101 recall points (34 / 33 / 34 split) gives:

            AP = (34*1.0 + 33*(2/3) + 34*0.6) / 101 ≈ 0.7564
        """
        calc = MAPCalculator(0.5)
        ap = calc._average_precision(
            [(0.9, 0.9), (0.8, 0.0), (0.7, 0.9), (0.6, 0.0), (0.5, 0.9)], 3, 0.5
        )
        assert ap == pytest.approx((34 + 33 * (2 / 3) + 34 * 0.6) / 101)

    def test_tied_confidences_share_one_point(self):
        """Three hits and one miss at one confidence: P = R = 3/4 in any order."""
        calc = MAPCalculator(0.5)
        detections = [(0.9, 0.9), (0.9, 0.9), (0.9, 0.9), (0.9, 0.0)]
        for order in itertools.permutations(detections):
            ap = calc._average_precision(list(order), 4, 0.5)
            assert ap == pytest.approx(0.75 * 76 / 101)

    def test_ties_below_a_distinct_confidence(self):
        """A miss tied with a hit counts against it, not against the hit above."""
        calc = MAPCalculator(0.5)
        hit_first = [(0.9, 0.9), (0.5, 0.9), (0.5, 0.0)]
        miss_first = [(0.9, 0.9), (0.5, 0.0), (0.5, 0.9)]
        expected = pytest.approx((51 + 50 * (2 / 3)) / 101)
        assert calc._average_precision(hit_first, 2, 0.5) == expected
        assert calc._average_precision(miss_first, 2, 0.5) == expected


class TestMAPCalculator:
    def test_bboxes_from_extras(self):
        extras = {
            "vendor_name": {"_bbox": [[0, 0], [10, 10]]},
            "invoice_number": {"_confidence": 0.9},
        }
        assert MAPCalculator.bboxes_from_extras(extras) == {
            "vendor_name": [[0, 0], [10, 10]]
        }

    def test_perfect_match(self):
        calc = MAPCalculator(0.5)
        fc = _fc(("vendor_name", "vendor_name"), ("invoice_number", "invoice_number"))
        gt = {
            "vendor_name": [[0, 0], [100, 20]],
            "invoice_number": [[0, 25], [100, 45]],
        }
        ex = calc.extract_from_dicts(fc, gt, dict(gt), {})
        metrics = calc.compute_metrics(
            ex.keyed_pairs, ex.fields_with_bbox, ex.fields_total
        )
        assert metrics["mean_ap"] == 1.0
        assert metrics["coverage"]["fields_with_bbox"] == 2
        assert metrics["coverage"]["fields_total"] == 2

    def test_one_hit_one_miss(self):
        calc = MAPCalculator(0.5)
        fc = _fc(("vendor_name", "vendor_name"), ("invoice_number", "invoice_number"))
        gt = {
            "vendor_name": [[0, 0], [100, 20]],
            "invoice_number": [[0, 25], [100, 45]],
        }
        pred = {
            "vendor_name": [[0, 0], [100, 20]],
            "invoice_number": [[200, 200], [300, 220]],
        }
        ex = calc.extract_from_dicts(fc, gt, pred, {})
        metrics = calc.compute_metrics(
            ex.keyed_pairs, ex.fields_with_bbox, ex.fields_total
        )
        # vendor AP 1.0, invoice AP 0.0 -> mean 0.5
        assert metrics["mean_ap"] == 0.5
        assert metrics["fields"]["vendor_name"]["ap"] == 1.0
        assert metrics["fields"]["invoice_number"]["ap"] == 0.0

    def test_fn_row_records_miss(self):
        """A GT box the prediction missed (actual_key None) is a recall miss."""
        calc = MAPCalculator(0.5)
        fc = [
            {"expected_key": "vendor_name", "actual_key": "vendor_name", "match": True},
            {"expected_key": "invoice_number", "actual_key": None, "match": False},
        ]
        gt = {
            "vendor_name": [[0, 0], [100, 20]],
            "invoice_number": [[0, 25], [100, 45]],
        }
        pred = {"vendor_name": [[0, 0], [100, 20]]}
        ex = calc.extract_from_dicts(fc, gt, pred, {})
        metrics = calc.compute_metrics(
            ex.keyed_pairs, ex.fields_with_bbox, ex.fields_total
        )
        assert ex.fields_with_bbox == 2
        assert metrics["fields"]["invoice_number"]["num_gt"] == 1
        assert metrics["fields"]["invoice_number"]["num_detections"] == 0
        assert metrics["fields"]["invoice_number"]["ap"] == 0.0

    def test_object_level_fn_row_coverage_stays_consistent(self):
        """An object-level FN row hiding several nested GT boxes must count each
        missed box toward both fields_with_bbox and fields_total, so the coverage
        ratio cannot exceed 1.0."""
        calc = MAPCalculator(0.5)
        # item[0] matched; item[1] missing entirely (object-level FN row) while
        # carrying two nested GT boxes.
        fc = [
            {
                "expected_key": "items[0].description",
                "actual_key": "items[0].description",
                "match": True,
            },
            {
                "expected_key": "items[0].amount",
                "actual_key": "items[0].amount",
                "match": True,
            },
            {"expected_key": "items[1]", "actual_key": None, "match": False},
        ]
        gt = {
            "items[0].description": [[0, 0], [10, 10]],
            "items[0].amount": [[0, 10], [10, 20]],
            "items[1].description": [[0, 20], [10, 30]],
            "items[1].amount": [[0, 30], [10, 40]],
        }
        pred = {
            "items[0].description": [[0, 0], [10, 10]],
            "items[0].amount": [[0, 10], [10, 20]],
        }
        ex = calc.extract_from_dicts(fc, gt, pred, {})
        metrics = calc.compute_metrics(
            ex.keyed_pairs, ex.fields_with_bbox, ex.fields_total
        )
        cov = metrics["coverage"]
        # 4 GT boxes total, all carried a bbox; every one of them counts toward
        # both numerator and denominator.
        assert cov["fields_with_bbox"] == 4
        assert cov["fields_total"] == 4
        assert cov["ratio"] == 1.0
        # The two missed boxes still deflate recall on their field-types.
        assert metrics["fields"]["items[].description"]["num_gt"] == 2
        assert metrics["fields"]["items[].description"]["num_detections"] == 1
        assert metrics["fields"]["items[].amount"]["num_gt"] == 2
        assert metrics["fields"]["items[].amount"]["num_detections"] == 1

    def test_no_gt_field_skipped_but_counted(self):
        calc = MAPCalculator(0.5)
        fc = _fc(("vendor_name", "vendor_name"), ("invoice_number", "invoice_number"))
        gt = {"vendor_name": [[0, 0], [100, 20]]}  # no GT for invoice_number
        pred = {
            "vendor_name": [[0, 0], [100, 20]],
            "invoice_number": [[0, 25], [100, 45]],
        }
        ex = calc.extract_from_dicts(fc, gt, pred, {})
        metrics = calc.compute_metrics(
            ex.keyed_pairs, ex.fields_with_bbox, ex.fields_total
        )
        # invoice_number has a spurious prediction (no GT) -> FP, num_gt 0 -> AP None
        assert metrics["fields"]["invoice_number"]["num_gt"] == 0
        assert metrics["fields"]["invoice_number"]["ap"] is None
        # mean_ap only averages fields with GT boxes
        assert metrics["mean_ap"] == 1.0

    def test_no_bbox_data_returns_none(self):
        calc = MAPCalculator(0.5)
        fc = _fc(("vendor_name", "vendor_name"))
        ex = calc.extract_from_dicts(fc, {}, {}, {})
        metrics = calc.compute_metrics(
            ex.keyed_pairs, ex.fields_with_bbox, ex.fields_total
        )
        assert metrics["mean_ap"] is None
        assert metrics["coverage"]["fields_with_bbox"] == 0
        assert metrics["coverage"]["fields_total"] == 1

    def test_threshold_changes_classification(self):
        # IoU = 5000/15000 ≈ 0.333
        fc = _fc(("vendor_name", "vendor_name"))
        gt = {"vendor_name": [[0, 0], [100, 100]]}
        pred = {"vendor_name": [[50, 0], [150, 100]]}

        strict = MAPCalculator(0.5)
        ex = strict.extract_from_dicts(fc, gt, pred, {})
        assert strict.compute_metrics(ex.keyed_pairs, 1, 1)["mean_ap"] == 0.0

        lenient = MAPCalculator(0.3)
        ex = lenient.extract_from_dicts(fc, gt, pred, {})
        assert lenient.compute_metrics(ex.keyed_pairs, 1, 1)["mean_ap"] == 1.0

    def test_extract_raises_without_field_comparisons(self):
        calc = MAPCalculator()
        gt = DocumentField.from_json(
            {"vendor_name": {"_value": "A", "_bbox": [[0, 0], [1, 1]]}}
        )
        with pytest.raises(ValueError, match="No field comparisons"):
            calc.extract({"field_comparisons": []}, gt, gt)

    def test_multi_threshold_averaging_and_map_50_75(self):
        """Default COCO IoU range: mean_ap averages over thresholds; map_50/75.

        A single detection with IoU exactly 0.7 is a TP at thresholds
        0.50-0.70 (5 of the 10 COCO thresholds) and an FP at 0.75-0.95. With
        one GT box, AP is 1.0 where it's a TP and 0.0 where it's an FP, so:

            mean_ap = 5/10 = 0.5,  map_50 = 1.0,  map_75 = 0.0
        """
        calc = MAPCalculator()  # COCO default (0.50 ... 0.95)
        assert calc.iou_thresholds == tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
        obs = [BBoxObservation(has_gt=True, has_pred=True, iou=0.7, confidence=0.9)]
        m = calc.compute_metrics({"field": obs}, fields_with_bbox=1, fields_total=1)
        assert m["map_50"] == 1.0
        assert m["map_75"] == 0.0
        assert m["mean_ap"] == pytest.approx(0.5)
        assert m["fields"]["field"]["ap_50"] == 1.0
        assert m["fields"]["field"]["ap_75"] == 0.0
        assert m["fields"]["field"]["ap"] == pytest.approx(0.5)

    def test_single_threshold_has_no_map_75(self):
        calc = MAPCalculator(0.5)
        obs = [BBoxObservation(has_gt=True, has_pred=True, iou=0.9, confidence=0.9)]
        m = calc.compute_metrics({"field": obs}, 1, 1)
        assert m["iou_thresholds"] == [0.5]
        assert m["map_50"] == 1.0
        assert m["map_75"] is None
        assert m["mean_ap"] == 1.0


# ══════════════════════════════════════════════════════════════════════
# Reordered list fields — the join-correctness regression (B1)
# ══════════════════════════════════════════════════════════════════════


class TestListFieldJoin:
    def _itemized(self, order):
        """Build an ItemizedInvoice with items in the given description order."""
        bbox = {
            "Apple": [[0, 0], [10, 10]],
            "Banana": [[0, 20], [10, 30]],
            "Cherry": [[0, 40], [10, 50]],
        }
        return ItemizedInvoice.from_json(
            {
                "items": [
                    {"description": {"_value": d, "_bbox": bbox[d], "_confidence": 0.9}}
                    for d in order
                ]
            }
        )

    def test_reordered_items_score_correctly(self):
        """Reordered-but-matching list items must score mAP 1.0, not 0.0."""
        gt = self._itemized(["Apple", "Banana", "Cherry"])
        pred = self._itemized(["Cherry", "Banana", "Apple"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = gt.compare_with(
                pred, add_bbox_metrics=True, document_field_comparisons=True
            )
        bm = result["bbox_metrics"]
        # All three items localize perfectly under the index-normalized class.
        assert "items[].description" in bm["fields"]
        assert bm["fields"]["items[].description"]["num_gt"] == 3
        assert bm["mean_ap"] == 1.0

    def test_missing_item_records_recall_miss(self):
        gt = self._itemized(["Apple", "Banana"])
        pred = self._itemized(["Apple"])  # Banana missing entirely
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = gt.compare_with(
                pred, add_bbox_metrics=True, document_field_comparisons=True
            )
        field = result["bbox_metrics"]["fields"]["items[].description"]
        assert field["num_gt"] == 2
        assert field["num_detections"] == 1
        # 1 TP out of 2 GT, single detection. Under COCO 101-point sampling this
        # is 51/101 at every IoU threshold (the detection has IoU 1.0), so the
        # averaged mean_ap is 51/101 ≈ 0.505 rather than an exact 0.5.
        assert result["bbox_metrics"]["mean_ap"] == pytest.approx(51 / 101)

    @staticmethod
    def _cells(*cells):
        """An ItemizedInvoice from ``(text, row on the page, confidence)`` cells."""
        return ItemizedInvoice.from_json(
            {
                "items": [
                    {
                        "description": {
                            "_value": text,
                            "_bbox": [[0, 20 * row], [10, 20 * row + 10]],
                            "_confidence": confidence,
                        }
                    }
                    for text, row, confidence in cells
                ]
            }
        )

    @staticmethod
    def _bulk(gt, pred):
        evaluator = BulkStructuredModelEvaluator(accumulators=[BBoxMAPAccumulator()])
        evaluator.update(gt, pred)
        return evaluator.compute().accumulator_metrics["bbox_map_metrics"]

    def test_extra_items_are_false_positives(self):
        """An invented item's boxes are ranked with the rest, at their confidence."""
        gt = self._cells(("Apple", 0, 1.0), ("Banana", 1, 1.0))
        pred = self._cells(
            ("Apple", 0, 0.5),
            ("Banana", 1, 0.5),
            ("zzzz", 7, 0.9),
            ("qqqq", 8, 0.9),
        )
        metrics = self._bulk(gt, pred)
        field = metrics["fields"]["items[].description"]
        assert (field["num_gt"], field["num_detections"]) == (2, 4)
        # Both false positives rank first, so precision reaches 2/4 at best.
        assert metrics["mean_ap"] == pytest.approx(0.5)

    def test_items_predicted_for_an_empty_list_are_false_positives(self):
        metrics = self._bulk(self._cells(), self._cells(("zzzz", 7, 0.9)))
        field = metrics["fields"]["items[].description"]
        assert (field["num_gt"], field["num_detections"]) == (0, 1)

    @pytest.mark.parametrize(("row", "mean_ap"), [(1, 1.0), (7, 51 / 101)])
    def test_pair_below_match_threshold_is_scored_on_its_boxes(self, row, mean_ap):
        """A misread item counts, as a hit only where its box is."""
        gt = self._cells(("Apple", 0, 1.0), ("Banana", 1, 1.0))
        pred = self._cells(("Apple", 0, 0.9), ("zzzz", row, 0.8))
        metrics = self._bulk(gt, pred)
        field = metrics["fields"]["items[].description"]
        assert (field["num_gt"], field["num_detections"]) == (2, 2)
        assert metrics["mean_ap"] == pytest.approx(mean_ap)
        assert metrics["coverage"]["fields_total"] == 2

    @pytest.mark.parametrize("recipient", ["Jane Smith", "Warehouse 9"])
    @pytest.mark.parametrize(
        ("rows", "ap"),
        [
            ([1, 2, 3, 4], 1.0),
            ([4, 3, 2, 1], 1.0),
            # Three of the four boxes are found, so recall stops at 0.75.
            ([2, 3, 4], 76 / 101),
        ],
    )
    def test_nested_list_order_does_not_matter(self, recipient, rows, ap):
        """Exact boxes are hits in any order, also when their item is misread."""

        class Line(StructuredModel):
            sku: str = ComparableField()

        class Shipment(StructuredModel):
            match_threshold = 0.7
            recipient: str = ComparableField(threshold=0.7, weight=5)
            lines: List[Line] = ComparableField()

        class Order(StructuredModel):
            shipments: List[Shipment] = ComparableField()

        def cell(text, row, confidence):
            return {
                "_value": text,
                "_bbox": [[0, 20 * row], [50, 20 * row + 10]],
                "_confidence": confidence,
            }

        def order(recipient, rows):
            lines = [{"sku": cell(f"{row}" * 4, row, row / 10)} for row in rows]
            shipment = {"recipient": cell(recipient, 0, 0.9), "lines": lines}
            return Order.from_json({"shipments": [shipment]})

        evaluator = BulkStructuredModelEvaluator(accumulators=[BBoxMAPAccumulator()])
        evaluator.update(order("Jane Smith", [1, 2, 3, 4]), order(recipient, rows))
        metrics = evaluator.compute().accumulator_metrics["bbox_map_metrics"]
        field = metrics["fields"]["shipments[].lines[].sku"]
        assert (field["num_gt"], field["num_detections"]) == (4, len(rows))
        assert field["ap"] == pytest.approx(ap)

    def test_nested_boxes_keep_their_own_confidence(self):
        """A box is ranked by its own confidence, not by that of its GT's index."""
        near, far = [0, 0, 10, 10], [0, 50, 10, 60]
        wrong = [0, 90, 10, 100]
        result = MAPCalculator().extract_from_dicts(
            [{"expected_key": "items[0]", "actual_key": "items[2]"}],
            {"items[0].subs[0].x": near, "items[0].subs[1].x": far},
            {"items[2].subs[0].x": wrong, "items[2].subs[1].x": near},
            {"items[2].subs[0].x": 0.2, "items[2].subs[1].x": 0.8},
        )
        pairs = result.keyed_pairs["items[].subs[].x"]
        assert [(o.iou, o.confidence) for o in pairs] == [(1.0, 0.8), (0.0, 0.2)]
        assert (result.fields_with_bbox, result.fields_total) == (2, 2)

    def test_nested_object_missing_on_one_side(self):
        class Order(StructuredModel):
            item: Optional[LineItem] = ComparableField(default=None)

        with_item = Order.from_json(
            {"item": {"description": {"_value": "Apple", "_bbox": [0, 0, 10, 10]}}}
        )
        without = Order.from_json({"item": None})

        missed = self._bulk(with_item, without)["fields"]["item.description"]
        invented = self._bulk(without, with_item)["fields"]["item.description"]
        assert (missed["num_gt"], missed["num_detections"]) == (1, 0)
        assert (invented["num_gt"], invented["num_detections"]) == (0, 1)


# ══════════════════════════════════════════════════════════════════════
# BBoxMAPAccumulator
# ══════════════════════════════════════════════════════════════════════


def _gt_pred_pair():
    gt = DocumentField.from_json(
        {
            "vendor_name": {"_value": "Acme", "_bbox": [[0, 0], [100, 20]]},
            "invoice_number": {"_value": "INV-001", "_bbox": [[0, 25], [100, 45]]},
        }
    )
    pred = DocumentField.from_json(
        {
            "vendor_name": {
                "_value": "Acme",
                "_bbox": [[0, 0], [100, 20]],  # hit
                "_confidence": 0.9,
            },
            "invoice_number": {
                "_value": "INV-001",
                "_bbox": [[200, 200], [300, 220]],  # miss
                "_confidence": 0.8,
            },
        }
    )
    return gt, pred


class TestBBoxMAPAccumulator:
    def test_name(self):
        assert BBoxMAPAccumulator().name == "bbox_map_metrics"

    def test_empty_compute_is_none(self):
        assert BBoxMAPAccumulator().compute() is None

    def test_accumulate_and_compute(self):
        gt, pred = _gt_pred_pair()
        result = gt.compare_with(pred, document_field_comparisons=True)
        acc = BBoxMAPAccumulator(0.5)
        acc.accumulate(result, result.get("prediction_raw"))
        metrics = acc.compute()
        assert metrics["mean_ap"] == 0.5
        assert metrics["coverage"]["fields_with_bbox"] == 2
        assert metrics["coverage"]["fields_total"] == 3

    def test_accumulate_across_documents(self):
        gt, pred = _gt_pred_pair()
        result = gt.compare_with(pred, document_field_comparisons=True)
        acc = BBoxMAPAccumulator(0.5)
        for _ in range(3):
            acc.accumulate(result, result.get("prediction_raw"))
        metrics = acc.compute()
        assert metrics["mean_ap"] == 0.5
        assert metrics["coverage"]["fields_total"] == 9

    def test_no_field_comparisons_with_prediction_raw_warns(self):
        acc = BBoxMAPAccumulator()
        with pytest.warns(UserWarning, match="document_field_comparisons"):
            acc.accumulate({"field_comparisons": []}, {"vendor_name": "x"})
        assert acc.compute() is None

    def test_reset(self):
        gt, pred = _gt_pred_pair()
        result = gt.compare_with(pred, document_field_comparisons=True)
        acc = BBoxMAPAccumulator()
        acc.accumulate(result, result.get("prediction_raw"))
        acc.reset()
        assert acc.compute() is None

    def test_state_round_trip(self):
        gt, pred = _gt_pred_pair()
        result = gt.compare_with(pred, document_field_comparisons=True)
        acc = BBoxMAPAccumulator(0.5)
        acc.accumulate(result, result.get("prediction_raw"))

        restored = BBoxMAPAccumulator(0.5)
        restored.load_state(acc.get_state())
        # Assert against the known value, not just equality of two computeds.
        assert restored.compute()["mean_ap"] == 0.5
        assert restored.compute()["coverage"]["fields_total"] == 3

    def test_merge_state(self):
        gt, pred = _gt_pred_pair()
        result = gt.compare_with(pred, document_field_comparisons=True)
        acc = BBoxMAPAccumulator(0.5)
        acc.accumulate(result, result.get("prediction_raw"))
        state = acc.get_state()

        merged = BBoxMAPAccumulator(0.5)
        merged.merge_state(state)
        merged.merge_state(state)
        metrics = merged.compute()
        assert metrics["coverage"]["fields_total"] == 6
        assert metrics["mean_ap"] == 0.5

    def test_get_state_observations_serializable(self):
        gt, pred = _gt_pred_pair()
        result = gt.compare_with(pred, document_field_comparisons=True)
        acc = BBoxMAPAccumulator()
        acc.accumulate(result, result.get("prediction_raw"))
        state = acc.get_state()
        for obs in state["keyed_bbox_pairs"].values():
            for o in obs:
                assert set(o.keys()) == {"has_gt", "has_pred", "iou", "confidence"}
                assert isinstance(BBoxObservation(**o), BBoxObservation)


# ══════════════════════════════════════════════════════════════════════
# Bulk evaluator integration
# ══════════════════════════════════════════════════════════════════════


class TestBulkIntegration:
    def test_bulk_bbox_map_metrics(self):
        gt, pred = _gt_pred_pair()
        evaluator = BulkStructuredModelEvaluator(accumulators=[BBoxMAPAccumulator(0.5)])
        for _ in range(3):
            evaluator.update(gt, pred)
        proc = evaluator.compute()
        bm = proc.accumulator_metrics["bbox_map_metrics"]
        assert bm["mean_ap"] == 0.5
        assert bm["coverage"]["fields_total"] == 9

    @pytest.mark.parametrize("confidence", [{}, {"_confidence": 0.9}])
    def test_document_order_does_not_change_map(self, confidence):
        """Boxes with no confidence, or one shared by all, have no ranking."""
        right, wrong = [[10, 20], [200, 50]], [[400, 400], [500, 420]]

        def item(box, **extra):
            value = {"_value": "Widget", "_bbox": box, **extra}
            return LineItem.from_json({"description": value})

        def score(boxes):
            evaluator = BulkStructuredModelEvaluator(
                accumulators=[BBoxMAPAccumulator()]
            )
            for box in boxes:
                evaluator.update(item(right), item(box, **confidence))
            return evaluator.compute().accumulator_metrics["bbox_map_metrics"]

        wrong_first = score([wrong, right, right, right])
        assert wrong_first["mean_ap"] == pytest.approx(0.75 * 76 / 101)
        assert score([right, right, right, wrong]) == wrong_first

    def test_bbox_and_confidence_accumulators_coexist(self):
        gt, pred = _gt_pred_pair()
        evaluator = BulkStructuredModelEvaluator(
            accumulators=[ConfidenceAccumulator(), BBoxMAPAccumulator(0.5)]
        )
        for _ in range(2):
            evaluator.update(gt, pred)
        metrics = evaluator.compute().accumulator_metrics
        assert "confidence_metrics" in metrics
        assert "bbox_map_metrics" in metrics
        assert metrics["bbox_map_metrics"]["mean_ap"] == 0.5

    def test_jsonl_round_trip_parity(self, tmp_path):
        """update_from_comparison_result reproduces the update() metrics."""
        gt, pred = _gt_pred_pair()
        result = gt.compare_with(
            pred,
            include_confusion_matrix=True,
            document_field_comparisons=True,
        )

        from_update = BulkStructuredModelEvaluator(
            accumulators=[BBoxMAPAccumulator(0.5)]
        )
        from_update.update(gt, pred)
        expected = from_update.compute().accumulator_metrics["bbox_map_metrics"]

        from_jsonl = BulkStructuredModelEvaluator(
            accumulators=[BBoxMAPAccumulator(0.5)]
        )
        from_jsonl.update_from_comparison_result(result, doc_id="d1")
        got = from_jsonl.compute().accumulator_metrics["bbox_map_metrics"]

        assert got["mean_ap"] == expected["mean_ap"]
        assert got["coverage"] == expected["coverage"]

    @pytest.mark.parametrize(
        "pred_bbox",
        [
            list(np.array([0, 0, 100, 20])),
            list(np.array([0, 0, 100, 20], dtype=np.float32)),
            np.array([0, 0, 100, 20]),
            np.array([[0, 0], [100, 20]]),
            [np.array([0, 0]), np.array([100, 20])],
            _Box(0, 0, 100, 20),
            [_Pt(0, 0), _Pt(100, 20)],
            _Corners(_Pt(0, 0), _Pt(100, 20)),
        ],
        ids=[
            "flat-int64",
            "flat-float32",
            "array-flat",
            "array-two-point",
            "list-of-rows",
            "namedtuple-flat",
            "namedtuple-points",
            "namedtuple-corners",
        ],
    )
    def test_jsonl_replay_parity_numpy_bbox(self, tmp_path, pred_bbox):
        """A NumPy box replayed from the JSONL scores as it did in update()."""
        gt = DocumentField.from_json(
            {"vendor_name": {"_value": "Acme", "_bbox": [0, 0, 100, 20]}}
        )
        pred = DocumentField.from_json(
            {
                "vendor_name": {
                    "_value": "Acme",
                    "_bbox": pred_bbox,
                    "_confidence": 0.9,
                }
            }
        )
        jsonl = tmp_path / "results.jsonl"

        direct = BulkStructuredModelEvaluator(
            DocumentField,
            individual_results_jsonl=str(jsonl),
            accumulators=[BBoxMAPAccumulator(0.5)],
        )
        direct.update(gt, pred, "d1")
        expected = direct.compute().accumulator_metrics["bbox_map_metrics"]
        direct.close()

        record = json.loads(jsonl.read_text().splitlines()[0])
        replay = BulkStructuredModelEvaluator(
            DocumentField, accumulators=[BBoxMAPAccumulator(0.5)]
        )
        replay.update_from_comparison_result(record["comparison_result"], "d1")
        got = replay.compute().accumulator_metrics["bbox_map_metrics"]

        assert expected["mean_ap"] == 1.0
        assert got["mean_ap"] == expected["mean_ap"]
        assert got["coverage"] == expected["coverage"]

    def test_bbox_maps_hold_builtin_numbers(self):
        extras = {
            "a": {"_bbox": [np.longdouble(0), np.longdouble(0), 10, 10]},
            "b": {"_bbox": [Fraction(0), Fraction(1, 2), 10, 10]},
            "c": {"_bbox": np.array([[0, 0], [10, 10]], dtype=np.int32)},
        }
        bboxes = MAPCalculator.bboxes_from_extras(extras)
        assert bboxes == {
            "a": [0.0, 0.0, 10, 10],
            "b": [0.0, 0.5, 10, 10],
            "c": [[0, 0], [10, 10]],
        }
        for box in bboxes.values():
            flat = box[0] + box[1] if isinstance(box[0], list) else box
            assert all(type(v) in (int, float) for v in flat)
        json.dumps(bboxes)

    @pytest.mark.parametrize("as_list", [False, True], ids=["array", "list"])
    def test_datetime_bbox_scores_zero_in_bulk(self, as_list):
        gt_box = [0, 0, 100, 20]
        box = np.array(gt_box, dtype="datetime64[ns]")
        gt = DocumentField.from_json(
            {"vendor_name": {"_value": "Acme", "_bbox": gt_box}}
        )
        pred = DocumentField.from_json(
            {
                "vendor_name": {
                    "_value": "Acme",
                    "_bbox": list(box) if as_list else box,
                    "_confidence": 0.9,
                }
            }
        )
        evaluator = BulkStructuredModelEvaluator(
            DocumentField, accumulators=[BBoxMAPAccumulator(0.5)]
        )
        evaluator.update(gt, pred, "d1")
        metrics = evaluator.compute().accumulator_metrics["bbox_map_metrics"]
        assert metrics["mean_ap"] == 0.0

    def test_bbox_too_large_for_float_does_not_break_compare_with(self):
        gt = DocumentField.from_json(
            {"vendor_name": {"_value": "Acme", "_bbox": [0, 0, 100, 20]}}
        )
        pred = DocumentField.from_json(
            {
                "vendor_name": {
                    "_value": "Acme",
                    "_bbox": [0, 0, Fraction(10**400), 20],
                    "_confidence": 0.9,
                }
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = gt.compare_with(
                pred, add_bbox_metrics=True, document_field_comparisons=True
            )
        assert result["bbox_metrics"]["mean_ap"] == 0.0


# ══════════════════════════════════════════════════════════════════════
# compare_with(add_bbox_metrics=True) single-document path
# ══════════════════════════════════════════════════════════════════════


class TestCompareWithBBoxMetrics:
    def test_pre_extracted_bbox_maps_present(self):
        gt, pred = _gt_pred_pair()
        result = gt.compare_with(pred, document_field_comparisons=True)
        assert result["ground_truth_bboxes"] == {
            "vendor_name": [[0, 0], [100, 20]],
            "invoice_number": [[0, 25], [100, 45]],
        }
        assert result["prediction_bboxes"] == {
            "vendor_name": [[0, 0], [100, 20]],
            "invoice_number": [[200, 200], [300, 220]],
        }

    def test_add_bbox_metrics_single_doc(self):
        gt, pred = _gt_pred_pair()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = gt.compare_with(
                pred, add_bbox_metrics=True, document_field_comparisons=True
            )
        assert result["bbox_metrics"]["mean_ap"] == 0.5

    def test_add_bbox_metrics_auto_enables_field_comparisons(self):
        gt = DocumentField.from_json(
            {"vendor_name": {"_value": "Acme", "_bbox": [[0, 0], [100, 20]]}}
        )
        pred = DocumentField.from_json(
            {
                "vendor_name": {
                    "_value": "Acme",
                    "_bbox": [[0, 0], [100, 20]],
                    "_confidence": 0.9,
                }
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = gt.compare_with(pred, add_bbox_metrics=True)
        assert result["bbox_metrics"]["mean_ap"] == 1.0

    def test_add_bbox_metrics_emits_warning(self):
        gt, pred = _gt_pred_pair()
        with pytest.warns(UserWarning, match="Single-document mAP"):
            gt.compare_with(
                pred, add_bbox_metrics=True, document_field_comparisons=True
            )

    def test_evaluator_format_warns_and_drops_metrics(self):
        gt, pred = _gt_pred_pair()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = gt.compare_with(
                pred,
                add_bbox_metrics=True,
                evaluator_format=True,
                document_field_comparisons=True,
            )
        assert any("evaluator_format=True" in str(w.message) for w in caught)
        # evaluator format rebuilds from a fixed key set; bbox_metrics is dropped.
        assert "bbox_metrics" not in result

    def test_empty_field_comparisons_is_coverage_only(self):
        """A model whose only list field is empty on both sides must not raise."""
        gt = ItemizedInvoice.from_json({"items": []})
        pred = ItemizedInvoice.from_json({"items": []})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = gt.compare_with(
                pred, add_bbox_metrics=True, document_field_comparisons=True
            )
        assert result["bbox_metrics"]["mean_ap"] is None
        assert result["bbox_metrics"]["coverage"]["fields_with_bbox"] == 0

    def test_flat_bbox_format_single_doc(self):
        gt = DocumentField.from_json(
            {"vendor_name": {"_value": "Acme", "_bbox": [0, 0, 100, 20]}}
        )
        pred = DocumentField.from_json(
            {
                "vendor_name": {
                    "_value": "Acme",
                    "_bbox": [0, 0, 100, 20],
                    "_confidence": 0.9,
                }
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = gt.compare_with(
                pred, add_bbox_metrics=True, document_field_comparisons=True
            )
        assert result["bbox_metrics"]["mean_ap"] == 1.0

    def test_numpy_bbox_single_doc(self):
        gt = DocumentField.from_json(
            {"vendor_name": {"_value": "Acme", "_bbox": [0, 0, 100, 20]}}
        )
        pred = DocumentField.from_json(
            {
                "vendor_name": {
                    "_value": "Acme",
                    "_bbox": list(np.array([0, 0, 100, 20])),
                    "_confidence": 0.9,
                }
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = gt.compare_with(
                pred, add_bbox_metrics=True, document_field_comparisons=True
            )
        assert result["bbox_metrics"]["mean_ap"] == 1.0
