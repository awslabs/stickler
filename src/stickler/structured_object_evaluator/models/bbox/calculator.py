"""
Mean Average Precision (mAP) calculator for bounding box evaluation.

This is the orchestrator for bounding-box localization scoring. It mirrors
``ConfidenceCalculator``'s calculator/accumulator split:

1. ``extract_from_dicts`` joins ``field_comparisons`` with ground-truth and
   prediction bounding boxes (and prediction confidences) to produce keyed
   ``BBoxObservation`` rows.
2. ``compute_metrics`` ranks each field's predicted boxes by confidence,
   labels them TP/FP at the IoU threshold, and integrates the precision-recall
   curve into a true Average Precision per field, then averages across fields.

Average Precision
-----------------
AP is the area under the confidence-ranked precision-recall curve, computed
COCO-style (matching pycocotools / torchmetrics): the precision envelope is
applied ("zig-zags removed") and precision is sampled at 101 fixed recall points.
``mean_ap`` averages AP over the configured IoU thresholds (COCO mAP@[0.50:0.95]
by default) and over field-type classes; ``map_50`` / ``map_75`` expose the
single-threshold values.

Predicted boxes are ranked by their ``_confidence`` (which rides the same
rich-value pattern). When a prediction has no confidence, it defaults to 1.0;
without real confidence scores the ranking is uninformative, so providing
``_confidence`` is recommended for meaningful AP.

List fields
-----------
Boxes are joined per row using the GT-side ``expected_key`` and the
prediction-side ``actual_key`` (which diverge once Hungarian matching reorders
list items). Observations are then grouped by a *class key* that normalizes list
indices (``LineItems[2].StartDate`` -> ``LineItems[].StartDate``) so AP is
measured per field-type rather than per list slot.

Bounding boxes ride on the rich value pattern under the ``_bbox`` key, e.g.::

    {"_value": "John Doe", "_bbox": [[x1, y1], [x2, y2]], "_confidence": 0.9}
"""

import numbers
import re
from bisect import bisect_left
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Tuple,
    Union,
)

from pydantic import BaseModel

from stickler.comparators.bbox import BBoxIoUComparator

if TYPE_CHECKING:
    from stickler.structured_object_evaluator.models.structured_model import (
        StructuredModel,
    )

# The rich-value metadata key bounding boxes ride on.
BBOX_KEY = "_bbox"

# Confidence assigned to a predicted box that carries no _confidence.
_DEFAULT_CONFIDENCE = 1.0

# COCO default IoU thresholds: 0.50, 0.55, ..., 0.95 (averaged for the headline
# mAP). Matches torchmetrics' linspace(0.5, 0.95, 10).
DEFAULT_IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))

# COCO recall sampling points for 101-point interpolation: 0.00, 0.01, ..., 1.00.
_RECALL_THRESHOLDS = tuple(round(0.01 * i, 2) for i in range(101))

_LIST_INDEX_RE = re.compile(r"\[\d+\]")
# Where a path steps into a nested field or a list item.
_PATH_STEP_RE = re.compile(r"[.\[]")


def class_key(field_path: str) -> str:
    """Normalize list indices in a field path to group AP per field-type.

    ``LineItems[2].StartDate`` -> ``LineItems[].StartDate``. Flat field paths
    are returned unchanged.
    """
    return _LIST_INDEX_RE.sub("[]", field_path)


class BBoxObservation(BaseModel):
    """A single ground-truth/prediction bounding-box row for one field.

    - ``has_gt`` / ``has_pred``: whether a box was present on each side.
    - ``iou``: IoU between prediction and ground truth (0.0 when either box is
      missing).
    - ``confidence``: the prediction's ``_confidence`` (None when absent).

    Threshold classification is deferred to ``compute_metrics`` so the same
    accumulated observations can be scored at different IoU thresholds.
    """

    has_gt: bool
    has_pred: bool
    iou: float
    confidence: Optional[float] = None


# Observations are the unit accumulated per field.
BBoxObservations = List[BBoxObservation]
KeyedBBoxPairs = Dict[str, BBoxObservations]


class BBoxExtractionResult(BaseModel):
    """Result of extracting bbox observations from a single comparison."""

    keyed_pairs: KeyedBBoxPairs
    fields_with_bbox: int
    fields_total: int


class MAPCalculator:
    """Extracts bounding-box observations and computes Mean Average Precision.

    AP is computed COCO-style: per field-type class, predicted boxes are ranked
    by confidence, classified TP/FP at an IoU threshold, and the precision-recall
    curve is interpolated with 101-point sampling (matching pycocotools /
    torchmetrics). The reported ``mean_ap`` averages AP over the configured IoU
    thresholds (COCO mAP@[0.50:0.95] by default) and over classes; ``map_50`` /
    ``map_75`` expose the single-threshold values.

    Args:
        iou_thresholds: A single IoU threshold or an iterable of them. Defaults
            to the COCO range ``(0.50, 0.55, ..., 0.95)``. Passing a single float
            (e.g. ``0.5``) yields a single-threshold ``mean_ap`` equal to
            ``map_50``.
    """

    def __init__(
        self, iou_thresholds: Union[float, Iterable[float]] = DEFAULT_IOU_THRESHOLDS
    ):
        if isinstance(iou_thresholds, (int, float)):
            iou_thresholds = (float(iou_thresholds),)
        self.iou_thresholds = tuple(sorted(float(t) for t in iou_thresholds))
        # Only compare() is used; classification happens in this calculator.
        self._comparator = BBoxIoUComparator()

    # ------------------------------------------------------------------
    # Extraction
    # ------------------------------------------------------------------

    @staticmethod
    def bboxes_from_extras(
        extras: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Project a field-extras mapping down to ``{field_path: bbox}``.

        Args:
            extras: Mapping of field path -> extras dict, as returned by
                ``StructuredModel.get_all_extras()``. Each extras dict may
                carry a ``_bbox`` entry.

        Returns:
            Mapping of field path -> bbox for fields that had a ``_bbox``.
            NumPy arrays and scalars are converted to built-in lists and
            numbers, so the maps survive a JSON round trip (the JSONL writer
            and the map step) and replay scores them as ``update()`` does.
        """
        bboxes: Dict[str, Any] = {}
        for field_path, field_extras in extras.items():
            if isinstance(field_extras, dict) and BBOX_KEY in field_extras:
                bboxes[field_path] = MAPCalculator._plain_bbox(field_extras[BBOX_KEY])
        return bboxes

    @staticmethod
    def _plain_bbox(value: Any) -> Any:
        """Convert NumPy arrays and number types in a bbox to built-in values.

        Sequences (namedtuples included) become lists, as they would after a
        JSON round trip. Anything else (malformed input, datetime or
        timedelta values, numbers too large for a float) is returned as it
        is, so the comparator keeps deciding what is a valid box.
        """
        if getattr(getattr(value, "dtype", None), "kind", None) in ("m", "M"):
            return value
        if hasattr(value, "tolist") and not isinstance(value, (list, tuple)):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            return [MAPCalculator._plain_bbox(v) for v in value]
        if isinstance(value, numbers.Real) and not isinstance(value, (int, float)):
            try:
                return float(value)
            except OverflowError:
                return value
        return value

    def extract(
        self,
        comparison_result: Dict,
        gt_instance: "StructuredModel",
        pred_instance: "StructuredModel",
    ) -> BBoxExtractionResult:
        """Extract bbox observations from a comparison plus two model instances.

        Convenience wrapper for the single-document path. Pulls bounding boxes
        and confidences from the instances and delegates to
        ``extract_from_dicts``.

        Raises:
            ValueError: If no ``field_comparisons`` in ``comparison_result``.
        """
        field_comparisons = comparison_result.get("field_comparisons", [])
        if not field_comparisons:
            raise ValueError("No field comparisons found in comparison result.")

        gt_bboxes = self.bboxes_from_extras(gt_instance.get_all_extras())
        pred_bboxes = self.bboxes_from_extras(pred_instance.get_all_extras())
        confidences = (
            pred_instance.get_all_confidences()
            if hasattr(pred_instance, "get_all_confidences")
            else {}
        )
        return self.extract_from_dicts(
            field_comparisons, gt_bboxes, pred_bboxes, confidences
        )

    def extract_from_dicts(
        self,
        field_comparisons: List[Dict],
        gt_bboxes: Dict[str, Any],
        pred_bboxes: Dict[str, Any],
        confidences: Optional[Dict[str, float]] = None,
    ) -> BBoxExtractionResult:
        """Join raw ``field_comparisons`` with gt/pred bbox and confidence dicts.

        Ground-truth boxes are looked up by the GT-side ``expected_key`` and
        prediction boxes by the prediction-side ``actual_key`` (these diverge
        for reordered list items). A row contributes to the per-field metrics
        when it carries a ground-truth box, a prediction box, or both:

        - GT box + prediction box -> a detection (TP if IoU >= threshold).
        - GT box, no prediction box -> an unmatched ground truth (recall
          denominator, no detection).
        - Prediction box, no GT box (spurious detection) -> a false positive.

        A row above the fields that hold the boxes contributes every box below
        it: an unmatched list item (``items[1]``), a pair below the item's
        ``match_threshold``, or an object missing on one side. The boxes of such
        a pair are compared field by field. A nested list has several boxes for
        one field, and those are paired by highest IoU, whatever their order.

        Observations are keyed by a list-index-normalized class key.

        Args:
            field_comparisons: The ``field_comparisons`` list from a
                ``compare_with`` result.
            gt_bboxes: Ground-truth ``{expected_key: bbox}``.
            pred_bboxes: Prediction ``{actual_key: bbox}``.
            confidences: Prediction ``{actual_key: confidence}`` (optional).

        Returns:
            BBoxExtractionResult with keyed observations and coverage counts.
        """
        confidences = confidences or {}
        gt_by_row = self._boxes_by_row(gt_bboxes)
        pred_by_row = self._boxes_by_row(pred_bboxes)
        keyed: KeyedBBoxPairs = {}
        fields_with_bbox = 0
        fields_total = 0

        for fc in field_comparisons:
            expected_key = fc.get("expected_key")
            actual_key = fc.get("actual_key")
            if not isinstance(expected_key, str) and not isinstance(actual_key, str):
                continue

            gt_boxes = gt_by_row.get(expected_key, {})
            pred_boxes = pred_by_row.get(actual_key, {})
            if not gt_boxes and not pred_boxes:
                # No box on either side, but still a real comparison row, so
                # it counts toward the total.
                fields_total += 1
                continue

            # Prefer the GT path so matched, FN and FA rows for the same
            # field-type coalesce ("items[]" is the GT path of an FA row).
            group_path = expected_key if isinstance(expected_key, str) else actual_key

            # A leaf row has one box, at the path "" below it. Each pair or lone
            # box of an object-level row counts as one field occurrence, so the
            # coverage ratio cannot exceed 1.0.
            for gt_path, pred_path, iou in self._pair_boxes(gt_boxes, pred_boxes):
                has_gt = gt_path is not None
                has_pred = pred_path is not None
                fields_total += 1
                if has_gt:
                    fields_with_bbox += 1

                subpath = gt_path if has_gt else pred_path
                keyed.setdefault(class_key(group_path + subpath), []).append(
                    BBoxObservation(
                        has_gt=has_gt,
                        has_pred=has_pred,
                        iou=iou,
                        confidence=(
                            confidences.get(actual_key + pred_path)
                            if has_pred
                            else None
                        ),
                    )
                )

        return BBoxExtractionResult(
            keyed_pairs=keyed,
            fields_with_bbox=fields_with_bbox,
            fields_total=fields_total,
        )

    def _pair_boxes(
        self, gt_boxes: Dict[str, Any], pred_boxes: Dict[str, Any]
    ) -> Iterator[Tuple[Optional[str], Optional[str], float]]:
        """Pair the boxes of one row, as ``(gt path, prediction path, IoU)``.

        Only boxes of the same field are paired. A field inside a nested list
        has several boxes (``.lines[0].sku``, ``.lines[1].sku``). They are paired
        greedily by highest IoU rather than by index, because the order of the
        list does not matter. A box left without a partner has None on the other
        side.
        """
        fields: Dict[str, Tuple[List[str], List[str]]] = {}
        for side, boxes in enumerate((gt_boxes, pred_boxes)):
            for path in boxes:
                fields.setdefault(class_key(path), ([], []))[side].append(path)

        for gt_paths, pred_paths in fields.values():
            candidates = [
                (self._comparator.compare(pred_boxes[p], gt_boxes[g]), g, p)
                for g in gt_paths
                for p in pred_paths
            ]
            candidates.sort(key=lambda candidate: candidate[0], reverse=True)
            unpaired_gt = dict.fromkeys(gt_paths)
            unpaired_pred = dict.fromkeys(pred_paths)
            for iou, gt_path, pred_path in candidates:
                if gt_path in unpaired_gt and pred_path in unpaired_pred:
                    del unpaired_gt[gt_path], unpaired_pred[pred_path]
                    yield gt_path, pred_path, iou
            for gt_path in unpaired_gt:
                yield gt_path, None, 0.0
            for pred_path in unpaired_pred:
                yield None, pred_path, 0.0

    @staticmethod
    def _boxes_by_row(bboxes: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """Index boxes by the key of every row that can stand for them.

        A row is reported at the leaf that holds the box
        (``items[1].description``) or, for an unmatched or below-threshold list
        item and an object missing on one side, at a path above it
        (``items[1]``). Maps each such key to ``{path below the key: box}``,
        where the leaf's own box is at ``""``.
        """
        by_row: Dict[str, Dict[str, Any]] = {}
        for path, bbox in bboxes.items():
            if bbox is None:
                continue
            for end in (*(m.start() for m in _PATH_STEP_RE.finditer(path)), len(path)):
                by_row.setdefault(path[:end], {})[path[end:]] = bbox
        return by_row

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    @staticmethod
    def _average_precision(
        detections: List[tuple], num_gt: int, threshold: float
    ) -> Optional[float]:
        """COCO 101-point interpolated AP from confidence-ranked detections.

        Mirrors pycocotools / torchmetrics: rank detections by confidence,
        classify TP/FP at ``threshold``, build the precision-recall curve,
        remove zig-zags (precision envelope), then average precision sampled at
        101 fixed recall points (0.00, 0.01, ..., 1.00).

        Detections with the same confidence share one point of the curve.
        pycocotools ranks them by input order instead, so there the AP changes
        with the order of the documents.

        Args:
            detections: List of ``(confidence, iou)`` tuples for predicted boxes.
            num_gt: Number of ground-truth boxes (recall denominator).
            threshold: IoU threshold for the TP/FP decision.

        Returns:
            AP in [0, 1], or None when ``num_gt`` is 0 (undefined).
        """
        if num_gt == 0:
            return None
        if not detections:
            return 0.0

        ranked = sorted(detections, key=lambda d: d[0], reverse=True)
        tp = 0
        fp = 0
        recalls: List[float] = []
        precisions: List[float] = []
        for i, (conf, iou) in enumerate(ranked, start=1):
            if iou >= threshold:
                tp += 1
            else:
                fp += 1
            if i < len(ranked) and ranked[i][0] == conf:
                continue  # a cutoff can't separate tied detections
            recalls.append(tp / num_gt)
            precisions.append(tp / (tp + fp))

        # Precision envelope: make precision monotonically non-increasing from
        # the right ("remove zig-zags"), matching COCO/torchmetrics.
        for i in range(len(precisions) - 1, 0, -1):
            precisions[i - 1] = max(precisions[i - 1], precisions[i])

        # 101-point sampling: precision at the first recall >= each sample point
        # (0 beyond the maximum achieved recall).
        n = len(recalls)
        total = 0.0
        for rt in _RECALL_THRESHOLDS:
            idx = bisect_left(recalls, rt)
            total += precisions[idx] if idx < n else 0.0
        return total / len(_RECALL_THRESHOLDS)

    def _score_field(self, observations: BBoxObservations) -> Dict[str, Any]:
        """Compute per-threshold AP and summary stats for one field's observations."""
        num_gt = sum(1 for o in observations if o.has_gt)

        detections: List[tuple] = []
        iou_sum = 0.0
        for o in observations:
            if not o.has_pred:
                continue
            conf = o.confidence if o.confidence is not None else _DEFAULT_CONFIDENCE
            detections.append((conf, o.iou))
            iou_sum += o.iou

        num_det = len(detections)
        mean_iou = iou_sum / num_det if num_det > 0 else 0.0

        # AP at each configured IoU threshold; per-field "ap" averages them.
        ap_by_threshold: Dict[float, Optional[float]] = {
            t: self._average_precision(detections, num_gt, t)
            for t in self.iou_thresholds
        }
        valid = [ap for ap in ap_by_threshold.values() if ap is not None]
        ap = sum(valid) / len(valid) if valid else None

        return {
            "ap": ap,
            "ap_by_threshold": ap_by_threshold,
            "ap_50": ap_by_threshold.get(0.5),
            "ap_75": ap_by_threshold.get(0.75),
            "mean_iou": mean_iou,
            "num_gt": num_gt,
            "num_detections": num_det,
        }

    @staticmethod
    def _mean(values: List[float]) -> Optional[float]:
        return sum(values) / len(values) if values else None

    def compute_metrics(
        self,
        keyed_pairs: KeyedBBoxPairs,
        fields_with_bbox: int = 0,
        fields_total: int = 0,
    ) -> Dict[str, Any]:
        """Compute per-field AP and overall mAP from accumulated observations.

        ``mean_ap`` is the COCO-style mAP: AP is computed per (field-type class,
        IoU threshold), then averaged over the configured thresholds and over
        classes that carry at least one ground-truth box. Each class weighs
        equally regardless of how many observations it has. ``map_50`` /
        ``map_75`` are the single-threshold means (None when that threshold is
        not configured). This class-averaging is a different universe from
        ``coverage``, which counts per-(document, field) occurrences; see the
        bbox mAP metrics doc.

        Args:
            keyed_pairs: Class key -> list of BBoxObservation.
            fields_with_bbox: Count of (doc, field) rows that carried a GT bbox.
            fields_total: Total count of compared (doc, field) rows.

        Returns:
            {
                "mean_ap": float | None,        # mAP over the IoU-threshold range
                "map_50": float | None,
                "map_75": float | None,
                "iou_thresholds": [float, ...],
                "fields": {class_key: {ap, ap_50, ap_75, mean_iou,
                                       num_gt, num_detections}},
                "coverage": {fields_with_bbox, fields_total, ratio},
            }
            ``mean_ap`` is None when no field carried a ground-truth box.
        """
        per_field: Dict[str, Dict[str, Any]] = {}
        # Collect per-threshold AP across classes so the headline averages over
        # both thresholds and classes (COCO map).
        ap_by_threshold: Dict[float, List[float]] = {t: [] for t in self.iou_thresholds}
        for key, observations in keyed_pairs.items():
            scored = self._score_field(observations)
            for t, ap in scored.pop("ap_by_threshold").items():
                if ap is not None:
                    ap_by_threshold[t].append(ap)
            per_field[key] = scored

        per_threshold_map = {t: self._mean(aps) for t, aps in ap_by_threshold.items()}
        valid_maps = [m for m in per_threshold_map.values() if m is not None]
        mean_ap = self._mean(valid_maps)

        return {
            "mean_ap": mean_ap,
            "map_50": per_threshold_map.get(0.5),
            "map_75": per_threshold_map.get(0.75),
            "iou_thresholds": list(self.iou_thresholds),
            "fields": per_field,
            "coverage": {
                "fields_with_bbox": fields_with_bbox,
                "fields_total": fields_total,
                "ratio": (fields_with_bbox / fields_total if fields_total > 0 else 0.0),
            },
        }
