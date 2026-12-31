"""Pluggable confidence metrics.

Each metric operates on a list of ConfidencePair objects and returns a
result dict with at least ``{"value": float | None}``. Metrics may include
additional structured data (e.g., bins for ECE).

To add a new metric: subclass ConfidenceMetric, implement ``name`` and
``compute(pairs)``, then pass it to ``ConfidenceCalculator(metrics=[...])``.
"""

from abc import ABC, abstractmethod
from bisect import bisect_right
from math import isfinite
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, field_validator

from stickler.utils.statistics import binary_roc_auc


class ConfidencePair(BaseModel):
    """A single observation pairing a match result with confidence and similarity.

    Confidence and similarity are both expected to be finite floats in
    [0.0, 1.0]. Out-of-range or non-finite inputs (NaN, inf) are rejected
    at construction time so a single bad row can't silently corrupt
    downstream metrics (Brier tolerates out-of-range values without
    complaint; AUROC crashes on NaN mid-run).
    """

    is_match: bool
    confidence: float
    similarity: float

    @field_validator("confidence", "similarity", mode="before")
    @classmethod
    def _reject_non_numeric(cls, v: Any, info) -> Any:
        # bool is an int subclass; reject before pydantic coerces it.
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(
                f"{info.field_name} must be a numeric float in [0.0, 1.0], "
                f"got {type(v).__name__}={v!r}"
            )
        return v

    @field_validator("confidence", "similarity")
    @classmethod
    def _finite_in_unit_interval(cls, v: float, info) -> float:
        if not isfinite(v):
            raise ValueError(
                f"{info.field_name} must be a finite float in [0.0, 1.0], got {v!r}"
            )
        if not (0.0 <= v <= 1.0):
            raise ValueError(
                f"{info.field_name} must be in [0.0, 1.0], got {v!r}"
            )
        return v


ConfidencePairs = List[ConfidencePair]


class ConfidenceMetric(ABC):
    """Base class for confidence calibration metrics."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Key used in result dicts (e.g., 'auroc')."""
        ...

    @abstractmethod
    def compute(self, pairs: ConfidencePairs) -> Dict[str, Any]:
        """Compute the metric.

        Args:
            pairs: List of ConfidencePair objects.

        Returns:
            Dict with at least {"value": float | None}.
        """
        ...


class AUROCMetric(ConfidenceMetric):
    """Area Under the ROC Curve.

    Measures how well confidence discriminates correct from incorrect.
    Returns None when AUROC is undefined (no pairs or single class).
    """

    @property
    def name(self) -> str:
        return "auroc"

    def compute(self, pairs: ConfidencePairs) -> Dict[str, Any]:
        if not pairs or len(set(p.is_match for p in pairs)) < 2:
            return {"value": None}
        return {
            "value": binary_roc_auc(
                [p.is_match for p in pairs], [p.confidence for p in pairs]
            )
        }


class BrierScoreMetric(ConfidenceMetric):
    """Brier Score — mean squared error between confidence and outcome.

    Lower is better. 0.0 = perfect, 0.25 = random on balanced classes.
    """

    @property
    def name(self) -> str:
        return "brier_score"

    def compute(self, pairs: ConfidencePairs) -> Dict[str, Any]:
        if not pairs:
            return {"value": None}
        brier = sum(
            (p.confidence - (1.0 if p.is_match else 0.0)) ** 2 for p in pairs
        ) / len(pairs)
        return {"value": brier}


class ECEMetric(ConfidenceMetric):
    """Expected Calibration Error with bin data for reliability diagrams.

    Returns {"value": float, "bins": [...]} where each bin has
    range, count, accuracy, and mean_confidence.

    Args:
        n_bins: Number of confidence bins to compute (default: 10).
            Must be a positive integer.

    Raises:
        ValueError: If n_bins is less than 1.
    """

    def __init__(self, n_bins: int = 10):
        if n_bins < 1:
            raise ValueError(f"n_bins must be >= 1, got {n_bins}")
        self.n_bins = n_bins

    @property
    def name(self) -> str:
        return "ece"

    def compute(self, pairs: ConfidencePairs) -> Dict[str, Any]:
        if not pairs:
            return {"value": None, "bins": []}

        n_bins = self.n_bins
        # bisect against the upper edges so a pair with confidence == hi[i]
        # lands in bin i+1 (matching the old `lo <= p < hi` rule). Last bin
        # is closed on the right, so confidence == 1.0 still falls in bin n-1.
        edges = [(i + 1) / n_bins for i in range(n_bins)]
        counts = [0] * n_bins
        sum_match = [0] * n_bins
        sum_conf = [0.0] * n_bins
        for p in pairs:
            idx = min(bisect_right(edges, p.confidence), n_bins - 1)
            counts[idx] += 1
            if p.is_match:
                sum_match[idx] += 1
            sum_conf[idx] += p.confidence

        total = len(pairs)
        bins = []
        ece = 0.0
        for i in range(n_bins):
            lo = i / n_bins
            hi = edges[i]
            count = counts[i]
            if count:
                acc = sum_match[i] / count
                mc = sum_conf[i] / count
                ece += (count / total) * abs(acc - mc)
            else:
                acc, mc = 0.0, 0.0
            bins.append({
                "range": [lo, hi],
                "count": count,
                "accuracy": acc,
                "mean_confidence": mc,
            })
        return {"value": ece, "bins": bins}


class ErrorCaptureAtBudgetMetric(ConfidenceMetric):
    """Error Capture at Review Budget.

    Answers: "If I review X% of my data (lowest confidence first),
    what percentage of errors do I catch?"

    Sort fields by confidence ascending. At each budget level, count
    what fraction of total errors fall in the bottom X% of fields.
    Random sampling would catch ``k/n`` of errors in expectation when
    ``k`` fields are reviewed, so gain is computed against the actual
    reviewed fraction rather than the requested budget — otherwise
    tight budgets and small datasets inflate the reported gain (e.g.
    ``n=1, budget=0.1`` reviews 100% of the data but would report a
    10x gain against a 10% baseline).

    Args:
        budgets: List of review budget levels as fractions (default: [0.1, 0.3, 0.5]).
            Each budget must be in the range (0.0, 1.0]. Budgets are
            sorted internally so the middle-budget headline and iteration
            order are deterministic regardless of input order.

    Raises:
        ValueError: If any budget is outside (0.0, 1.0].

    Result shape::

        {
            "value": float,              # headline gain at the middle budget
            "budgets": {
                # String keys (e.g. "0.10", "0.005") so the dict round-trips
                # through JSONL — json.dumps stringifies float keys but
                # json.loads doesn't reverse it.
                "<budget>": {
                    "fields_reviewed": int,
                    # Float only when the cutoff splits a confidence tie;
                    # otherwise this remains an integer count.
                    "errors_found": int | float,
                    "pct_errors_caught": float,
                    "pct_errors_random": float,   # actual reviewed fraction (k/n)
                    "gain": float                 # pct_errors_caught / (k/n)
                },
                ...
            }
        }
    """

    def __init__(self, budgets: Optional[List[float]] = None):
        budgets = budgets if budgets is not None else [0.10, 0.30, 0.50]
        if not budgets:
            raise ValueError("budgets must not be empty")
        for b in budgets:
            if not (0.0 < b <= 1.0):
                raise ValueError(
                    f"All budgets must be in the range (0.0, 1.0], got {b}"
                )
        # Sort so the "middle" budget and iteration order are deterministic
        # regardless of input order.
        self.budgets = sorted(budgets)

    @property
    def name(self) -> str:
        return "error_capture_at_budget"

    def compute(self, pairs: ConfidencePairs) -> Dict[str, Any]:
        if not pairs:
            return {"value": None, "budgets": {}}

        total_errors = sum(1 for p in pairs if not p.is_match)
        if total_errors == 0:
            return {"value": None, "budgets": {}}

        # Sort by confidence ascending (lowest first)
        sorted_pairs = sorted(pairs, key=lambda p: p.confidence)
        n = len(sorted_pairs)

        budgets_result = {}
        for budget in self.budgets:
            # Cap k at n so fields_reviewed never exceeds total fields.
            # max(1, ...) guarantees we review at least one row; this means
            # the actual reviewed fraction (k/n) can exceed the requested
            # budget at small n, so we compare gain against k/n rather
            # than the requested budget to avoid spurious "10x gain"
            # numbers when n=1 and budget=0.1.
            # Round n * budget to 6 decimal places before flooring: the
            # float product can land just below a whole number
            # (90 * 0.7 == 62.99999999999999, 90 * (1 / 3) ==
            # 29.999999999999996), and int() would then drop a field.
            k = min(n, max(1, int(round(n * budget, 6))))
            reviewed_fraction = k / n
            errors_found: int | float = sum(
                1 for p in sorted_pairs[:k] if not p.is_match
            )

            # A stable sort alone leaves a split confidence tie dependent on
            # input order. When the cutoff falls inside a tie, count the
            # tied group's errors in proportion to the reviewed share. This
            # is the expected error count across every ordering of the tie.
            if k < n and (
                sorted_pairs[k - 1].confidence == sorted_pairs[k].confidence
            ):
                cutoff_confidence = sorted_pairs[k - 1].confidence

                tie_start = k - 1
                while (
                    tie_start > 0
                    and sorted_pairs[tie_start - 1].confidence
                    == cutoff_confidence
                ):
                    tie_start -= 1

                tie_end = k + 1
                while (
                    tie_end < n
                    and sorted_pairs[tie_end].confidence == cutoff_confidence
                ):
                    tie_end += 1

                errors_before_tie = sum(
                    1 for p in sorted_pairs[:tie_start] if not p.is_match
                )
                errors_in_tie = sum(
                    1 for p in sorted_pairs[tie_start:tie_end] if not p.is_match
                )
                # Multiply before dividing: dividing first adds float noise
                # (7 errors, 1 of 10 tied pairs reviewed: 0.7000000000000001).
                errors_found = errors_before_tie + (
                    errors_in_tie * (k - tie_start) / (tie_end - tie_start)
                )
            pct_errors_caught = errors_found / total_errors
            gain = (
                pct_errors_caught / reviewed_fraction
                if reviewed_fraction > 0
                else 0.0
            )
            budgets_result[self._budget_key(budget)] = {
                "fields_reviewed": k,
                "errors_found": errors_found,
                "pct_errors_caught": pct_errors_caught,
                # Report the actual reviewed fraction used as the random
                # baseline so the gain calculation is transparent.
                "pct_errors_random": reviewed_fraction,
                "gain": gain,
            }

        # Headline value: gain at the middle budget level
        middle = self.budgets[len(self.budgets) // 2]
        headline = budgets_result[self._budget_key(middle)]["gain"]

        return {"value": headline, "budgets": budgets_result}

    @staticmethod
    def _budget_key(budget: float) -> str:
        # At least two decimals ("0.10"), more when the budget has them ("0.005"),
        # so small budgets don't share "0.00". Six at most, to drop float noise.
        whole, decimals = f"{budget:.6f}".split(".")
        return f"{whole}.{decimals.rstrip('0').ljust(2, '0')}"


def default_metrics() -> List[ConfidenceMetric]:
    """Fresh default metric instances (factory keeps state safe for stateful metrics)."""
    return [AUROCMetric()]
