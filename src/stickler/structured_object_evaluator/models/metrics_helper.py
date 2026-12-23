"""Metrics calculation helper for StructuredModel comparisons."""

from typing import Dict

from stickler.results import derived_metrics

from .threshold_helper import ThresholdHelper


class MetricsHelper:
    """Helper class for derived metrics and score-to-binary conversion."""

    def calculate_derived_metrics(
        self, metrics: Dict[str, int], recall_with_fd: bool = False
    ) -> Dict[str, float]:
        """Calculate derived metrics from confusion matrix counts.

        Args:
            metrics: Dictionary with TP, FP, TN, FN, FD counts
            recall_with_fd: If True, include FD in recall denominator (TP/(TP+FN+FD))
                            If False, use traditional recall (TP/(TP+FN))

        Returns:
            Dictionary with precision, recall, F1, and accuracy
        """
        return derived_metrics(
            tp=metrics["tp"],
            fp=metrics["fa"] + metrics["fd"],
            fn=metrics["fn"],
            tn=metrics["tn"],
            fd=metrics["fd"],
            recall_with_fd=recall_with_fd,
        )

    def convert_score_to_binary_metrics(
        self, score: float, threshold: float = 0.5
    ) -> Dict[str, float]:
        """Convert similarity score to binary classification metrics.

        Args:
            score: Similarity score [0-1]
            threshold: Threshold for considering a match

        Returns:
            Dictionary with TP, FP, FN, TN counts converted to metrics
        """
        # For single field comparison: a score that meets the threshold
        # (ThresholdHelper.is_above_threshold) is TP, otherwise FP/FN
        if ThresholdHelper.is_above_threshold(score, threshold):
            tp = score  # Proportional TP credit
            fp = 1 - score if score < 1.0 else 0  # Small FP for imperfect matches
            fn = 0
            tn = 0
        else:
            tp = 0
            fp = score  # Partial FP credit for some similarity
            fn = 1 - score  # Higher FN for very different values
            tn = 0

        # Calculate derived metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * (precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0.0

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "accuracy": accuracy,
            "anls_score": score,
        }
