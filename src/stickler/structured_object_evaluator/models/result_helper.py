"""Helper class for creating standard comparison result dictionaries.

This module provides utility methods for creating common result structures
used throughout the comparison process.
"""

from typing import Any, Dict


class ResultHelper:
    """Helper class for creating standard comparison result dictionaries."""

    @staticmethod
    def create_true_negative_result(weight: float) -> Dict[str, Any]:
        """Create a true negative result.

        Args:
            weight: Field weight for scoring

        Returns:
            True negative result dictionary
        """
        return {
            "overall": {"tp": 0, "fa": 0, "fd": 0, "fp": 0, "tn": 1, "fn": 0},
            "fields": {},
            "raw_similarity_score": 1.0,
            "similarity_score": 1.0,
            "threshold_applied_score": 1.0,
            "weight": weight,
        }

    @staticmethod
    def create_false_alarm_result(weight: float, count: int = 1) -> Dict[str, Any]:
        """Create a false alarm result.

        Args:
            weight: Field weight for scoring
            count: Predicted items to count, for a list against an absent side

        Returns:
            False alarm result dictionary
        """
        return {
            "overall": {"tp": 0, "fa": count, "fd": 0, "fp": count, "tn": 0, "fn": 0},
            "fields": {},
            "raw_similarity_score": 0.0,
            "similarity_score": 0.0,
            "threshold_applied_score": 0.0,
            "weight": weight,
        }

    @staticmethod
    def create_false_negative_result(weight: float, count: int = 1) -> Dict[str, Any]:
        """Create a false negative result.

        Args:
            weight: Field weight for scoring
            count: Ground truth items to count, for a list against an absent side

        Returns:
            False negative result dictionary
        """
        return {
            "overall": {"tp": 0, "fa": 0, "fd": 0, "fp": 0, "tn": 0, "fn": count},
            "fields": {},
            "raw_similarity_score": 0.0,
            "similarity_score": 0.0,
            "threshold_applied_score": 0.0,
            "weight": weight,
        }
