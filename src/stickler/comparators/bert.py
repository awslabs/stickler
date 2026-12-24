"""BERT-based semantic comparator."""

from typing import Any, Optional

import evaluate
import numpy as np

from stickler.comparators.base import BaseComparator
from stickler.utils import strip_punctuation_space

# Load BERT model globally
try:
    model = evaluate.load("bertscore", model_type="distilbert-base-uncased")
except Exception as e:
    print(f"Warning: Could not load BERT model: {str(e)}")
    model = None


class BERTComparator(BaseComparator):
    """Comparator that uses BERT embeddings for semantic similarity.

    This comparator uses the BERTScore metric to calculate semantic similarity
    between strings, returning the f1 score as the similarity measure.

    Example:
        ```python
        comparator = BERTComparator(threshold=0.8)

        # Returns similarity score based on semantic similarity
        score = comparator.compare("The cat sat on the mat", "A feline was sitting on a rug")
        ```
    """

    DEFAULT_THRESHOLD = 0.7

    def __init__(self, threshold: Optional[float] = None):
        """Initialize the BERTComparator.

        Args:
            threshold: Similarity threshold (0.0-1.0)
        """
        super().__init__(threshold=threshold)
        if model is None:
            raise ImportError(
                "BERTScore model could not be loaded. It needs the bert extra "
                '(bert-score and torch): pip install "stickler-eval[bert]". '
                "If that is installed, check the model can be downloaded."
            )

    def _compare(self, str1: Any, str2: Any) -> float:
        """Compare two strings using BERT semantic similarity.

        Args:
            str1: First string
            str2: Second string

        Returns:
            Similarity score between 0.0 and 1.0 based on BERTScore f1
        """
        # Convert to strings if they aren't already
        str1 = str(str1)
        str2 = str(str2)

        # Strip punctuation and whitespace
        str1_clean = strip_punctuation_space(str1)
        str2_clean = strip_punctuation_space(str2)

        # Handle empty strings
        if not str1_clean or not str2_clean:
            return 1.0 if str1_clean == str2_clean else 0.0

        try:
            # Calculate BERT score
            result = model.compute(
                predictions=[str1_clean], references=[str2_clean], lang="en"
            )

            # Float32 rounding can push identical strings just above one.
            return float(np.clip(result["f1"][0], 0.0, 1.0))
        except Exception as e:
            # Fallback to direct comparison
            print(f"BERT comparison error: {str(e)}")
            return 1.0 if str1_clean == str2_clean else 0.0
