"""Entropy-Adaptive Gate — uses memory attention for routing decisions.

Key findings:
- D-108: Memory attention gaps 15x larger than output softmax — use memory attention.
- D-109: Output softmax entropy is unreliable for routing.
- D-793: Entropy-adaptive k improves coverage on uncertain queries.
"""

import logging
import math
from typing import List, Tuple

import numpy as np

log = logging.getLogger(__name__)


class EntropyAdaptiveGate:
    """Entropy-based routing gate using memory attention scores."""

    def __init__(
        self,
        entropy_low: float = 0.3,
        entropy_high: float = 1.5,
        base_k: int = 3,
        max_k: int = 10,
    ):
        self.entropy_low = entropy_low
        self.entropy_high = entropy_high
        self.base_k = base_k
        self.max_k = max_k

    def compute_entropy(self, scores: List[float]) -> float:
        """Compute Shannon entropy of similarity score distribution.

        Args:
            scores: Retrieval similarity scores (not necessarily normalized).

        Returns:
            Entropy value. Low = concentrated (confident), high = spread (uncertain).
        """
        if not scores or len(scores) < 2:
            return 0.0

        # Normalize to probability distribution
        arr = np.array(scores, dtype=np.float64)
        arr = np.maximum(arr, 1e-10)  # avoid log(0)
        total = arr.sum()
        if total <= 0:
            return 0.0

        probs = arr / total
        entropy = -float(np.sum(probs * np.log(probs + 1e-10)))
        return entropy

    def should_stop(self, scores: List[float]) -> bool:
        """Determine if routing should stop based on retrieval entropy.

        Low entropy means the model is confident about what it found.

        Args:
            scores: Retrieval similarity scores from current hop.

        Returns:
            True if entropy is low enough to stop.
        """
        entropy = self.compute_entropy(scores)
        return entropy < self.entropy_low

    def should_continue(self, scores: List[float]) -> bool:
        """Determine if routing should continue (high entropy = uncertainty).

        Args:
            scores: Retrieval similarity scores from current hop.

        Returns:
            True if entropy is high enough to warrant another hop.
        """
        entropy = self.compute_entropy(scores)
        return entropy >= self.entropy_low

    def adaptive_k(self, scores: List[float]) -> int:
        """Compute adaptive top-k based on entropy.

        High entropy → increase k to cast wider net.
        Low entropy → use base_k (focused retrieval).

        Args:
            scores: Retrieval similarity scores.

        Returns:
            Adapted k value.
        """
        entropy = self.compute_entropy(scores)

        if entropy <= self.entropy_low:
            return self.base_k
        elif entropy >= self.entropy_high:
            return self.max_k
        else:
            # Linear interpolation between base_k and max_k
            ratio = (entropy - self.entropy_low) / (self.entropy_high - self.entropy_low)
            return int(self.base_k + ratio * (self.max_k - self.base_k))

    def confidence_level(self, scores: List[float]) -> Tuple[float, str]:
        """Compute confidence level and routing decision.

        Args:
            scores: Retrieval similarity scores.

        Returns:
            (confidence_score, route) where route is one of:
            INJECT_FULL, INJECT_TOP1, HEDGE, SKIP, REJECT
        """
        if not scores:
            return 0.0, "REJECT"

        max_score = max(scores)
        entropy = self.compute_entropy(scores)

        # Route based on max score and entropy.
        # Scores are composite (cosine*0.55 + overlap*0.15 + subj*0.20 + ...) so
        # thresholds are calibrated lower than raw cosine would suggest.
        if max_score >= 0.40 and entropy < self.entropy_high:
            return max_score, "INJECT_FULL"
        elif max_score >= 0.25:
            if entropy < self.entropy_low:
                return max_score, "INJECT_TOP1"
            else:
                return max_score, "HEDGE"
        elif max_score >= 0.10:
            return max_score, "SKIP"
        else:
            return max_score, "REJECT"
