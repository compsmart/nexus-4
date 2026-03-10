"""Contextual Pyramid — 3-tier latent storage.

Facts enter the recent tier and get promoted to deeper tiers on repeated access.
Retrieval searches all tiers with recency-weighted scoring.

Tiers:
- Recent (100 slots): newest facts, high recency weight
- Mid (500 slots): accessed 2+ times
- Long (2000 slots): accessed 5+ times, most stable
"""

import logging
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

# Promotion thresholds: access_count needed to move to each tier
_PROMOTE_TO_MID = 2
_PROMOTE_TO_LONG = 5


@dataclass
class PyramidEntry:
    """A single entry in the contextual pyramid."""
    text: str
    embedding: Optional[np.ndarray] = None
    tier: int = 0  # 0=recent, 1=mid, 2=long
    timestamp: float = 0.0
    access_count: int = 0
    last_accessed: float = 0.0


class ContextualPyramid:
    """3-tier latent storage with promotion on repeated access."""

    def __init__(
        self,
        encoder,
        tier_sizes: Optional[List[int]] = None,
        recency_weight: float = 0.1,
    ):
        self.encoder = encoder
        self.tier_sizes = tier_sizes or [100, 500, 2000]
        self.recency_weight = recency_weight
        self.entries: List[PyramidEntry] = []
        self._embeddings: Optional[np.ndarray] = None

    def store(self, text: str) -> int:
        """Store a fact in the recent tier.

        Returns:
            Index of the stored entry.
        """
        now = time.time()
        emb = self.encoder.encode(text)

        entry = PyramidEntry(
            text=text,
            embedding=emb[0],
            tier=0,
            timestamp=now,
            access_count=0,
            last_accessed=now,
        )

        total_capacity = sum(self.tier_sizes)
        if len(self.entries) >= total_capacity:
            # Evict oldest from recent tier
            recent = [(i, e) for i, e in enumerate(self.entries) if e.tier == 0]
            if recent:
                oldest_idx = min(recent, key=lambda x: x[1].last_accessed)[0]
            else:
                oldest_idx = min(range(len(self.entries)), key=lambda i: self.entries[i].last_accessed)
            self.entries[oldest_idx] = entry
            self._embeddings[oldest_idx] = emb[0]
            return oldest_idx

        self.entries.append(entry)
        if self._embeddings is None:
            self._embeddings = emb.copy()
        else:
            self._embeddings = np.vstack([self._embeddings, emb])
        return len(self.entries) - 1

    def _promote(self, idx: int):
        """Check and promote entry to deeper tier based on access count."""
        entry = self.entries[idx]
        if entry.tier == 0 and entry.access_count >= _PROMOTE_TO_MID:
            entry.tier = 1
        elif entry.tier == 1 and entry.access_count >= _PROMOTE_TO_LONG:
            entry.tier = 2

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.0,
    ) -> List[Tuple[PyramidEntry, float]]:
        """Retrieve across all tiers with recency weighting.

        Args:
            query: Search query.
            top_k: Number of results.
            min_score: Minimum similarity threshold.

        Returns:
            List of (entry, score) tuples, sorted by score descending.
        """
        if not self.entries or self._embeddings is None:
            return []

        q_emb = self.encoder.encode(query)
        sims = (q_emb @ self._embeddings.T)[0]

        now = time.time()
        scored = []
        for i, sim in enumerate(sims):
            if sim < min_score:
                continue
            entry = self.entries[i]
            # Tier-based recency: recent tier gets bonus
            tier_bonus = (2 - entry.tier) * self.recency_weight
            age_hours = (now - entry.timestamp) / 3600.0
            recency = 1.0 / (1.0 + 0.01 * age_hours)
            score = float(sim) + tier_bonus * 0.05 + recency * 0.05
            scored.append((i, score))

        scored.sort(key=lambda x: x[1], reverse=True)

        results = []
        for i, sc in scored[:top_k]:
            entry = self.entries[i]
            entry.access_count += 1
            entry.last_accessed = now
            self._promote(i)
            results.append((entry, sc))

        return results

    def clear(self):
        """Reset all entries."""
        self.entries.clear()
        self._embeddings = None

    def __len__(self):
        return len(self.entries)
