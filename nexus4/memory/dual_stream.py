"""Dual-Stream Memory — routes reads/writes across commitment store and contextual pyramid.

The two streams serve complementary purposes:
- CommitmentStore: structured facts with typed slots and PTC tags (precision)
- ContextualPyramid: latent similarity-based storage with tier promotion (coverage)

On write, both streams receive the fact. On read, results are merged by score.
"""

import logging
from typing import List, Optional, Tuple

from .commitment_store import CommitmentStore, Slot
from .contextual_pyramid import ContextualPyramid, PyramidEntry

log = logging.getLogger(__name__)


class DualStreamMemory:
    """Routes memory operations across commitment store and contextual pyramid."""

    def __init__(self, encoder, config):
        self.encoder = encoder
        self.config = config

        self.commitment = CommitmentStore(
            encoder=encoder,
            max_slots=config.max_slots,
            dedup_threshold=config.dedup_threshold,
        )
        self.pyramid = ContextualPyramid(
            encoder=encoder,
            tier_sizes=config.pyramid_tier_sizes,
            recency_weight=config.pyramid_recency_weight,
        )

    def store(self, text: str, slot_type: str = "fact"):
        """Store a fact in both streams.

        CommitmentStore handles dedup and typed assignment.
        ContextualPyramid stores for latent retrieval.
        """
        self.commitment.store(text, slot_type=slot_type)
        self.pyramid.store(text)

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Retrieve from both streams, merge by score, dedup by text.

        Args:
            query: Search query.
            top_k: Total results to return.

        Returns:
            List of (text, score) tuples, sorted by score descending.
        """
        # Get from both streams with extra candidates for better merge
        commit_results = self.commitment.retrieve(query, top_k=top_k * 2)
        pyramid_results = self.pyramid.retrieve(query, top_k=top_k * 2)

        seen = set()
        merged = []

        for slot, score in commit_results:
            if slot.text not in seen:
                seen.add(slot.text)
                merged.append((slot.text, score))

        for entry, score in pyramid_results:
            if entry.text not in seen:
                seen.add(entry.text)
                merged.append((entry.text, score))

        merged.sort(key=lambda x: x[1], reverse=True)
        return merged[:top_k]

    def retrieve_typed(self, query: str, relation_type: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Retrieve from commitment store only, filtered by PTC predicate.

        Args:
            query: Search query.
            relation_type: PTC predicate tag (e.g. "KNOWS", "LIKES").
            top_k: Number of results.

        Returns:
            List of (text, score) tuples.
        """
        results = self.commitment.retrieve_typed(query, relation_type, top_k=top_k)
        return [(slot.text, score) for slot, score in results]

    def text_search(self, entity: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """Exact text-based entity search via commitment store.

        Searches title index first (for Wikipedia paragraphs), then PTC subjects,
        then text starts-with, then substring containment.

        Args:
            entity: Entity name to search for.
            top_k: Max results.

        Returns:
            List of (text, score) tuples where entity is the subject.
        """
        results = self.commitment.text_search(entity, top_k=top_k)
        return [(slot.text, score) for slot, score in results]

    def title_lookup(self, title: str) -> List[Tuple[str, float]]:
        """Direct page-title lookup for bridge recovery.

        Args:
            title: Page title to search for.

        Returns:
            List of (text, score) tuples.
        """
        results = self.commitment.title_lookup(title)
        return [(slot.text, score) for slot, score in results]

    def get_all_titles(self) -> List[str]:
        """Return all indexed page titles (for constrained bridge extraction)."""
        return self.commitment.get_all_titles()

    def get_all_texts(self) -> List[str]:
        """Return all stored texts (for full-context fallback)."""
        return [slot.text for slot in self.commitment.slots]

    def clear(self):
        """Reset both streams."""
        self.commitment.clear()
        self.pyramid.clear()

    def __len__(self):
        return len(self.commitment)
