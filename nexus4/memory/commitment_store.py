"""Commitment Store — typed hard-slot memory.

Key findings:
- L-362: Soft gating plateaus at 1/n accuracy; hard assignment avoids this.
- D-422: Semantic descriptors as retrieval keys +15.8pp over exact entity names.
- Nexus-3 D-377: dedup_threshold=0.98 prevents fact merging at high k.

Each fact gets exactly ONE slot. Dedup by cosine > threshold updates existing.
"""

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Slot:
    """A single hard-assigned memory slot."""
    text: str
    slot_type: str  # identity, fact, relation, rule, correction
    semantic_key: str  # D-422: descriptive key, not just entity name
    embedding: Optional[np.ndarray] = None
    ptc_tags: Dict[str, str] = field(default_factory=dict)  # subj, pred, obj
    timestamp: float = 0.0
    access_count: int = 0
    last_accessed: float = 0.0


# Patterns for PTC (predicate-tagged content) extraction.
# Covers benchmark patterns without needing an LLM at teach time.
_PTC_PATTERNS = [
    (re.compile(r'^(\S+)\s+KNOWS\s+(.+)$', re.IGNORECASE), 'KNOWS'),
    (re.compile(r'^(\S+)\s+LIKES\s+(.+)$', re.IGNORECASE), 'LIKES'),
    (re.compile(r'^(\S+)\s+OWNS\s+(.+)$', re.IGNORECASE), 'OWNS'),
    (re.compile(r'^(\S+)\s+HATES\s+(.+)$', re.IGNORECASE), 'HATES'),
    (re.compile(r'^(\S+)\s+lives?\s+in\s+(.+)$', re.IGNORECASE), 'LIVES_IN'),
    (re.compile(r'^(\S+)\s+works?\s+(?:at|for)\s+(.+)$', re.IGNORECASE), 'WORKS_AT'),
    (re.compile(r'^(\S+)\s+is\s+(?:a\s+)?(.+)$', re.IGNORECASE), 'IS_A'),
    (re.compile(r'^(\S+)\s+has\s+(.+)$', re.IGNORECASE), 'HAS'),
    (re.compile(r'^(\S+)\s+born\s+in\s+(.+)$', re.IGNORECASE), 'BORN_IN'),
    (re.compile(r'^(\S+)\s+(?:favorite|favourite)\s+\w+\s+is\s+(.+)$', re.IGNORECASE), 'FAVORITE'),
    (re.compile(r'^(\S+)\s+LINKS\s+(.+)$', re.IGNORECASE), 'LINKS'),
    (re.compile(r'^(\S+)\s+TRUSTS\s+(.+)$', re.IGNORECASE), 'TRUSTS'),
    (re.compile(r'^(\S+)\s+BEFRIENDS\s+(.+)$', re.IGNORECASE), 'BEFRIENDS'),
    (re.compile(r'^(\S+)\s+plays?\s+(?:the\s+)?(.+)$', re.IGNORECASE), 'PLAYS'),
    (re.compile(r'^(\S+)\s+owns?\s+(?:a\s+)?(.+)$', re.IGNORECASE), 'OWNS'),
    (re.compile(r'^(\S+)\s+likes?\s+(.+)$', re.IGNORECASE), 'LIKES'),
]


def extract_ptc_tags(text: str) -> Dict[str, str]:
    """Extract subject-predicate-object tags from structured text."""
    for pattern, pred in _PTC_PATTERNS:
        m = pattern.match(text.strip())
        if m:
            return {
                'subj': m.group(1).strip(),
                'pred': pred,
                'obj': m.group(2).strip().rstrip('.'),
            }
    return {}


def build_semantic_key(text: str, ptc_tags: Dict[str, str]) -> str:
    """Build a semantic descriptor for retrieval (D-422).

    Instead of just the entity name, store a descriptive key like
    "Alpha KNOWS Beta" so retrieval can match on relationship type.
    """
    if ptc_tags:
        return f"{ptc_tags.get('subj', '')} {ptc_tags.get('pred', '')} {ptc_tags.get('obj', '')}"
    return text


def extract_title(text: str) -> Optional[str]:
    """Extract bracketed title prefix from Wikipedia-style paragraphs.

    "[Dwarka] Dwarka () is a small city..." → "Dwarka"
    "Alpha KNOWS Beta" → None
    """
    m = re.match(r'^\[([^\]]+)\]\s*', text)
    return m.group(1).strip() if m else None


class CommitmentStore:
    """Hard-slot memory with typed assignment and semantic keys."""

    def __init__(
        self,
        encoder,
        max_slots: int = 10000,
        dedup_threshold: float = 0.98,
    ):
        self.encoder = encoder
        self.max_slots = max_slots
        self.dedup_threshold = dedup_threshold
        self.slots: List[Slot] = []
        self._embeddings: Optional[np.ndarray] = None
        # Title index: maps normalized title → list of slot indices
        self.title_index: Dict[str, List[int]] = {}

    def store(self, text: str, slot_type: str = "fact") -> int:
        """Store a fact in a hard-assigned slot.

        Args:
            text: The factual content.
            slot_type: One of identity, fact, relation, rule, correction.

        Returns:
            Index of the stored/updated slot.
        """
        now = time.time()
        ptc_tags = extract_ptc_tags(text)
        semantic_key = build_semantic_key(text, ptc_tags)
        emb = self.encoder.encode(semantic_key)  # (1, d)

        # Dedup: if cosine > threshold AND subjects match, update existing slot.
        # Critical: different entities (Entity_0176 vs Entity_0233) embed very similarly
        # so we MUST also verify that the PTC subject matches before deduplicating.
        if self.slots and self._embeddings is not None and len(self._embeddings) > 0:
            sims = (emb @ self._embeddings.T)[0]
            max_sim = float(sims.max())
            if max_sim >= self.dedup_threshold:
                idx = int(sims.argmax())
                existing = self.slots[idx]
                # Verify subjects match (or neither has PTC tags)
                new_subj = ptc_tags.get('subj', '').lower()
                old_subj = existing.ptc_tags.get('subj', '').lower()
                subjects_match = (
                    (not new_subj and not old_subj)  # neither has PTC
                    or new_subj == old_subj  # same subject
                    or text.lower() == existing.text.lower()  # exact text match
                )
                if subjects_match:
                    # Corrections always overwrite; longer text preferred
                    if slot_type == "correction" or len(text) > len(existing.text):
                        existing.text = text
                        existing.slot_type = slot_type
                        existing.semantic_key = semantic_key
                        existing.ptc_tags = ptc_tags
                        existing.embedding = emb[0]
                        self._embeddings[idx] = emb[0]
                    existing.timestamp = now
                    existing.access_count += 1
                    existing.last_accessed = now
                    return idx

        slot = Slot(
            text=text,
            slot_type=slot_type,
            semantic_key=semantic_key,
            embedding=emb[0],
            ptc_tags=ptc_tags,
            timestamp=now,
            access_count=0,
            last_accessed=now,
        )

        if len(self.slots) >= self.max_slots:
            # Evict least recently accessed
            oldest_idx = min(range(len(self.slots)), key=lambda i: self.slots[i].last_accessed)
            self._remove_from_title_index(oldest_idx)
            self.slots[oldest_idx] = slot
            self._embeddings[oldest_idx] = emb[0]
            self._add_to_title_index(text, oldest_idx)
            return oldest_idx

        idx = len(self.slots)
        self.slots.append(slot)
        if self._embeddings is None:
            self._embeddings = emb.copy()
        else:
            self._embeddings = np.vstack([self._embeddings, emb])
        self._add_to_title_index(text, idx)
        return idx

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        type_filter: Optional[set] = None,
        min_score: float = 0.0,
    ) -> List[Tuple[Slot, float]]:
        """Retrieve top-k slots by cosine similarity.

        Args:
            query: Search query text.
            top_k: Number of results.
            type_filter: Only return slots of these types.
            min_score: Minimum similarity threshold.

        Returns:
            List of (slot, score) tuples, sorted by score descending.
        """
        if not self.slots or self._embeddings is None:
            return []

        q_emb = self.encoder.encode(query)
        sims = (q_emb @ self._embeddings.T)[0]

        now = time.time()
        query_tokens = set(query.lower().split())

        scored = []
        for i, sim in enumerate(sims):
            slot = self.slots[i]
            if type_filter and slot.slot_type not in type_filter:
                continue
            if sim < min_score:
                continue

            # Hybrid scoring: cosine + keyword overlap + subject-match bonus
            entry_tokens = set(slot.text.lower().split())
            overlap = len(query_tokens & entry_tokens) / max(len(query_tokens), 1)

            # Subject match: if query entity matches the PTC subject, strong bonus.
            # This is critical for chain traversal at high k where many entities
            # share the same predicate (e.g., "X KNOWS Y" vs "Z KNOWS X").
            subj = slot.ptc_tags.get('subj', '').lower()
            subj_match = any(qt == subj for qt in query_tokens) if subj else False

            # Starts-with bonus: entry subject matches a query token
            starts_with = any(
                len(qt) > 1 and slot.text.lower().startswith(qt)
                for qt in query_tokens
            )

            age_hours = (now - slot.timestamp) / 3600.0
            recency = 1.0 / (1.0 + 0.01 * age_hours)

            score = (float(sim) * 0.55
                     + overlap * 0.15
                     + (0.20 if subj_match else 0.0)
                     + (0.05 if starts_with and not subj_match else 0.0)
                     + recency * 0.05)
            scored.append((i, score))

        scored.sort(key=lambda x: x[1], reverse=True)

        results = []
        for i, sc in scored[:top_k]:
            slot = self.slots[i]
            slot.access_count += 1
            slot.last_accessed = now
            results.append((slot, sc))

        return results

    def retrieve_typed(
        self,
        query: str,
        relation_type: str,
        top_k: int = 3,
    ) -> List[Tuple[Slot, float]]:
        """Retrieve slots filtered by PTC predicate tag.

        Args:
            query: Search query.
            relation_type: PTC predicate to filter on (e.g. "KNOWS", "LIKES").
            top_k: Number of results.

        Returns:
            List of (slot, score) tuples matching the relation type.
        """
        if not self.slots or self._embeddings is None:
            return []

        q_emb = self.encoder.encode(query)
        sims = (q_emb @ self._embeddings.T)[0]
        now = time.time()

        scored = []
        for i, sim in enumerate(sims):
            slot = self.slots[i]
            if slot.ptc_tags.get('pred', '').upper() != relation_type.upper():
                continue
            scored.append((i, float(sim)))

        scored.sort(key=lambda x: x[1], reverse=True)

        results = []
        for i, sc in scored[:top_k]:
            slot = self.slots[i]
            slot.access_count += 1
            slot.last_accessed = now
            results.append((slot, sc))

        return results

    def _add_to_title_index(self, text: str, idx: int):
        """Index a slot by its bracketed title (if any)."""
        title = extract_title(text)
        if title:
            key = title.lower().strip()
            self.title_index.setdefault(key, []).append(idx)

    def _remove_from_title_index(self, idx: int):
        """Remove a slot index from the title index (for eviction)."""
        to_remove = []
        for key, indices in self.title_index.items():
            if idx in indices:
                indices.remove(idx)
                if not indices:
                    to_remove.append(key)
        for key in to_remove:
            del self.title_index[key]

    def title_lookup(self, title: str) -> List[Tuple[Slot, float]]:
        """O(1) lookup by page title — the primary bridge recovery mechanism.

        Tries exact match first, then substring containment.

        Args:
            title: The title to search for (e.g. "Dwarka").

        Returns:
            List of (slot, score) tuples.
        """
        title_lower = title.lower().strip()
        now = time.time()
        results = []

        # Priority 1: exact title match
        indices = self.title_index.get(title_lower, [])
        for idx in indices:
            slot = self.slots[idx]
            slot.access_count += 1
            slot.last_accessed = now
            results.append((slot, 1.0))

        if results:
            return results

        # Priority 2: title contains query or query contains title (alias handling)
        for key, indices in self.title_index.items():
            if title_lower in key or key in title_lower:
                for idx in indices:
                    slot = self.slots[idx]
                    slot.access_count += 1
                    slot.last_accessed = now
                    results.append((slot, 0.95))

        return results

    def get_all_titles(self) -> List[str]:
        """Return all indexed titles (for constrained bridge extraction)."""
        return list(self.title_index.keys())

    def text_search(self, entity: str, top_k: int = 5) -> List[Tuple[Slot, float]]:
        """Exact text-based search by entity name.

        Search priority:
        1. Title index (O(1) — for Wikipedia paragraphs)
        2. PTC subject exact match (for structured facts)
        3. Text starts-with (fallback)

        Args:
            entity: Entity name to search for.
            top_k: Max results.

        Returns:
            List of (slot, score) tuples where entity is the subject.
        """
        entity_lower = entity.lower().strip()
        now = time.time()
        results = []

        # Priority 1: Title index lookup (bridge recovery — A1/A3)
        title_results = self.title_lookup(entity)
        if title_results:
            return title_results[:top_k]

        # Priority 2: PTC subject exact match
        for slot in self.slots:
            subj = slot.ptc_tags.get('subj', '').lower()
            if subj == entity_lower:
                results.append((slot, 1.0))

        # Priority 3: text starts with entity name
        if not results:
            for slot in self.slots:
                if slot.text.lower().startswith(entity_lower):
                    results.append((slot, 0.9))

        # Priority 4: entity name appears anywhere in text (for natural language)
        if not results and len(entity_lower) > 2:
            for slot in self.slots:
                if entity_lower in slot.text.lower():
                    results.append((slot, 0.8))

        for slot, _ in results[:top_k]:
            slot.access_count += 1
            slot.last_accessed = now

        return results[:top_k]

    def clear(self):
        """Reset all slots."""
        self.slots.clear()
        self._embeddings = None
        self.title_index.clear()

    def __len__(self):
        return len(self.slots)
