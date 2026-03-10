"""Chain-of-Memory Reasoner — multi-hop reasoning with narrative accumulation.

Key findings:
- D-316: Narrative accumulation +33pp EM over entity lists at k=10.
- D-329: K=3 ceiling is architecture-intrinsic → dynamic depth needed.
- Nexus-3 Run 7: Original question + chain-so-far at each hop prevents re-extraction.
- Nexus-3 Run 7: Chain-accumulation context augments bridge question.

Strategy:
1. Try PTC-based chain traversal first (fast, deterministic, no LLM needed).
   This works when facts are structured ("Alpha KNOWS Bravo").
2. Fall back to LLM bridge extraction for unstructured/complex queries.
"""

import logging
import re
from typing import Dict, List, Optional, Tuple

from .bridge_extractor import BridgeExtractor

log = logging.getLogger(__name__)


class ChainOfMemoryReasoner:
    """Multi-hop reasoning with narrative accumulation and bridge-guided retrieval."""

    def __init__(
        self,
        memory,
        bridge_extractor: BridgeExtractor,
        max_hops: int = 7,
        top_k_per_hop: int = 8,
    ):
        self.memory = memory
        self.bridge_extractor = bridge_extractor
        self.max_hops = max_hops
        self.top_k_per_hop = top_k_per_hop

    def reason(
        self,
        question: str,
        initial_results: Optional[List[Tuple[str, float]]] = None,
    ) -> Dict[str, object]:
        """Perform multi-hop chain-of-memory reasoning.

        Strategy:
        1. Detect if question is a chain traversal query (e.g., "following KNOWS links N times").
        2. If so, use fast PTC-based chain following (no LLM calls).
        3. Otherwise, use semantic retrieval + optional LLM bridge extraction.

        Args:
            question: The original question.
            initial_results: Optional pre-retrieved (text, score) pairs.

        Returns:
            Dict with: narrative, chain, hops_used, bridge_entities, per_hop_scores
        """
        # Check for chain traversal query pattern
        chain_result = self._try_chain_traversal(question)
        if chain_result is not None:
            return chain_result

        # Fall back to semantic multi-hop retrieval
        return self._semantic_multihop(question, initial_results)

    def _try_chain_traversal(self, question: str) -> Optional[Dict[str, object]]:
        """Try to handle as a structured chain traversal query.

        Detects patterns like:
        - "Starting from Alpha, following KNOWS links 3 times, who do you reach?"
        - "Alpha knows someone. Who does that person know?"
        - "Following 2 links from Alpha?"

        Returns None if the question doesn't match chain patterns.
        """
        q_lower = question.lower()

        # Pattern 1: "Starting from X, following VERB links N times"
        m = re.search(
            r'(?:starting\s+from|from)\s+(\S+).*?(?:follow\w*)\s+(\w+)\s+(?:links?\s+)?(\d+)\s+(?:times?|hops?|steps?)',
            q_lower,
        )
        if m:
            start_entity = m.group(1).rstrip(',')
            relation = m.group(2).upper()
            n_hops = int(m.group(3))
            return self._follow_chain(start_entity, relation, n_hops, question)

        # Pattern 2: "Following N links from X"
        m = re.search(
            r'follow\w*\s+(\d+)\s+(?:links?\s+)?(?:from)\s+(\S+)',
            q_lower,
        )
        if m:
            n_hops = int(m.group(1))
            start_entity = m.group(2).rstrip('?,.')
            return self._follow_chain(start_entity, None, n_hops, question)

        # Pattern 3: "X knows someone. Who does that person know?"
        # or "X trusts Y, Y trusts Z..." — detect by presence of chain entities
        m = re.search(
            r'(\w+)\s+(knows|trusts|links|befriends)\s+(\w+).*?(?:follow|reach|who)',
            q_lower,
        )
        if m:
            start_entity = m.group(1)
            relation = m.group(2).upper()
            # Try to extract hop count
            hop_m = re.search(r'(\d+)\s+(?:links?|hops?|steps?|times?)', q_lower)
            n_hops = int(hop_m.group(1)) if hop_m else 2
            return self._follow_chain(start_entity, relation, n_hops, question)

        # Pattern 4: "X=..., Y=..., W=..." type mapping chains
        m = re.search(r'x\s*=\s*(\w+)', q_lower)
        if m:
            start_entity = m.group(1)
            # Extract relation
            rel_m = re.search(r'(\w+)\s+(\w+)\s+y', q_lower)
            relation = rel_m.group(2).upper() if rel_m else None
            hop_m = re.search(r'(\d+)\s+(?:steps?|hops?|links?|times?)', q_lower)
            n_hops = int(hop_m.group(1)) if hop_m else 3
            return self._follow_chain(start_entity, relation, n_hops, question)

        return None

    def _follow_chain(
        self,
        start_entity: str,
        relation: Optional[str],
        n_hops: int,
        question: str,
    ) -> Dict[str, object]:
        """Follow a chain of relations from start_entity for n_hops.

        Uses text_search for exact entity lookup (fast, deterministic).
        """
        # Normalize entity casing: try to find it in memory
        start = self._resolve_entity(start_entity)
        chain = []
        bridge_entities = [start]
        per_hop_scores = []
        current = start

        for hop in range(n_hops):
            # Text search for facts where current entity is the subject
            results = self.memory.text_search(current, top_k=10)

            if not results:
                # Fall back to semantic search
                results = self.memory.retrieve(current, top_k=self.top_k_per_hop)

            if not results:
                break

            # Find the fact that links current to the next entity
            next_entity = None
            best_fact = None

            for text, score in results:
                chain.append(text)
                per_hop_scores.append(score)

                # Extract the object from PTC tags via re-parsing
                from ..memory.commitment_store import extract_ptc_tags
                tags = extract_ptc_tags(text)

                if tags and tags.get('subj', '').lower() == current.lower():
                    # If we have a relation filter, apply it
                    if relation is None or tags.get('pred', '').upper() == relation:
                        next_entity = tags['obj']
                        best_fact = text
                        break
                    # Also check for approximate relation match
                    pred = tags.get('pred', '').upper()
                    if relation and relation.rstrip('S') in pred:
                        next_entity = tags['obj']
                        best_fact = text
                        break

            if next_entity is None:
                # Try to extract from unstructured text
                for text, score in results:
                    # Look for "current VERB something" pattern
                    pattern = re.compile(
                        rf'^{re.escape(current)}\s+\w+\s+(.+?)\.?\s*$',
                        re.IGNORECASE,
                    )
                    m = pattern.match(text)
                    if m:
                        next_entity = m.group(1).strip()
                        best_fact = text
                        break

            if next_entity is None:
                break

            bridge_entities.append(next_entity)
            current = next_entity

        # Build narrative from chain facts
        narrative = self._build_narrative(chain)

        return {
            "narrative": narrative,
            "chain": chain,
            "hops_used": len(per_hop_scores),
            "bridge_entities": bridge_entities,
            "per_hop_scores": per_hop_scores,
        }

    def _resolve_entity(self, name: str) -> str:
        """Resolve entity name casing from memory.

        The query may have lowercase but memory stores proper case.
        """
        name_lower = name.lower()
        # Check commitment store for PTC subjects
        for slot in self.memory.commitment.slots:
            subj = slot.ptc_tags.get('subj', '')
            if subj.lower() == name_lower:
                return subj
        # Check if any text starts with this entity
        for slot in self.memory.commitment.slots:
            first_word = slot.text.split()[0] if slot.text else ''
            if first_word.lower() == name_lower:
                return first_word
        # Return original with first letter capitalized as fallback
        return name[0].upper() + name[1:] if name else name

    def _semantic_multihop(
        self,
        question: str,
        initial_results: Optional[List[Tuple[str, float]]] = None,
    ) -> Dict[str, object]:
        """Semantic multi-hop retrieval with title-aware bridge recovery.

        Phase A bridge recovery pipeline:
        1. Retrieve hop-1 results (entity-aware or semantic)
        2. Extract bridge via constrained title matching (not free-generation)
        3. Look up bridge via title index (exact O(1)), then text_search, then semantic
        4. If bridge confidence is low and we have few paragraphs, use full-context fallback
        """
        # Hop 1: initial retrieval
        if initial_results:
            hop1_results = initial_results
        else:
            hop1_results = self.memory.retrieve(question, top_k=self.top_k_per_hop)

        if not hop1_results:
            # Full-context fallback: if we have stored paragraphs, feed them all
            return self._full_context_fallback(question)

        chain = []
        seen_texts = set()
        bridge_entities = []
        per_hop_scores = []

        # Process hop 1
        hop1_texts = []
        hop1_scores = []
        for text, score in hop1_results:
            if text not in seen_texts:
                seen_texts.add(text)
                chain.append(text)
                hop1_texts.append(text)
                hop1_scores.append(score)

        per_hop_scores.append(max(hop1_scores) if hop1_scores else 0.0)
        current_texts = hop1_texts
        chain_so_far = []

        # Get known titles for constrained bridge extraction
        known_titles = self.memory.get_all_titles()

        # Multi-hop: extract bridge → title lookup → retrieve → accumulate
        for hop in range(1, self.max_hops):
            bridge = self.bridge_extractor.extract_bridge(
                question=question,
                retrieved_texts=current_texts,
                chain_so_far=chain_so_far,
                known_titles=known_titles if known_titles else None,
            )

            if not bridge:
                break

            bridge_entities.append(bridge)
            chain_so_far.append(bridge)

            # Bridge recovery: title lookup → text_search → semantic (in priority order)
            hop_results = self._bridge_lookup(bridge, question, chain_so_far)

            new_texts = []
            hop_scores = []
            for text, score in hop_results:
                if text not in seen_texts:
                    seen_texts.add(text)
                    chain.append(text)
                    new_texts.append(text)
                    hop_scores.append(score)

            if not new_texts:
                break

            per_hop_scores.append(max(hop_scores) if hop_scores else 0.0)
            current_texts = new_texts

        # If multi-hop produced thin results, try full-context fallback
        if len(chain) <= 1 and len(per_hop_scores) <= 1:
            fallback = self._full_context_fallback(question)
            if fallback["chain"]:
                return fallback

        # Order chain: chain subjects first
        ordered_chain = self._order_chain(chain, bridge_entities)
        narrative = self._build_narrative(ordered_chain)

        return {
            "narrative": narrative,
            "chain": ordered_chain,
            "hops_used": len(per_hop_scores),
            "bridge_entities": bridge_entities,
            "per_hop_scores": per_hop_scores,
        }

    def _bridge_lookup(
        self,
        bridge: str,
        question: str,
        chain_so_far: List[str],
    ) -> List[Tuple[str, float]]:
        """Look up a bridge entity using the title→text→semantic fallback chain.

        Priority:
        1. Title index lookup (O(1), exact match on page titles)
        2. Text search (PTC subject match, starts-with, substring)
        3. Semantic search with chain context (cosine similarity)
        """
        # Priority 1: title lookup (the key bridge recovery fix)
        results = self.memory.title_lookup(bridge)
        if results:
            log.info("Bridge '%s' found via title lookup (%d results)", bridge, len(results))
            return results

        # Priority 2: text search (covers PTC subjects and starts-with)
        results = self.memory.text_search(bridge, top_k=self.top_k_per_hop)
        if results:
            log.info("Bridge '%s' found via text search (%d results)", bridge, len(results))
            return results

        # Priority 3: semantic search with chain context
        hop_query = f"{question}\n[Chain so far: {' → '.join(chain_so_far)}]"
        results = self.memory.retrieve(hop_query, top_k=self.top_k_per_hop)
        if results:
            log.info("Bridge '%s' found via semantic search (%d results)", bridge, len(results))
        return results

    def _full_context_fallback(self, question: str) -> Dict[str, object]:
        """Feed ALL stored texts to the LLM when bridge confidence is low.

        For HotpotQA (10 paragraphs, ~2000 tokens), this fits within the
        4096 context window. Lets the LLM do its own reasoning.
        """
        all_texts = self.memory.get_all_texts()
        if not all_texts or len(all_texts) > 20:
            # Too many texts — don't use fallback (would overflow context)
            return {
                "narrative": "",
                "chain": [],
                "hops_used": 0,
                "bridge_entities": [],
                "per_hop_scores": [],
            }

        log.info("Full-context fallback: feeding %d texts to LLM", len(all_texts))
        narrative = self._build_narrative(all_texts)
        return {
            "narrative": narrative,
            "chain": all_texts,
            "hops_used": 1,
            "bridge_entities": [],
            "per_hop_scores": [0.5],  # moderate confidence
        }

    def _order_chain(self, chain: List[str], bridge_entities: List[str]) -> List[str]:
        """Order chain texts: chain-relevant first, then distractors."""
        if not bridge_entities or len(chain) <= 1:
            return chain

        chain_entities = set()
        if chain:
            first_word = chain[0].split()[0].lower() if chain[0] else ""
            chain_entities.add(first_word)
        for be in bridge_entities:
            chain_entities.add(be.lower())

        def chain_score(text):
            first_word = text.split()[0].lower() if text else ""
            if first_word in chain_entities:
                try:
                    entities_list = [chain[0].split()[0].lower()] + [e.lower() for e in bridge_entities]
                    return entities_list.index(first_word)
                except ValueError:
                    pass
            return len(bridge_entities) + 1

        chain_texts = sorted([t for t in chain if chain_score(t) <= len(bridge_entities)], key=chain_score)
        other_texts = [t for t in chain if chain_score(t) > len(bridge_entities)]
        return chain_texts + other_texts

    def _build_narrative(self, chain: List[str]) -> str:
        """Build narrative context from chain texts (D-316 format)."""
        if not chain:
            return ""
        parts = []
        for i, text in enumerate(chain):
            if i == 0:
                parts.append(text)
            else:
                parts.append(f"Furthermore, {text}")
        return " ".join(parts)
