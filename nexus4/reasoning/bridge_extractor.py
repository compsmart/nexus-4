"""Bridge Extractor — constrained title-aware extraction for multi-hop chains.

Key findings:
- D-422: Semantic descriptors +15.8pp over exact entity names at hop-2.
- L-339: Discriminative queries improve retrieval precision.
- D-807: Don't widen hop-1 k — fix hop-2 lookup instead.

Bridge Recovery Pipeline:
1. Generate candidate titles from hop-1 evidence
2. Score candidates with heuristic bridge scorer (canonical priors)
3. Prune to top 2-3 survivors
4. LLM tiebreak only if needed (not over full candidate set)
5. Fallback: LLM free extraction
"""

import logging
import re
from typing import Dict, List, Optional, Set, Tuple

log = logging.getLogger(__name__)

# Patterns indicating event/work/composite titles (penalized as bridge candidates)
_EVENT_PATTERNS = [
    re.compile(r'\bvs\.?\b', re.IGNORECASE),           # "X vs Y"
    re.compile(r'\b\d{4}\b.*\b(tour|championship|season|edition)\b', re.IGNORECASE),
    re.compile(r'\b(session|sessions|recording|recordings)\b', re.IGNORECASE),
    re.compile(r'\b(episode|season\s+\d|series\s+\d)\b', re.IGNORECASE),
]

# Parenthetical disambiguators suggesting canonical entity pages
_DISAMBIG_PATTERN = re.compile(r'\(([^)]+)\)$')

# Common page-type priors: person/place/org > event/work
_CANONICAL_DISAMBIGS = frozenset({
    'actor', 'actress', 'singer', 'musician', 'composer', 'director', 'writer',
    'author', 'politician', 'athlete', 'boxer', 'footballer', 'artist',
    'band', 'company', 'organization', 'city', 'town', 'village', 'country',
    'state', 'river', 'mountain', 'island', 'lake', 'building', 'university',
})


class BridgeExtractor:
    """Extracts bridge entities for multi-hop chain traversal."""

    def __init__(self, llm=None):
        self.llm = llm

    def extract_bridge(
        self,
        question: str,
        retrieved_texts: List[str],
        chain_so_far: Optional[List[str]] = None,
        known_titles: Optional[List[str]] = None,
    ) -> Optional[str]:
        """Extract the bridge entity that connects current evidence to the next hop.

        Pipeline: candidate generation → heuristic scoring → prune → LLM tiebreak → fallback.
        """
        # Constrained extraction against known titles
        if known_titles:
            result = self._constrained_extract(
                question, retrieved_texts, chain_so_far, known_titles
            )
            if result:
                return result

        # Fallback: LLM-based extraction
        if self.llm is not None:
            return self._extract_bridge_llm(question, retrieved_texts, chain_so_far)
        return self._extract_bridge_pattern(question, retrieved_texts, chain_so_far)

    def _constrained_extract(
        self,
        question: str,
        retrieved_texts: List[str],
        chain_so_far: Optional[List[str]],
        known_titles: List[str],
    ) -> Optional[str]:
        """Candidate generation → heuristic scoring → prune → LLM tiebreak.

        Replaces naive "give all candidates to LLM" with structured scoring.
        """
        question_lower = question.lower()
        chain_lower: Set[str] = set()
        if chain_so_far:
            chain_lower = {c.lower() for c in chain_so_far}

        combined_text = " ".join(retrieved_texts[:5]).lower()

        # Detect hop-1 topic: extract [Title] from first retrieved text
        hop1_topics = set()
        for text in retrieved_texts[:2]:
            m = re.match(r'^\[([^\]]+)\]', text)
            if m:
                hop1_topics.add(m.group(1).strip().lower())

        # Step 1: Generate candidates (titles mentioned in hop-1 evidence)
        candidates = []
        for title in known_titles:
            title_lower = title.lower()
            if title_lower in question_lower:
                continue
            if title_lower in chain_lower:
                continue
            if title_lower in hop1_topics:
                continue
            if title_lower in combined_text:
                candidates.append(title)

        if not candidates:
            return None

        if len(candidates) == 1:
            log.info("Constrained bridge: single match '%s'", candidates[0])
            return candidates[0]

        # Step 2: Score each candidate with heuristic bridge scorer
        scored = []
        for title in candidates:
            score = self._bridge_score(title, question, retrieved_texts, hop1_topics)
            scored.append((title, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        log.info("Bridge candidates scored: %s",
                 [(t, f"{s:.2f}") for t, s in scored[:5]])

        # Step 3: Prune to top survivors
        top_score = scored[0][1]
        # Keep candidates within 0.15 of the top score, max 3
        survivors = [(t, s) for t, s in scored if s >= top_score - 0.15][:3]

        if len(survivors) == 1:
            log.info("Constrained bridge: clear winner '%s' (%.2f)", survivors[0][0], survivors[0][1])
            return survivors[0][0]

        # Step 4: LLM tiebreak over top 2-3 only (not full candidate set)
        survivor_titles = [t for t, _ in survivors]
        if self.llm is not None:
            return self._llm_choose(question, retrieved_texts, survivor_titles,
                                    chain_so_far, hop1_topics=hop1_topics)

        # No LLM — return highest-scored
        return survivors[0][0]

    def _bridge_score(
        self,
        title: str,
        question: str,
        retrieved_texts: List[str],
        hop1_topics: Set[str],
    ) -> float:
        """Score a candidate bridge title using heuristic priors.

        Scoring components:
        - title_compactness: shorter canonical titles preferred
        - canonical_entity_prior: person/place/org > event/work
        - relation_proximity: appears near key relation phrases
        - event_penalty: composite/event/session titles penalized
        - superstring_penalty: titles containing another candidate penalized
        """
        score = 0.5  # baseline
        title_lower = title.lower()
        words = title.split()
        n_words = len(words)

        # --- Title compactness (0 to +0.20) ---
        # 1-3 word titles get full bonus; longer titles get less
        if n_words <= 2:
            score += 0.20
        elif n_words <= 3:
            score += 0.15
        elif n_words <= 5:
            score += 0.05
        # 6+ words: no bonus

        # --- Canonical entity prior (+0.15 for person/place/org) ---
        disambig_match = _DISAMBIG_PATTERN.search(title)
        if disambig_match:
            disambig = disambig_match.group(1).lower().strip()
            if disambig in _CANONICAL_DISAMBIGS:
                score += 0.15  # "(boxer)", "(singer)", "(city)" etc.
            elif any(w in disambig for w in ('film', 'album', 'song', 'tv', 'book')):
                score -= 0.05  # "(film)" — could be bridge but less likely

        # --- Event/work title penalty (-0.15 to -0.25) ---
        for pattern in _EVENT_PATTERNS:
            if pattern.search(title):
                score -= 0.20
                break

        # Composite titles with "and" connecting entities
        if ' and ' in title_lower and n_words >= 5:
            score -= 0.15

        # Very long titles are rarely bridge entities
        if len(title) > 50:
            score -= 0.15
        elif len(title) > 35:
            score -= 0.05

        # --- Relation proximity (+0.10 to +0.30) ---
        # Check if the title appears near relation-indicating phrases in hop-1
        relation_bonus = self._relation_proximity_score(
            title_lower, retrieved_texts, question
        )
        score += relation_bonus

        # --- Page-type prior ---
        # Titles that are just a person's name (2-3 capitalized words, no parens)
        if (2 <= n_words <= 3
                and not disambig_match
                and all(w[0].isupper() for w in words if w[0].isalpha())):
            score += 0.10  # likely a person/place name

        return score

    @staticmethod
    def _relation_proximity_score(
        title_lower: str,
        retrieved_texts: List[str],
        question: str,
    ) -> float:
        """Score how close a title mention is to a bridge-indicating relation.

        Bridge entities tend to appear as:
        - object of "created by", "directed by", "born in", "written by"
        - subject of "is a" definitions
        - target of action phrases ("attack on X", "visit to X")
        """
        # Relation phrases that indicate the bridge entity
        bridge_relations = [
            'created by', 'directed by', 'written by', 'composed by', 'produced by',
            'founded by', 'designed by', 'invented by', 'discovered by',
            'born in', 'located in', 'based in', 'set in', 'filmed in',
            'attack on', 'battle of', 'siege of', 'visit to',
            'member of', 'part of', 'founder of', 'creator of',
            'married to', 'son of', 'daughter of', 'brother of',
        ]

        best = 0.0
        for text in retrieved_texts[:3]:
            text_lower = text.lower()
            title_pos = text_lower.find(title_lower)
            if title_pos < 0:
                continue

            # Check if any relation phrase appears within 50 chars of the title
            for rel in bridge_relations:
                rel_pos = text_lower.find(rel)
                if rel_pos < 0:
                    continue
                distance = abs(title_pos - rel_pos)
                if distance < 30:
                    best = max(best, 0.25)
                elif distance < 60:
                    best = max(best, 0.15)
                elif distance < 100:
                    best = max(best, 0.05)

        return best

    def _llm_choose(
        self,
        question: str,
        retrieved_texts: List[str],
        candidates: List[str],
        chain_so_far: Optional[List[str]],
        hop1_topics: Optional[Set[str]] = None,
    ) -> Optional[str]:
        """Ask LLM to choose among 2-3 pre-scored survivor candidates."""
        context = "\n".join(f"- {t[:200]}" for t in retrieved_texts[:3])
        candidate_list = "\n".join(f"  {i+1}. {c}" for i, c in enumerate(candidates))

        chain_note = ""
        if chain_so_far:
            chain_note = f"\nAlready found: {' → '.join(chain_so_far)}. Choose the NEXT topic."

        topic_note = ""
        if hop1_topics:
            topic_note = (
                f"\nWe already have information about: {', '.join(hop1_topics)}. "
                "Choose the entity whose Wikipedia article would contain "
                "the missing fact needed to answer the question."
            )

        messages = [
            {"role": "system", "content": (
                "You are choosing which Wikipedia article to look up next to answer a multi-hop question. "
                "The retrieved facts are from one article. You need the bridge entity — "
                "the person, place, or thing mentioned in these facts whose own article "
                "contains the missing information needed for the answer. "
                "Reply with ONLY the exact name from the options, nothing else."
            )},
            {"role": "user", "content": (
                f"Question: {question}\n\nEvidence:\n{context}"
                f"{chain_note}{topic_note}\n\nOptions:\n{candidate_list}\n\nBest bridge entity:"
            )},
        ]

        try:
            response = self.llm.generate(messages, max_new_tokens=20, greedy=True)
            choice = response.strip().strip('"').strip("'").strip()

            # Match response to a candidate (fuzzy)
            choice_lower = choice.lower()
            for c in candidates:
                if c.lower() in choice_lower or choice_lower in c.lower():
                    log.info("Bridge LLM tiebreak: chose '%s' from %s", c, candidates)
                    return c

            # If no match, return first candidate (highest heuristic score)
            log.info("Bridge LLM response '%s' didn't match, using top-scored '%s'",
                     choice, candidates[0])
            return candidates[0]

        except Exception as e:
            log.warning("LLM tiebreak failed: %s, using top-scored '%s'", e, candidates[0])
            return candidates[0]

    def _extract_bridge_llm(
        self,
        question: str,
        retrieved_texts: List[str],
        chain_so_far: Optional[List[str]] = None,
    ) -> Optional[str]:
        """Use LLM to identify the bridge entity (free extraction fallback)."""
        context = "\n".join(f"- {t}" for t in retrieved_texts[:5])

        # Build prompt with chain context to prevent re-extraction
        chain_note = ""
        if chain_so_far:
            chain_note = f"\nAlready found: {' → '.join(chain_so_far)}. Find the NEXT entity, not these."

        messages = [
            {"role": "system", "content": (
                "You are a bridge entity extractor. Given a question and retrieved facts, "
                "identify the key NAMED ENTITY (person, place, thing) that connects the "
                "known information to the answer. "
                "Respond with ONLY the entity name (1-4 words max). No descriptions."
            )},
            {"role": "user", "content": (
                f"Question: {question}\n\nRetrieved facts:\n{context}"
                f"{chain_note}\n\nBridge entity name:"
            )},
        ]

        try:
            response = self.llm.generate(messages, max_new_tokens=30, greedy=True)
            bridge = response.strip().strip('"').strip("'")

            if not bridge or len(bridge) >= 100:
                return self._extract_bridge_pattern(question, retrieved_texts, chain_so_far)

            # Clean verbose LLM output to just the entity name
            if " " in bridge and len(bridge.split()) > 4:
                combined = " ".join(retrieved_texts).lower()
                question_words = set(question.lower().split())
                chain_words = set()
                if chain_so_far:
                    chain_words = {w.lower() for c in chain_so_far for w in c.split()}

                for token in bridge.replace(",", " ").replace(".", " ").split():
                    clean = token.strip(".,;:()'\"")
                    if (len(clean) > 1
                            and clean.lower() in combined
                            and clean.lower() not in question_words
                            and clean.lower() not in chain_words):
                        return clean

                first = bridge.split()[0].strip(".,;:()'\"")
                if first:
                    return first

            return bridge if bridge else None

        except Exception as e:
            log.warning("Bridge LLM extraction failed: %s", e)

        return self._extract_bridge_pattern(question, retrieved_texts, chain_so_far)

    def _extract_bridge_pattern(
        self,
        question: str,
        retrieved_texts: List[str],
        chain_so_far: Optional[List[str]] = None,
    ) -> Optional[str]:
        """Pattern-based bridge extraction (no LLM needed)."""
        combined_text = " ".join(retrieved_texts[:5])
        question_lower = question.lower()
        chain_lower = set()
        if chain_so_far:
            chain_lower = {c.lower() for c in chain_so_far}

        # Find proper nouns not in the question or chain
        proper_nouns = set()
        for match in re.finditer(r'\b([A-Z][a-z]+(?:_\d+)?(?:\s+[A-Z][a-z]+)*)\b', combined_text):
            candidate = match.group(1)
            if (candidate.lower() not in question_lower
                    and candidate.lower() not in chain_lower
                    and len(candidate) > 1):
                proper_nouns.add(candidate)

        if proper_nouns:
            # Prefer longer names (more specific)
            return sorted(proper_nouns, key=len, reverse=True)[0]
        return None

    def build_semantic_query(
        self,
        entity: str,
        relation_type: Optional[str] = None,
        original_question: Optional[str] = None,
    ) -> str:
        """Build a discriminative semantic query for the next hop (L-339).

        Args:
            entity: Bridge entity name.
            relation_type: Optional relationship type (e.g. "KNOWS", "LIKES").
            original_question: Original question for context.

        Returns:
            Semantic query string for next-hop retrieval.
        """
        if relation_type:
            return f"{entity} {relation_type}"
        return entity
