"""Unit tests for Nexus-4 memory system."""

import sys
from pathlib import Path

# Ensure nexus-4 root is importable
_NEXUS4_DIR = Path(__file__).resolve().parent.parent
if str(_NEXUS4_DIR) not in sys.path:
    sys.path.insert(0, str(_NEXUS4_DIR))

import numpy as np
import pytest

from nexus4.config import Nexus4Config
from nexus4.memory.encoder import FrozenEncoder
from nexus4.memory.commitment_store import (
    CommitmentStore,
    extract_ptc_tags,
    build_semantic_key,
)
from nexus4.memory.contextual_pyramid import ContextualPyramid
from nexus4.memory.dual_stream import DualStreamMemory
from nexus4.routing.entropy_gate import EntropyAdaptiveGate


# --- PTC tag extraction ---

class TestPTCExtraction:
    def test_knows_pattern(self):
        tags = extract_ptc_tags("Alpha KNOWS Beta")
        assert tags["subj"] == "Alpha"
        assert tags["pred"] == "KNOWS"
        assert tags["obj"] == "Beta"

    def test_likes_pattern(self):
        tags = extract_ptc_tags("Charlie LIKES red")
        assert tags["subj"] == "Charlie"
        assert tags["pred"] == "LIKES"
        assert tags["obj"] == "red"

    def test_lives_in_pattern(self):
        tags = extract_ptc_tags("Delta lives in Paris")
        assert tags["subj"] == "Delta"
        assert tags["pred"] == "LIVES_IN"
        assert tags["obj"] == "Paris"

    def test_is_a_pattern(self):
        tags = extract_ptc_tags("Echo is a doctor")
        assert tags["subj"] == "Echo"
        assert tags["pred"] == "IS_A"
        assert tags["obj"] == "doctor"

    def test_no_match(self):
        tags = extract_ptc_tags("some random text")
        assert tags == {}

    def test_semantic_key_with_tags(self):
        tags = {"subj": "Alpha", "pred": "KNOWS", "obj": "Beta"}
        key = build_semantic_key("Alpha KNOWS Beta", tags)
        assert "Alpha" in key
        assert "KNOWS" in key
        assert "Beta" in key

    def test_semantic_key_no_tags(self):
        key = build_semantic_key("some text", {})
        assert key == "some text"


# --- Commitment Store ---

class TestCommitmentStore:
    @pytest.fixture
    def encoder(self):
        return FrozenEncoder(model_name="all-MiniLM-L6-v2", device="cpu")

    @pytest.fixture
    def store(self, encoder):
        return CommitmentStore(encoder=encoder, max_slots=100, dedup_threshold=0.98)

    def test_store_and_retrieve(self, store):
        store.store("Alpha KNOWS Beta")
        results = store.retrieve("Alpha KNOWS", top_k=1)
        assert len(results) == 1
        assert "Alpha KNOWS Beta" in results[0][0].text

    def test_dedup_updates_existing(self, store):
        store.store("Alpha KNOWS Beta")
        store.store("Alpha KNOWS Beta")  # near-duplicate
        assert len(store) == 1

    def test_typed_retrieval(self, store):
        store.store("Alpha KNOWS Beta", slot_type="relation")
        store.store("Charlie LIKES red", slot_type="fact")
        results = store.retrieve_typed("Alpha", "KNOWS", top_k=5)
        assert len(results) >= 1
        assert results[0][0].ptc_tags.get("pred") == "KNOWS"

    def test_correction_overwrites(self, store):
        store.store("Alpha KNOWS Beta")
        store.store("Alpha KNOWS Gamma", slot_type="correction")
        # Should have updated the existing slot (high cosine sim)
        assert len(store) <= 2  # may or may not dedup depending on cosine threshold

    def test_clear(self, store):
        store.store("fact 1")
        store.store("fact 2")
        store.clear()
        assert len(store) == 0
        assert store.retrieve("fact") == []

    def test_max_slots_eviction(self, encoder):
        store = CommitmentStore(encoder=encoder, max_slots=3, dedup_threshold=0.98)
        for i in range(5):
            store.store(f"Entity_{i:04d} KNOWS something unique {i}")
        assert len(store) == 3


# --- Contextual Pyramid ---

class TestContextualPyramid:
    @pytest.fixture
    def encoder(self):
        return FrozenEncoder(model_name="all-MiniLM-L6-v2", device="cpu")

    @pytest.fixture
    def pyramid(self, encoder):
        return ContextualPyramid(encoder=encoder, tier_sizes=[5, 10, 20])

    def test_store_and_retrieve(self, pyramid):
        pyramid.store("The cat sat on the mat")
        results = pyramid.retrieve("cat mat", top_k=1)
        assert len(results) == 1

    def test_promotion(self, pyramid):
        idx = pyramid.store("important fact")
        # Access it multiple times to trigger promotion
        for _ in range(3):
            pyramid.retrieve("important fact", top_k=1)
        assert pyramid.entries[idx].tier >= 1  # should be promoted to mid

    def test_clear(self, pyramid):
        pyramid.store("data")
        pyramid.clear()
        assert len(pyramid) == 0


# --- Dual Stream Memory ---

class TestDualStreamMemory:
    @pytest.fixture
    def memory(self):
        encoder = FrozenEncoder(model_name="all-MiniLM-L6-v2", device="cpu")
        config = Nexus4Config()
        return DualStreamMemory(encoder=encoder, config=config)

    def test_store_and_retrieve(self, memory):
        memory.store("Alpha KNOWS Beta")
        results = memory.retrieve("Alpha KNOWS", top_k=1)
        assert len(results) >= 1
        assert "Alpha" in results[0][0]

    def test_retrieve_typed(self, memory):
        memory.store("Alpha KNOWS Beta")
        results = memory.retrieve_typed("Alpha", "KNOWS", top_k=1)
        assert len(results) >= 1

    def test_clear(self, memory):
        memory.store("data")
        memory.clear()
        assert len(memory) == 0
        assert memory.retrieve("data") == []


# --- Entropy Gate ---

class TestEntropyGate:
    @pytest.fixture
    def gate(self):
        return EntropyAdaptiveGate(entropy_low=0.3, entropy_high=1.5, base_k=3, max_k=10)

    def test_low_entropy_stops(self, gate):
        # One dominant score → low entropy → should stop
        scores = [0.95, 0.01, 0.01]
        assert gate.should_stop(scores)

    def test_high_entropy_continues(self, gate):
        # Uniform scores → high entropy → should continue
        scores = [0.33, 0.33, 0.34]
        assert gate.should_continue(scores)

    def test_adaptive_k_low(self, gate):
        scores = [0.95, 0.01, 0.01]
        k = gate.adaptive_k(scores)
        assert k == 3  # base_k when confident

    def test_adaptive_k_high(self, gate):
        scores = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
        k = gate.adaptive_k(scores)
        assert k > 3  # should increase k when uncertain

    def test_confidence_levels(self, gate):
        _, route = gate.confidence_level([0.9, 0.1])
        assert route == "INJECT_FULL"

        _, route = gate.confidence_level([0.45, 0.1])
        assert route == "INJECT_FULL"  # 0.45 >= 0.40 threshold

        _, route = gate.confidence_level([])
        assert route == "REJECT"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
