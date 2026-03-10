"""Nexus-4 configuration dataclass with all hyperparameters.

Anti-pattern guards documented inline. Violating any WILL break the system.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Nexus4Config:
    """Central configuration for all Nexus-4 components."""

    # --- LLM ---
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    use_4bit: bool = True
    device: str = "auto"  # "auto", "cuda", "cpu"
    max_new_tokens: int = 128
    temperature: float = 0.1  # < 0.15 threshold → greedy decoding
    repetition_penalty: float = 1.15
    max_context_length: int = 4096

    # --- Encoder ---
    # ANTI-PATTERN: NEVER use BiLSTM (L-025).
    # ANTI-PATTERN: NEVER use d_key < 256 (D-199).
    encoder_model: str = "all-MiniLM-L6-v2"
    d_embed: int = 384  # output dim of all-MiniLM-L6-v2
    d_key: int = 512  # D-199: must be >= 256

    # --- Commitment Store (L-362, D-422) ---
    # Hard slot assignment — soft gating plateaus at 1/n accuracy (L-362)
    max_slots: int = 10000
    write_gate_threshold: float = 0.7  # novelty must exceed this to write
    dedup_threshold: float = 0.98  # Nexus-3 D-377: prevents fact merging at high k
    slot_types: List[str] = field(default_factory=lambda: [
        "identity", "fact", "relation", "rule", "correction",
    ])

    # --- Contextual Pyramid ---
    pyramid_tier_sizes: List[int] = field(default_factory=lambda: [100, 500, 2000])
    pyramid_recency_weight: float = 0.1  # boost for recent tier

    # --- Meta Router ---
    # ANTI-PATTERN: K=3 ceiling is architecture-intrinsic (D-329) — must allow dynamic depth.
    # ANTI-PATTERN: NEVER use output softmax for routing (D-108/D-109).
    # ANTI-PATTERN: NEVER use per-hop shared projections for N>=3 (L-036).
    max_hops: int = 7  # breaks K=3 ceiling (D-329)
    stop_threshold: float = 0.85  # entropy-based stop signal
    default_k: int = 3  # D-261: selective top-3 beats top-10
    max_k: int = 10  # adaptive k ceiling

    # --- Entropy Gate (D-108, D-109) ---
    # Uses memory attention (15x larger gaps than output softmax)
    entropy_low: float = 0.3  # below → confident, stop
    entropy_high: float = 1.5  # above → uncertain, continue + increase k

    # --- Reasoning ---
    # ANTI-PATTERN: NEVER use intermediate supervision weight < 0.5.
    # ANTI-PATTERN: NEVER use sparse attention (L-001).
    # ANTI-PATTERN: NEVER use shortcut adapters (D-413, D-435).
    intermediate_supervision_weight: float = 1.0  # must be >= 0.5
    narrative_format: bool = True  # D-316: +33pp EM over entity lists

    # --- Bridge Extraction (D-422, L-339) ---
    # Semantic-anchored queries: medium-quality descriptors +15.8pp over exact names
    bridge_max_tokens: int = 30

    # --- Generation ---
    # ANTI-PATTERN: NEVER use apply_chat_template(return_tensors='pt') (L-347).
    greedy_temp_threshold: float = 0.15  # temp below this → greedy decoding
    top_p: float = 0.9
    lora_adapter_path: Optional[str] = None  # path to LoRA adapter directory

    # --- Retrieval ---
    hybrid_retrieval: bool = True  # cosine + keyword overlap
    keyword_weight: float = 0.15
    starts_with_bonus: float = 0.10
    cosine_weight: float = 0.75
    recency_weight: float = 0.10

    # --- Benchmarks ---
    max_tool_calls: int = 3
    tool_call_pattern: str = r'\[\s*(?:TOOL_?CALL|TOOLCall\w*|Tool_?Call)\s*:\s*(\w+)\s*\|\s*(.+?)\s*\]'
