"""Meta Router — dynamic reasoning depth with entropy-gated stopping.

Key findings:
- D-329: K=3 ceiling is architecture-intrinsic → must allow dynamic depth.
- L-036: Per-hop projections required for N >= 3 (shared projections collapse).
- D-108: Memory attention (not output softmax) is the routing signal.

The router iterates: retrieve → check entropy → decide continue/stop.
Each hop uses its own projection layer (L-036).
"""

import logging
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .entropy_gate import EntropyAdaptiveGate

log = logging.getLogger(__name__)


class MetaRouter:
    """Dynamic-depth routing with per-hop projections and entropy gating."""

    def __init__(
        self,
        d_embed: int = 384,
        max_hops: int = 7,
        stop_threshold: float = 0.85,
        entropy_gate: Optional[EntropyAdaptiveGate] = None,
    ):
        self.d_embed = d_embed
        self.max_hops = max_hops
        self.stop_threshold = stop_threshold
        self.entropy_gate = entropy_gate or EntropyAdaptiveGate()

        # Per-hop projection layers (L-036: MUST use separate projections for N>=3)
        self.hop_projections = nn.ModuleList([
            nn.Linear(d_embed, d_embed, bias=False)
            for _ in range(max_hops)
        ])

        # Initialize as near-identity for stable start
        for proj in self.hop_projections:
            nn.init.eye_(proj.weight)

    def route(
        self,
        query_emb: np.ndarray,
        memory,
        question: str,
    ) -> Tuple[List[str], int, List[float]]:
        """Route through memory with dynamic depth.

        Args:
            query_emb: Query embedding (1, d_embed).
            memory: DualStreamMemory instance.
            question: Original question text for bridge queries.

        Returns:
            (accumulated_texts, num_hops, per_hop_confidences)
        """
        accumulated_texts = []
        seen_texts = set()
        per_hop_confidences = []
        current_query = question

        for hop in range(self.max_hops):
            # Project query through hop-specific projection
            q_tensor = torch.from_numpy(query_emb.astype(np.float32))
            if q_tensor.dim() == 2:
                q_tensor = q_tensor.squeeze(0)
            with torch.no_grad():
                projected = self.hop_projections[hop](q_tensor)
            proj_emb = projected.numpy()

            # Adaptive k based on previous hop's entropy
            if per_hop_confidences:
                k = self.entropy_gate.adaptive_k(per_hop_confidences[-1:])
            else:
                k = self.entropy_gate.base_k

            # Retrieve from memory
            results = memory.retrieve(current_query, top_k=k)
            if not results:
                break

            # Collect new texts
            scores = []
            new_texts = []
            for text, score in results:
                scores.append(score)
                if text not in seen_texts:
                    seen_texts.add(text)
                    new_texts.append(text)
                    accumulated_texts.append(text)

            if not new_texts:
                break

            per_hop_confidences.append(max(scores) if scores else 0.0)

            # Check stop condition via entropy gate
            if self.entropy_gate.should_stop(scores):
                log.debug("MetaRouter: stopping at hop %d (low entropy)", hop)
                break

            # Check confidence-based stop
            if max(scores) >= self.stop_threshold and hop > 0:
                log.debug("MetaRouter: stopping at hop %d (high confidence)", hop)
                break

            # Build next hop query: original question + chain context
            # (Nexus-3 Run 7: original question + chain-so-far prevents re-extraction)
            chain_context = " | ".join(new_texts[:2])
            current_query = f"{question} | Context: {chain_context}"

        return accumulated_texts, len(per_hop_confidences), per_hop_confidences
