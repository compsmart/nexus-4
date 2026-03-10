"""Frozen sentence encoder for Nexus-4.

Uses all-MiniLM-L6-v2 (384d) for all embedding operations.
The encoder is frozen — no gradient updates, pure inference.
"""

import logging
from typing import List, Union

import numpy as np

log = logging.getLogger(__name__)


class FrozenEncoder:
    """Frozen MiniLM-L6-v2 sentence encoder."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer
        log.info("Loading encoder %s on %s ...", self.model_name, self.device)
        self._model = SentenceTransformer(self.model_name, device=self.device)
        log.info("Encoder loaded.")

    def encode(self, texts: Union[str, List[str]], normalize: bool = True) -> np.ndarray:
        """Encode text(s) into embeddings.

        Args:
            texts: Single string or list of strings.
            normalize: L2-normalize embeddings (default True for cosine similarity).

        Returns:
            np.ndarray of shape (n, d_embed).
        """
        self._load()
        if isinstance(texts, str):
            texts = [texts]
        return self._model.encode(
            texts,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )

    @property
    def dim(self) -> int:
        """Embedding dimensionality."""
        self._load()
        return self._model.get_sentence_embedding_dimension()
