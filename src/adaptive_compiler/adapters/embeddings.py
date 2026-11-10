"""BGE-M3 embedding adapter using Sentence Transformers.

Generates dense vector embeddings for chunks and queries.
Supports batched encoding for throughput efficiency.
"""

from __future__ import annotations

import os
from typing import Any

# Model identifier; override via env var for experimentation.
_DEFAULT_EMBED_MODEL = os.getenv(
    "ADAPTIVE_COMPILER_EMBED_MODEL", "BAAI/bge-m3"
)
_DEFAULT_BATCH_SIZE = int(os.getenv("ADAPTIVE_COMPILER_EMBED_BATCH_SIZE", "32"))
_DEVICE = os.getenv("ADAPTIVE_COMPILER_EMBED_DEVICE", "cpu")


class EmbeddingAdapter:
    """Wrapper around Sentence Transformers for BGE-M3 dense embeddings.

    Lazy-loads the model on first use to avoid import-time GPU allocation.
    """

    def __init__(
        self,
        model_name: str = _DEFAULT_EMBED_MODEL,
        batch_size: int = _DEFAULT_BATCH_SIZE,
        device: str = _DEVICE,
    ) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._device = device
        self._model: Any = None  # Loaded lazily

    def _load(self) -> None:
        """Load the Sentence Transformers model into memory."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name, device=self._device)

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string. Returns a list of floats."""
        return self.embed_batch([query])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts. Returns one embedding vector per text.

        Vectors are L2-normalised (unit norm), suitable for cosine similarity.
        """
        self._load()
        embeddings = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [emb.tolist() for emb in embeddings]

    @property
    def dimension(self) -> int:
        """Return the embedding dimensionality of the loaded model."""
        self._load()
        return int(self._model.get_sentence_embedding_dimension())
