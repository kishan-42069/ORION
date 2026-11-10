"""Cross-encoder reranker adapter using FlagEmbedding.

Reranks retrieved evidence chunks by relevance to the query using the
bge-reranker-large cross-encoder model. Supports batch scoring.
"""

from __future__ import annotations

import os
from typing import Any

_DEFAULT_RERANK_MODEL = os.getenv(
    "ADAPTIVE_COMPILER_RERANK_MODEL", "BAAI/bge-reranker-large"
)
_DEFAULT_BATCH_SIZE = int(os.getenv("ADAPTIVE_COMPILER_RERANK_BATCH_SIZE", "16"))
_DEVICE = os.getenv("ADAPTIVE_COMPILER_RERANK_DEVICE", "cpu")


class RerankerAdapter:
    """FlagEmbedding cross-encoder for passage reranking.

    Lazy-loads the model on first use.
    """

    def __init__(
        self,
        model_name: str = _DEFAULT_RERANK_MODEL,
        batch_size: int = _DEFAULT_BATCH_SIZE,
        device: str = _DEVICE,
    ) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._device = device
        self._model: Any = None

    def _load(self) -> None:
        """Load the FlagEmbedding cross-encoder into memory."""
        if self._model is None:
            from FlagEmbedding import FlagReranker

            self._model = FlagReranker(self._model_name, use_fp16=True)

    def rerank(
        self,
        query: str,
        passages: list[str],
    ) -> list[float]:
        """Score each passage against the query. Returns relevance scores.

        Higher scores indicate higher relevance. Scores are NOT normalised
        to [0, 1] — use them for relative ranking only.
        """
        self._load()
        pairs = [[query, passage] for passage in passages]
        scores: list[float] = self._model.compute_score(
            pairs,
            batch_size=self._batch_size,
            normalize=True,
        )
        return scores if isinstance(scores, list) else [scores]

    def rerank_chunks(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        content_key: str = "content",
    ) -> list[dict[str, Any]]:
        """Rerank a list of chunk dicts and inject a 'rerank_score' field.

        Returns the list sorted by rerank_score descending.
        """
        if not chunks:
            return []
        passages = [c[content_key] for c in chunks]
        scores = self.rerank(query, passages)
        scored = [
            {**chunk, "rerank_score": score}
            for chunk, score in zip(chunks, scores, strict=True)
        ]
        return sorted(scored, key=lambda x: x["rerank_score"], reverse=True)
