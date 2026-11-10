"""Cross-encoder reranking and semantic/lexical deduplication.

Passes hybrid-search candidates through the BGE-reranker-large cross-encoder,
then deduplicates by semantic similarity (cosine > 0.92) and lexical Jaccard
overlap (> 0.85).
"""

from __future__ import annotations

import math

from adaptive_compiler.adapters.reranker import RerankerAdapter
from adaptive_compiler.domain.rag_models import EvidenceChunk

# Deduplication thresholds — exposed as module constants for testability
SEMANTIC_SIM_THRESHOLD: float = 0.92  # from spec §4.4
LEXICAL_JACCARD_THRESHOLD: float = 0.85


# ---------------------------------------------------------------------------
# Similarity helpers
# ---------------------------------------------------------------------------


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    if len(a) != len(b):
        raise ValueError("Vectors must have equal length for cosine similarity.")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _jaccard(text_a: str, text_b: str) -> float:
    """Compute Jaccard similarity on whitespace-tokenized word sets."""
    set_a = set(text_a.lower().split())
    set_b = set(text_b.lower().split())
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


def deduplicate(
    chunks: list[EvidenceChunk],
    embeddings: list[list[float]] | None = None,
    semantic_threshold: float = SEMANTIC_SIM_THRESHOLD,
    jaccard_threshold: float = LEXICAL_JACCARD_THRESHOLD,
) -> list[EvidenceChunk]:
    """Remove near-duplicate chunks from a reranked list.

    Deduplication order:
    1. Exact chunk_id match (always dropped — same content, same ID).
    2. Semantic cosine similarity > threshold (if embeddings provided).
    3. Lexical Jaccard similarity > threshold.

    The first occurrence of each near-duplicate cluster is retained (highest
    rerank_score assumed since input is sorted descending).
    """
    retained: list[EvidenceChunk] = []
    retained_embeddings: list[list[float]] = []

    for i, chunk in enumerate(chunks):
        is_duplicate = False

        # Check against all already-retained chunks
        for j, kept in enumerate(retained):
            # Exact ID match
            if chunk.chunk_id == kept.chunk_id:
                is_duplicate = True
                break

            # Semantic similarity via embeddings
            if embeddings is not None:
                sim = _cosine_similarity(embeddings[i], retained_embeddings[j])
                if sim > semantic_threshold:
                    is_duplicate = True
                    break

            # Lexical Jaccard fallback
            if _jaccard(chunk.content, kept.content) > jaccard_threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            retained.append(chunk)
            if embeddings is not None:
                retained_embeddings.append(embeddings[i])

    return retained


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class Reranker:
    """Cross-encoder reranking pipeline with semantic + lexical deduplication."""

    def __init__(
        self,
        reranker: RerankerAdapter,
        semantic_threshold: float = SEMANTIC_SIM_THRESHOLD,
        jaccard_threshold: float = LEXICAL_JACCARD_THRESHOLD,
    ) -> None:
        self._reranker = reranker
        self._semantic_threshold = semantic_threshold
        self._jaccard_threshold = jaccard_threshold

    async def rerank_and_deduplicate(
        self,
        query: str,
        chunks: list[EvidenceChunk],
        chunk_embeddings: list[list[float]] | None = None,
    ) -> list[EvidenceChunk]:
        """Rerank chunks with cross-encoder, then deduplicate.

        Args:
            query: The retrieval query used to score relevance.
            chunks: Candidates from hybrid search (pre-sorted by RRF score).
            chunk_embeddings: Optional dense embeddings for semantic dedup.

        Returns:
            Reranked, deduplicated list sorted by rerank_score descending.
        """
        if not chunks:
            return []

        # Cross-encoder reranking
        passages = [c.content for c in chunks]
        scores = self._reranker.rerank(query=query, passages=passages)

        reranked = [
            chunk.model_copy(update={"rerank_score": score})
            for chunk, score in zip(chunks, scores, strict=True)
        ]

        # Sort descending by rerank_score
        reranked.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)

        # Deduplication — reorder embeddings to match reranked order
        if chunk_embeddings is not None:
            id_to_emb = {
                chunks[i].chunk_id: chunk_embeddings[i]
                for i in range(len(chunks))
            }
            reranked_embeddings = [id_to_emb.get(c.chunk_id) for c in reranked]
            # Filter out None (chunks that had no embedding provided)
            if all(e is not None for e in reranked_embeddings):
                return deduplicate(
                    reranked,
                    embeddings=reranked_embeddings,  # type: ignore[arg-type]
                    semantic_threshold=self._semantic_threshold,
                    jaccard_threshold=self._jaccard_threshold,
                )

        # Lexical-only dedup when embeddings not available
        return deduplicate(
            reranked,
            embeddings=None,
            semantic_threshold=self._semantic_threshold,
            jaccard_threshold=self._jaccard_threshold,
        )
