"""Concurrent hybrid search with Reciprocal Rank Fusion (RRF).

Runs dense vector search and lexical FTS search concurrently, then merges
candidates using RRF (k=60) to produce a stable ranked list of EvidenceChunks.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict

from adaptive_compiler.adapters.storage import StorageAdapter
from adaptive_compiler.domain.rag_models import EvidenceChunk

# RRF constant — from spec §4.4 and tradeoff table §7
_RRF_K: int = 60


def _rrf_score(rank: int, k: int = _RRF_K) -> float:
    """Reciprocal Rank Fusion score for a single-list rank (1-indexed)."""
    return 1.0 / (k + rank)


def _merge_rrf(
    dense_results: list[EvidenceChunk],
    lexical_results: list[EvidenceChunk],
    final_top_k: int,
) -> list[EvidenceChunk]:
    """Merge two ranked lists via RRF and return top-k deduplicated chunks.

    Each chunk accumulates RRF scores from both lists. Chunks are then sorted
    descending by total RRF score. Per-list scores are stored on the returned
    EvidenceChunk objects for downstream inspection.
    """
    rrf_scores: dict[str, float] = defaultdict(float)
    chunk_map: dict[str, EvidenceChunk] = {}

    for rank, chunk in enumerate(dense_results, start=1):
        rrf_scores[chunk.chunk_id] += _rrf_score(rank)
        # Keep the highest dense_score seen across lists
        if chunk.chunk_id not in chunk_map:
            chunk_map[chunk.chunk_id] = chunk
        else:
            existing = chunk_map[chunk.chunk_id]
            if (chunk.dense_score or 0.0) > (existing.dense_score or 0.0):
                chunk_map[chunk.chunk_id] = chunk

    for rank, chunk in enumerate(lexical_results, start=1):
        rrf_scores[chunk.chunk_id] += _rrf_score(rank)
        if chunk.chunk_id not in chunk_map:
            chunk_map[chunk.chunk_id] = chunk
        else:
            existing = chunk_map[chunk.chunk_id]
            if (chunk.lexical_score or 0.0) > (existing.lexical_score or 0.0):
                updated_chunk = existing.model_copy(
                    update={"lexical_score": chunk.lexical_score}
                )
                chunk_map[chunk.chunk_id] = updated_chunk

    # Sort by accumulated RRF score descending
    sorted_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)

    result_chunks: list[EvidenceChunk] = []
    for cid in sorted_ids[:final_top_k]:
        result_chunks.append(chunk_map[cid])

    return result_chunks


class HybridSearcher:
    """Concurrent dense + lexical retriever with RRF merge."""

    def __init__(
        self,
        storage: StorageAdapter,
        dense_top_k: int = 20,
        lexical_top_k: int = 20,
        final_top_k: int = 10,
    ) -> None:
        self._storage = storage
        self._dense_top_k = dense_top_k
        self._lexical_top_k = lexical_top_k
        self._final_top_k = final_top_k

    async def search(
        self,
        query_text: str,
        query_embedding: list[float],
        filter_document_ids: list[str] | None = None,
    ) -> list[EvidenceChunk]:
        """Run dense and lexical searches concurrently, merge via RRF.

        Args:
            query_text: Raw query string for lexical search.
            query_embedding: Pre-computed embedding vector for dense search.
            filter_document_ids: Restrict results to these document IDs (optional).

        Returns:
            Top-k EvidenceChunks sorted by RRF score.
        """
        dense_task = asyncio.create_task(
            self._storage.dense_search(
                query_embedding=query_embedding,
                top_k=self._dense_top_k,
                document_ids=filter_document_ids,
            )
        )
        lexical_task = asyncio.create_task(
            self._storage.lexical_search(
                query=query_text,
                top_k=self._lexical_top_k,
                document_ids=filter_document_ids,
            )
        )

        dense_rows, lexical_rows = await asyncio.gather(dense_task, lexical_task)

        dense_chunks = [EvidenceChunk(**r) for r in dense_rows]
        lexical_chunks = [EvidenceChunk(**r) for r in lexical_rows]

        return _merge_rrf(dense_chunks, lexical_chunks, self._final_top_k)
