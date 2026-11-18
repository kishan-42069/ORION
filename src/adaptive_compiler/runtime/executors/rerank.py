"""RERANK node executor.

Reads raw chunks from an upstream RETRIEVE node's output and applies
cross-encoder reranking + deduplication via the Reranker service.
"""

from __future__ import annotations

from adaptive_compiler.domain.models import ExecutionNode
from adaptive_compiler.domain.rag_models import EvidenceChunk
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors.base import ExecutorServices, NodeResult


async def execute_rerank(
    node: ExecutionNode,
    context: ExecutionContext,
    services: ExecutorServices,
) -> NodeResult:
    """Rerank chunks from an upstream RETRIEVE node."""
    if services.reranker is None:
        raise RuntimeError("Reranker is required for RERANK nodes.")

    query = node.input_payload.get("query", context.profile.raw_task)

    # Find chunks from the most recent RETRIEVE output in context.
    chunks: list[EvidenceChunk] = []
    for payload in context.all_outputs().values():
        if isinstance(payload, dict) and "chunks" in payload:
            for c in payload["chunks"]:
                if isinstance(c, dict) and "chunk_id" in c:
                    chunks.append(
                        EvidenceChunk(
                            chunk_id=c["chunk_id"],
                            document_id=c.get("document_id", ""),
                            content=c.get("content", ""),
                            rerank_score=c.get("rerank_score"),
                        )
                    )

    if not chunks:
        return NodeResult(output={"chunks": [], "reranked": False})

    reranked = await services.reranker.rerank_and_deduplicate(
        query=query,
        chunks=chunks,
    )

    chunk_dicts = [
        {
            "chunk_id": c.chunk_id,
            "document_id": c.document_id,
            "content": c.content,
            "rerank_score": c.rerank_score,
        }
        for c in reranked
    ]

    return NodeResult(
        output={"chunks": chunk_dicts, "reranked": True, "count": len(reranked)},
    )
