"""RETRIEVE node executor.

Delegates to RAGController / InMemoryRAGController to execute retrieval.
Logs retrieved, injected, and pruned chunks with scores in trace_details.
"""

from __future__ import annotations

import inspect
from typing import Any

from adaptive_compiler.domain.enums import RetrievalRoute
from adaptive_compiler.domain.models import ExecutionNode
from adaptive_compiler.domain.rag_models import EvidenceChunk, QueryPlan
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors.base import ExecutorServices, NodeResult


def _chunk_trace_entry(chunk: EvidenceChunk, doc_num: int | None = None) -> dict[str, Any]:
    score = (
        chunk.lexical_score
        if chunk.lexical_score is not None
        else (chunk.rerank_score or 0.0)
    )
    entry: dict[str, Any] = {
        "chunk_id": chunk.chunk_id[:12],
        "section": chunk.metadata.get("section_header", ""),
        "score": round(float(score), 3),
        "words": len(chunk.content.split()),
    }
    if doc_num is not None:
        entry["doc_ref"] = f"Doc{doc_num}"
    return entry


async def execute_retrieve(
    node: ExecutionNode,
    context: ExecutionContext,
    services: ExecutorServices,
) -> NodeResult:
    """Run adaptive retrieval, store injected evidence, and log chunk provenance."""
    if services.rag_controller is None:
        raise RuntimeError("RAGController is required for RETRIEVE nodes.")

    query = str(node.input_payload.get("query", context.profile.raw_task))
    sub_queries: list[str] = [query]
    section_refs: list[str] = []
    comparison_targets: list[str] = []

    for payload in context.all_outputs().values():
        if not isinstance(payload, dict):
            continue
        if "rewritten_query" in payload:
            query = str(payload["rewritten_query"])
            sub_queries = [query]
        if isinstance(payload.get("sub_queries"), list) and payload["sub_queries"]:
            sub_queries = [str(q) for q in payload["sub_queries"]]
        if isinstance(payload.get("section_refs"), list):
            section_refs = [str(r) for r in payload["section_refs"]]
        if isinstance(payload.get("comparison_targets"), list):
            comparison_targets = [str(t) for t in payload["comparison_targets"]]

    route_str = node.input_payload.get(
        "retrieval_route", RetrievalRoute.SINGLE_RETRIEVAL.value
    )
    try:
        route = RetrievalRoute(route_str)
    except ValueError:
        route = RetrievalRoute.SINGLE_RETRIEVAL

    plan = QueryPlan(
        task_id=context.task_id,
        retrieval_route=route,
        sub_queries=sub_queries,
        max_rounds=context.profile.budget_allocation.max_retrieval_rounds,
    )

    is_fast_rag = bool(
        node.input_payload.get("fast_rag")
        or context.profile.metadata.get("route") == "RAG_FAST"
    )
    sig = inspect.signature(services.rag_controller.retrieve)
    retrieve_kwargs: dict[str, Any] = {
        "plan": plan,
        "tokens_used": context.token_ledger.get("total", 0),
    }
    if "prune" in sig.parameters and is_fast_rag:
        retrieve_kwargs.update(
            {
                "prune": True,
                "max_injected_chunks": int(node.input_payload.get("max_injected_chunks", 3)),
                "relative_score_ratio": float(
                    node.input_payload.get("relative_score_ratio", 0.60)
                ),
                "max_context_words": int(node.input_payload.get("max_context_words", 700)),
                "comparison_targets": comparison_targets,
            }
        )

    result = await services.rag_controller.retrieve(**retrieve_kwargs)
    context.add_evidence(result.chunks)

    retrieved_all = getattr(result, "retrieved_chunks", None) or result.chunks
    pruned_chunks = getattr(result, "pruned_chunks", []) or []

    chunk_dicts = [
        {
            "chunk_id": c.chunk_id,
            "document_id": c.document_id,
            "section": c.metadata.get("section_header", ""),
            "score": c.rerank_score if c.rerank_score is not None else c.lexical_score,
            "content": c.content,
            "rerank_score": c.rerank_score,
        }
        for c in result.chunks
    ]

    injected_trace = [
        _chunk_trace_entry(c, doc_num=idx)
        for idx, c in enumerate(result.chunks, start=1)
    ]
    retrieved_trace = [_chunk_trace_entry(c) for c in retrieved_all]

    return NodeResult(
        output={
            "chunks": chunk_dicts,
            "assessment_state": result.assessment.state.value,
            "missing_aspects": result.assessment.missing_information_queries,
            "requested_sections": section_refs,
            "rounds_taken": result.rounds_taken,
            "stop_reason": result.stop_reason,
            "retrieved_count": len(retrieved_all),
            "injected_count": len(result.chunks),
            "pruned_count": len(pruned_chunks),
        },
        trace_details={
            "retrieved_count": len(retrieved_all),
            "injected_count": len(result.chunks),
            "pruned_count": len(pruned_chunks),
            "stop_reason": result.stop_reason,
            "chunks": injected_trace,
            "injected_chunks": injected_trace,
            "retrieved_chunks": retrieved_trace,
            "pruned_chunks": pruned_chunks,
        },
    )
