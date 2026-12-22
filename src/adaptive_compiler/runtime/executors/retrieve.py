"""RETRIEVE node executor.

Delegates to RAGController / InMemoryRAGController to execute retrieval.
Logs exact retrieved chunk IDs, sections, and scores in trace_details.
"""

from __future__ import annotations

from adaptive_compiler.domain.enums import RetrievalRoute
from adaptive_compiler.domain.models import ExecutionNode
from adaptive_compiler.domain.rag_models import QueryPlan
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors.base import ExecutorServices, NodeResult


async def execute_retrieve(
    node: ExecutionNode,
    context: ExecutionContext,
    services: ExecutorServices,
) -> NodeResult:
    """Run adaptive retrieval, store evidence in context, and log chunk scores."""
    if services.rag_controller is None:
        raise RuntimeError("RAGController is required for RETRIEVE nodes.")

    query = str(node.input_payload.get("query", context.profile.raw_task))
    sub_queries: list[str] = [query]
    section_refs: list[str] = []

    for payload in context.all_outputs().values():
        if isinstance(payload, dict):
            if "rewritten_query" in payload:
                query = str(payload["rewritten_query"])
                sub_queries = [query]
            if isinstance(payload.get("sub_queries"), list) and payload["sub_queries"]:
                sub_queries = [str(q) for q in payload["sub_queries"]]
            if isinstance(payload.get("section_refs"), list):
                section_refs = [str(r) for r in payload["section_refs"]]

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

    result = await services.rag_controller.retrieve(
        plan=plan,
        tokens_used=context.token_ledger.get("total", 0),
    )

    context.add_evidence(result.chunks)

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

    trace_chunks = [
        {
            "chunk_id": c.chunk_id[:12],
            "section": c.metadata.get("section_header", ""),
            "score": round(
                float(
                    c.lexical_score
                    if c.lexical_score is not None
                    else (c.rerank_score or 0.0)
                ),
                3,
            ),
        }
        for c in result.chunks
    ]

    return NodeResult(
        output={
            "chunks": chunk_dicts,
            "assessment_state": result.assessment.state.value,
            "missing_aspects": result.assessment.missing_information_queries,
            "requested_sections": section_refs,
            "rounds_taken": result.rounds_taken,
            "stop_reason": result.stop_reason,
        },
        trace_details={
            "retrieved_count": len(result.chunks),
            "stop_reason": result.stop_reason,
            "chunks": trace_chunks,
        },
    )
