"""RETRIEVE node executor.

Delegates to RAGController to execute the full adaptive retrieval loop.
Accumulated evidence chunks are written to the ExecutionContext evidence store.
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
    """Run the adaptive RAG retrieval loop and store evidence in context."""
    if services.rag_controller is None:
        raise RuntimeError("RAGController is required for RETRIEVE nodes.")

    # Prefer a rewritten query from an upstream QUERY_REWRITE node.
    query = node.input_payload.get("query", context.profile.raw_task)

    # Check if an upstream QUERY_REWRITE node produced a rewritten query.
    for _node_id, payload in context.all_outputs().items():
        if isinstance(payload, dict) and "rewritten_query" in payload:
            query = payload["rewritten_query"]
            break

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
        sub_queries=[query],
        max_rounds=context.profile.budget_allocation.max_retrieval_rounds,
    )

    result = await services.rag_controller.retrieve(
        plan=plan,
        tokens_used=context.token_ledger.get("total", 0),
    )

    # Accumulate evidence into the shared context store.
    context.add_evidence(result.chunks)

    chunk_dicts = [
        {
            "chunk_id": c.chunk_id,
            "document_id": c.document_id,
            "content": c.content,
            "rerank_score": c.rerank_score,
        }
        for c in result.chunks
    ]

    return NodeResult(
        output={
            "chunks": chunk_dicts,
            "assessment_state": result.assessment.state.value,
            "rounds_taken": result.rounds_taken,
            "stop_reason": result.stop_reason,
        },
    )
