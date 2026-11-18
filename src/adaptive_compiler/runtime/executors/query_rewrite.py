"""QUERY_REWRITE node executor.

Rewrites the raw task into a retrieval-optimised query using the QueryPlanner.
Downstream RETRIEVE nodes read the rewritten query from context.
"""

from __future__ import annotations

from adaptive_compiler.domain.models import ExecutionNode
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors.base import ExecutorServices, NodeResult


async def execute_query_rewrite(
    node: ExecutionNode,
    context: ExecutionContext,
    services: ExecutorServices,
) -> NodeResult:
    """Rewrite the task into a retrieval-friendly query."""
    if services.query_planner is None:
        raise RuntimeError("QueryPlanner is required for QUERY_REWRITE nodes.")

    raw_query = node.input_payload.get("query", context.profile.raw_task)
    extra_context = node.input_payload.get("context", "")

    rewritten = await services.query_planner.rewrite_query(
        query=raw_query,
        context=extra_context,
    )

    return NodeResult(
        output={"rewritten_query": rewritten, "original_query": raw_query},
    )
