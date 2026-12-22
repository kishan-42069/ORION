"""QUERY_REWRITE node executor.

Rewrites or contextualizes the raw task into retrieval-optimised sub-queries.
For document/section lookups (`contextualize_only=True`), isolates the current
query deterministically without letting unrelated chat history pollute retrieval.
"""

from __future__ import annotations

from adaptive_compiler.domain.models import ExecutionNode
from adaptive_compiler.rag.memory_store import extract_section_refs
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors.base import ExecutorServices, NodeResult


async def execute_query_rewrite(
    node: ExecutionNode,
    context: ExecutionContext,
    services: ExecutorServices,
) -> NodeResult:
    """Contextualize or rewrite the current query for retrieval."""
    raw_query = str(node.input_payload.get("query", context.profile.raw_task)).strip()

    if node.input_payload.get("contextualize_only"):
        section_refs = extract_section_refs(raw_query)
        sub_queries = [raw_query]
        # When comparing multiple sections (e.g. "Section 9 and Section 15"), add
        # targeted per-section sub-queries so hybrid retrieval hits both cleanly.
        for ref in dict.fromkeys(section_refs):
            sub_queries.append(ref)

        return NodeResult(
            output={
                "rewritten_query": raw_query,
                "original_query": raw_query,
                "sub_queries": sub_queries,
                "section_refs": list(dict.fromkeys(section_refs)),
            },
            trace_details={
                "isolated_query": raw_query,
                "section_refs": list(dict.fromkeys(section_refs)),
            },
        )

    if services.query_planner is None:
        raise RuntimeError("QueryPlanner is required for QUERY_REWRITE nodes.")

    extra_context = node.input_payload.get("context", "")
    rewritten = await services.query_planner.rewrite_query(
        query=raw_query,
        context=extra_context,
    )

    return NodeResult(
        output={"rewritten_query": rewritten, "original_query": raw_query},
    )
