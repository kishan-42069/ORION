"""QUERY_REWRITE node executor.

Rewrites or contextualizes the raw task into retrieval-optimised sub-queries.
For document/section lookups (`contextualize_only=True`), isolates the current
query deterministically and extracts section/comparative targets.
"""

from __future__ import annotations

import re

from adaptive_compiler.domain.models import ExecutionNode
from adaptive_compiler.rag.memory_store import content_tokens, extract_section_refs
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors.base import ExecutorServices, NodeResult

_COMPARE_PATTERNS = (
    re.compile(r"\bcompare\s+(.+?)\s+(?:vs\.?|versus|and|with)\s+([^?.!]+)", re.IGNORECASE),
    re.compile(r"\bdifference\s+between\s+(.+?)\s+and\s+([^?.!]+)", re.IGNORECASE),
    re.compile(r"\b([a-zA-Z0-9_\-\s]{2,40}?)\s+(?:vs\.?|versus)\s+([^?.!]+)", re.IGNORECASE),
)


def extract_comparison_targets(query: str) -> list[str]:
    """Extract distinct comparative target phrases (e.g. 'verification', 'selective replanning')."""
    match = None
    for pat in _COMPARE_PATTERNS:
        match = pat.search(query)
        if match is not None:
            break
    if match is None:
        return []
    raw_a, raw_b = match.group(1), match.group(2)
    targets: list[str] = []
    for raw in (raw_a, raw_b):
        toks = content_tokens(raw, preserve_section_terms=True)
        if toks:
            targets.append(" ".join(toks))
    return list(dict.fromkeys(targets))


async def execute_query_rewrite(
    node: ExecutionNode,
    context: ExecutionContext,
    services: ExecutorServices,
) -> NodeResult:
    """Contextualize or rewrite the current query for retrieval."""
    raw_query = str(node.input_payload.get("query", context.profile.raw_task)).strip()

    if node.input_payload.get("contextualize_only"):
        section_refs = list(dict.fromkeys(extract_section_refs(raw_query)))
        comparison_targets = extract_comparison_targets(raw_query)

        sub_queries = [raw_query]
        for ref in section_refs:
            sub_queries.append(ref)
        for target in comparison_targets:
            if target not in sub_queries:
                sub_queries.append(target)

        return NodeResult(
            output={
                "rewritten_query": raw_query,
                "original_query": raw_query,
                "sub_queries": sub_queries,
                "section_refs": section_refs,
                "comparison_targets": comparison_targets,
            },
            trace_details={
                "isolated_query": raw_query,
                "section_refs": section_refs,
                "comparison_targets": comparison_targets,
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
