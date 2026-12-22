"""SYNTHESIZE node executor."""

from __future__ import annotations

import contextlib
from typing import Any

from adaptive_compiler.domain.enums import SufficiencyState, TaskType
from adaptive_compiler.domain.models import ExecutionNode
from adaptive_compiler.domain.rag_models import EvidenceChunk
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors.base import ExecutorServices, NodeResult
from adaptive_compiler.synthesizer.generator import synthesize
from adaptive_compiler.synthesizer.uncertainty import assess_uncertainty


async def execute_synthesize(
    node: ExecutionNode,
    context: ExecutionContext,
    services: ExecutorServices,
) -> NodeResult:
    """Generate final grounded answer with citations, uncertainty disclosure, and split tokens."""
    query = context.profile.raw_task
    chunks: list[EvidenceChunk] = list(context.evidence)

    sufficiency_state: SufficiencyState | None = None
    relevance_passed: bool | None = None
    missing_topics: list[str] = []

    for payload in context.all_outputs().values():
        if not isinstance(payload, dict):
            continue
        if "sufficiency_state" in payload:
            with contextlib.suppress(ValueError):
                sufficiency_state = SufficiencyState(payload["sufficiency_state"])
        if "assessment_state" in payload:
            with contextlib.suppress(ValueError):
                sufficiency_state = SufficiencyState(payload["assessment_state"])
        if "relevance_passed" in payload and isinstance(payload["relevance_passed"], bool):
            relevance_passed = payload["relevance_passed"]
        if isinstance(payload.get("missing_aspects"), list) and payload["missing_aspects"]:
            missing_topics = [str(m) for m in payload["missing_aspects"]]

    strict_grounding = bool(
        node.input_payload.get("strict_grounding")
        or context.profile.metadata.get("route") == "RAG_FAST"
        or context.profile.task_type in (TaskType.KNOWLEDGE_RETRIEVAL, TaskType.MULTI_HOP)
        or relevance_passed is not None
    )

    disclosure = assess_uncertainty(
        sufficiency_state=sufficiency_state,
        verification_result=None,
        complexity_score=context.profile.complexity_score,
        uncertainty_score=context.profile.uncertainty_score,
    )

    result = await synthesize(
        query=query,
        chunks=chunks,
        profile=context.profile,
        llm=services.gateway,
        uncertainty_disclosure=disclosure.disclosure,
        strict_grounding=strict_grounding,
        relevance_passed=relevance_passed,
        missing_topics=missing_topics or None,
        stream=bool((getattr(services, "extra", None) or {}).get("stream", False)),
        on_token=(getattr(services, "extra", None) or {}).get("on_token"),
    )

    prompt_tok = result.prompt_tokens
    completion_tok = result.completion_tokens
    split_sum = prompt_tok + completion_tok
    total_tok = (
        result.tokens_used
        if (prompt_tok == 0 and completion_tok == 0 and result.tokens_used > 0)
        else max(result.tokens_used, split_sum)
    )

    details: dict[str, Any] = {
        "short_circuited": result.tokens_used == 0 and not chunks,
        "injected_chunks": [
            {
                "doc_ref": f"Doc{idx}",
                "chunk_id": c.chunk_id[:12],
                "section": c.metadata.get("section_header", ""),
            }
            for idx, c in enumerate(chunks, start=1)
        ],
        "citation_checks_passed": len(result.citation_warnings) == 0,
        "citation_warnings": result.citation_warnings,
    }

    return NodeResult(
        output={
            "final_answer": result.grounded_answer,
            "answer": result.answer,
            "citations": [
                {
                    "doc_index": c.doc_index,
                    "page": c.page,
                    "chunk_id": c.chunk_id,
                }
                for c in result.citations
            ],
            "invalid_citations": result.invalid_citations,
            "citation_warnings": result.citation_warnings,
            "uncertainty_level": "none" if (strict_grounding and not chunks) else disclosure.level,
            "uncertainty_reasons": [] if (strict_grounding and not chunks) else disclosure.reasons,
            "injection_removals": result.injection_removals,
        },
        prompt_tokens=prompt_tok,
        completion_tokens=completion_tok,
        total_tokens=total_tok,
        trace_details=details,
    )
