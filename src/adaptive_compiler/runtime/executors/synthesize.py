from __future__ import annotations

import contextlib

from adaptive_compiler.domain.enums import SufficiencyState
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
    """Generate final grounded answer with citations and uncertainty disclosure."""
    query = context.profile.raw_task
    chunks: list[EvidenceChunk] = list(context.evidence)

    sufficiency_state: SufficiencyState | None = None
    for payload in context.all_outputs().values():
        if isinstance(payload, dict) and "sufficiency_state" in payload:
            with contextlib.suppress(ValueError):
                sufficiency_state = SufficiencyState(payload["sufficiency_state"])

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
    )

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
            "uncertainty_level": disclosure.level,
            "uncertainty_reasons": disclosure.reasons,
            "injection_removals": result.injection_removals,
        },
        prompt_tokens=result.tokens_used,
        completion_tokens=0,
    )
