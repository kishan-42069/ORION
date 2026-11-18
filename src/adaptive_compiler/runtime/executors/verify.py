"""VERIFY node executor.

Delegates to VerifierService for three-tier verification:
  Tier 1 — deterministic (always)
  Tier 2 — evidence grounding (when chunks exist in context)
  Tier 3 — LLM critique (high-complexity + high-uncertainty only)
"""

from __future__ import annotations

from adaptive_compiler.domain.models import ExecutionNode
from adaptive_compiler.domain.rag_models import EvidenceChunk
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors.base import ExecutorServices, NodeResult
from adaptive_compiler.verifier.service import VerifierService


async def execute_verify(
    node: ExecutionNode,
    context: ExecutionContext,
    services: ExecutorServices,
) -> NodeResult:
    """Run all applicable verification tiers on the best available answer."""
    # Collect the best answer text from upstream outputs.
    answer_text = ""
    for payload in context.all_outputs().values():
        if isinstance(payload, dict):
            for key in ("merged_answer", "final_answer", "answer"):
                if key in payload and isinstance(payload[key], str):
                    answer_text = payload[key]

    # Collect evidence chunks from context.
    chunks: list[EvidenceChunk] = list(context.evidence)

    # Build the original query from context profile.
    query = context.profile.raw_task

    svc = VerifierService()
    result = await svc.verify(
        answer_text=answer_text,
        query=query,
        chunks=chunks,
        profile=context.profile,
        llm=services.gateway,
    )

    # Flatten result for context storage.
    tier3_tokens = result.tier3.tokens_used if result.tier3 else 0

    return NodeResult(
        output={
            "passed": result.overall_passed,
            "failure_summary": result.failure_summary,
            "tier1_passed": result.tier1.passed,
            "tier1_issues": result.tier1.issues,
            "tier2_coverage": result.tier2.coverage if result.tier2 else None,
            "tier2_all_supported": result.tier2.all_supported if result.tier2 else None,
            "tier3_verdict": result.tier3.verdict if result.tier3 else None,
            "tier3_issues": result.tier3.issues if result.tier3 else [],
        },
        prompt_tokens=tier3_tokens,
        completion_tokens=0,
    )
