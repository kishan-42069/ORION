"""VERIFY node executor.

Delegates to VerifierService for three-tier verification, or runs fast
deterministic Tier-1 verification with at most 1 retry for REASONING_FAST.
"""

from __future__ import annotations

from adaptive_compiler.adapters.llm import LLMConfig, compute_session_num_ctx
from adaptive_compiler.domain.models import ExecutionNode
from adaptive_compiler.domain.rag_models import EvidenceChunk
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors.base import ExecutorServices, NodeResult
from adaptive_compiler.verifier.deterministic import run_tier1
from adaptive_compiler.verifier.service import VerifierService


async def execute_verify(
    node: ExecutionNode,
    context: ExecutionContext,
    services: ExecutorServices,
) -> NodeResult:
    """Run applicable verification checks on the best available answer."""
    answer_text = ""
    for payload in context.all_outputs().values():
        if isinstance(payload, dict):
            for key in ("merged_answer", "final_answer", "answer"):
                if key in payload and isinstance(payload[key], str):
                    answer_text = payload[key]

    query = context.profile.raw_task
    chunks: list[EvidenceChunk] = list(context.evidence)

    # Fast deterministic Relevance Gate for RAG_FAST (0 LLM calls)
    if node.input_payload.get("relevance_gate"):
        missing_aspects: list[str] = []
        assessment_state = "sufficient"
        for payload in context.all_outputs().values():
            if isinstance(payload, dict):
                if isinstance(payload.get("missing_aspects"), list):
                    missing_aspects = [str(m) for m in payload["missing_aspects"]]
                if isinstance(payload.get("assessment_state"), str):
                    assessment_state = payload["assessment_state"]

        has_relevant = len(chunks) > 0 and assessment_state != "insufficient"
        issues: list[str] = []
        if not chunks:
            issues.append("No relevant chunks retrieved from uploaded documents.")
        elif missing_aspects:
            issues.append(f"Missing requested sections: {', '.join(missing_aspects)}")

        return NodeResult(
            output={
                "passed": has_relevant,
                "relevance_passed": has_relevant,
                "missing_aspects": missing_aspects,
                "failure_summary": "; ".join(issues),
                "tier1_passed": has_relevant,
                "tier1_issues": issues,
            },
            trace_details={
                "relevance_passed": has_relevant,
                "chunk_count": len(chunks),
                "missing": missing_aspects,
            },
        )

    # Fast deterministic path for REASONING_FAST (0 LLM calls unless verification fails)
    if node.input_payload.get("deterministic_only"):
        tier1 = run_tier1(answer_text)
        max_retries = int(node.input_payload.get("max_retries", 1))
        prompt_tokens = 0
        completion_tokens = 0
        repaired_answer = answer_text

        if not tier1.passed and max_retries >= 1:
            issues_str = "; ".join(tier1.issues)
            cfg = LLMConfig(
                temperature=0.0,
                max_tokens=min(node.budget.max_tokens, 512),
                timeout=node.budget.timeout_seconds,
                num_ctx=compute_session_num_ctx(has_documents=bool(chunks)),
            )
            resp = await services.gateway.complete(
                messages=[
                    {
                        "role": "system",
                        "content": "Fix the math error concisely and state the final answer.",
                    },
                    {
                        "role": "user",
                        "content": f"Q: {query}\nPrior answer: {answer_text}\nIssues: {issues_str}",
                    },
                ],
                config=cfg,
            )
            repaired_answer = resp.content
            prompt_tokens = resp.prompt_tokens
            completion_tokens = resp.completion_tokens
            tier1 = run_tier1(repaired_answer)

        return NodeResult(
            output={
                "passed": tier1.passed,
                "failure_summary": "; ".join(tier1.issues) if tier1.issues else "",
                "tier1_passed": tier1.passed,
                "tier1_issues": tier1.issues,
                "final_answer": repaired_answer,
            },
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    svc = VerifierService()
    result = await svc.verify(
        answer_text=answer_text,
        query=query,
        chunks=chunks,
        profile=context.profile,
        llm=services.gateway,
    )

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
