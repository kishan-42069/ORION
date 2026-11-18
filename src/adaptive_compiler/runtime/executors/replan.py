"""REPLAN node executor.

Reads the last verification result and node error from context, runs failure
diagnosis, and builds a RepairSpec. The spec is serialised into the node output
for the engine/orchestrator to apply in a future recovery cycle.
"""

from __future__ import annotations

from adaptive_compiler.domain.models import ExecutionNode
from adaptive_compiler.recovery.diagnostics import classify_failure
from adaptive_compiler.recovery.replanner import MAX_REPLANS, SelectiveReplanner
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors.base import ExecutorServices, NodeResult


async def execute_replan(
    node: ExecutionNode,
    context: ExecutionContext,
    services: ExecutorServices,
) -> NodeResult:
    """Diagnose the latest failure and produce a RepairSpec payload.

    Does not apply the repair — that is the engine/orchestrator's responsibility.
    Returns a serialisable dict describing the surgery to perform.
    """
    replan_count = context.replan_count

    if not SelectiveReplanner.can_replan(replan_count):
        return NodeResult(
            output={
                "replan_attempted": False,
                "reason": f"Max replanning cycles ({MAX_REPLANS}) already reached.",
                "replan_count": replan_count,
            },
        )

    # Find the most recent failed node info from node records.
    failed_node_id: str | None = None
    error_message: str = ""
    from adaptive_compiler.domain.enums import NodeStatus
    for record in reversed(context.node_records):
        if record.status == NodeStatus.FAILED and record.error:
            failed_node_id = record.node_id
            error_message = record.error
            break

    if failed_node_id is None:
        return NodeResult(
            output={
                "replan_attempted": False,
                "reason": "No failed node found in context records.",
                "replan_count": replan_count,
            },
        )

    # Retrieve the latest verification result if available.
    verification_result = None
    for payload in context.all_outputs().values():
        if isinstance(payload, dict) and "tier1_passed" in payload:
            # Reconstruct a minimal proxy — real VerificationResult is a dataclass.
            # For diagnostics we only need Tier 2 and Tier 3 signals.
            from adaptive_compiler.verifier.critique import CritiqueResult
            from adaptive_compiler.verifier.deterministic import DeterministicResult
            from adaptive_compiler.verifier.grounding import GroundingResult
            from adaptive_compiler.verifier.service import VerificationResult

            t2_coverage = payload.get("tier2_coverage")
            t2_supported = payload.get("tier2_all_supported")
            t3_verdict = payload.get("tier3_verdict")
            t3_issues = payload.get("tier3_issues", [])

            tier2 = None
            if t2_coverage is not None:
                tier2 = GroundingResult(
                    all_supported=bool(t2_supported),
                    claim_checks=[],
                    coverage=float(t2_coverage),
                )

            tier3 = None
            if t3_verdict is not None:
                tier3 = CritiqueResult(
                    verdict=t3_verdict,
                    issues=t3_issues,
                )

            verification_result = VerificationResult(
                tier1=DeterministicResult(
                    passed=bool(payload.get("tier1_passed", True)),
                    issues=payload.get("tier1_issues", []),
                    checks_run=[],
                ),
                tier2=tier2,
                tier3=tier3,
                overall_passed=bool(payload.get("passed", False)),
                failure_summary=payload.get("failure_summary", ""),
            )
            break

    diagnostic = classify_failure(
        node_id=failed_node_id,
        error_message=error_message,
        verification_result=verification_result,
    )

    return NodeResult(
        output={
            "replan_attempted": True,
            "failed_node_id": failed_node_id,
            "failure_class": str(diagnostic.failure_class),
            "confidence": diagnostic.confidence,
            "detail": diagnostic.detail,
            "replan_count": replan_count + 1,
        },
    )
