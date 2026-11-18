"""REPLAN node executor — Phase 7 placeholder.

Records that replanning was considered. Full selective subgraph replanning
is implemented in Phase 7 (recovery/replanner.py).
"""

from __future__ import annotations

from adaptive_compiler.domain.models import ExecutionNode
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors.base import ExecutorServices, NodeResult


async def execute_replan(
    node: ExecutionNode,
    context: ExecutionContext,
    services: ExecutorServices,
) -> NodeResult:
    """Placeholder: records that replanning was triggered; no-op in Phase 6."""
    reason = node.input_payload.get("reason", "unspecified")

    return NodeResult(
        output={
            "replanned": False,
            "reason": reason,
            "note": "Full selective replanning implemented in Phase 7.",
        },
    )
