"""PROFILE node executor.

Re-profiles the task using the TaskProfiler and writes the updated profile
to the execution context. Primarily used at the start of adaptive workflows.
"""

from __future__ import annotations

from adaptive_compiler.domain.models import ExecutionNode
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors.base import ExecutorServices, NodeResult


async def execute_profile(
    node: ExecutionNode,
    context: ExecutionContext,
    services: ExecutorServices,
) -> NodeResult:
    """Run the task profiler and store the resulting TaskProfile."""
    if services.profiler is None:
        raise RuntimeError("TaskProfiler is required for PROFILE nodes.")

    raw_task = node.input_payload.get("task", context.profile.raw_task)
    profile = await services.profiler.profile(raw_task=raw_task)

    return NodeResult(
        output={
            "task_type": profile.task_type.value,
            "complexity_score": profile.complexity_score,
            "uncertainty_score": profile.uncertainty_score,
            "retrieval_need": profile.retrieval_need.value,
        },
    )
