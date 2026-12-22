"""PROFILE node executor.

Reuses the pre-computed TaskProfile when profiling the same root task to avoid
redundant LLM classifier calls, and re-runs TaskProfiler only for distinct sub-tasks.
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
    """Emit the TaskProfile for this task or re-profile a distinct sub-task."""
    if services.profiler is None:
        raise RuntimeError("TaskProfiler is required for PROFILE nodes.")

    raw_task = str(node.input_payload.get("task", context.profile.raw_task))
    force = bool(node.input_payload.get("force_reprofile", False))

    if not force and raw_task == context.profile.raw_task:
        profile = context.profile
    else:
        profile = await services.profiler.profile(raw_task=raw_task)

    return NodeResult(
        output={
            "task_type": profile.task_type.value,
            "complexity_score": profile.complexity_score,
            "uncertainty_score": profile.uncertainty_score,
            "retrieval_need": profile.retrieval_need.value,
        },
    )
