"""DECOMPOSE node executor.

Breaks the raw task into N parallel sub-tasks via an LLM call.
Outputs are stored and consumed by downstream SOLVE branches.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from adaptive_compiler.adapters.llm import LLMConfig, compute_node_num_ctx
from adaptive_compiler.domain.enums import NodeType
from adaptive_compiler.domain.models import ExecutionNode
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors.base import ExecutorServices, NodeResult

_DECOMPOSE_SYSTEM = (
    "You are a task decomposition specialist. Break the given complex task into "
    "2-4 independent sub-tasks that can be solved in parallel. Each sub-task "
    "should be a clear, self-contained question or action.\n"
    'Return JSON: {"sub_tasks": ["sub-task 1", "sub-task 2", ...]}'
)


class _DecomposeOutput(BaseModel):
    sub_tasks: list[str] = Field(min_length=1)


async def execute_decompose(
    node: ExecutionNode,
    context: ExecutionContext,
    services: ExecutorServices,
) -> NodeResult:
    """LLM-driven task decomposition into parallel sub-tasks."""
    raw_task = node.input_payload.get("task", context.profile.raw_task)
    cfg = LLMConfig(temperature=0.3, max_tokens=512, num_ctx=compute_node_num_ctx(NodeType.DECOMPOSE))

    result: _DecomposeOutput = await services.gateway.complete_structured(
        messages=[
            {"role": "system", "content": _DECOMPOSE_SYSTEM},
            {"role": "user", "content": f"Task: {raw_task}"},
        ],
        schema=_DecomposeOutput,
        config=cfg,
    )

    sub_tasks = result.sub_tasks if result.sub_tasks else [raw_task]

    return NodeResult(
        output={"sub_tasks": sub_tasks, "count": len(sub_tasks)},
        prompt_tokens=0,
        completion_tokens=0,
    )
