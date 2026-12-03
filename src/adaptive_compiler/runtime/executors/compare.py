"""COMPARE node executor.

Reads answers from multiple parallel SOLVE branches and uses the LLM to
select the best or synthesise a merged answer. Used in REASONING_CHAIN topology.
"""

from __future__ import annotations

from adaptive_compiler.adapters.llm import LLMConfig, compute_node_num_ctx
from adaptive_compiler.domain.enums import NodeType
from adaptive_compiler.domain.models import ExecutionNode
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors.base import ExecutorServices, NodeResult

_COMPARE_SYSTEM = (
    "You are a critical evaluator. You are given multiple candidate answers "
    "to the same question. Select the most accurate, complete, and well-reasoned "
    "answer, or synthesise a merged answer if they are complementary. "
    "Return only the final best answer without preamble."
)


async def execute_compare(
    node: ExecutionNode,
    context: ExecutionContext,
    services: ExecutorServices,
) -> NodeResult:
    """Compare parallel SOLVE outputs and merge into the best answer."""
    task = node.input_payload.get("task", context.profile.raw_task)

    # Collect all SOLVE-type outputs from context.
    candidate_answers: list[str] = []
    for payload in context.all_outputs().values():
        if isinstance(payload, dict) and "answer" in payload:
            candidate_answers.append(str(payload["answer"]))

    if not candidate_answers:
        return NodeResult(output={"merged_answer": "", "candidates_compared": 0})

    if len(candidate_answers) == 1:
        return NodeResult(
            output={
                "merged_answer": candidate_answers[0],
                "candidates_compared": 1,
            }
        )

    candidates_text = "\n\n".join(
        f"Candidate {i + 1}:\n{ans}" for i, ans in enumerate(candidate_answers)
    )
    cfg = LLMConfig(
        temperature=0.0,
        max_tokens=node.budget.max_tokens,
        timeout=node.budget.timeout_seconds,
        num_ctx=compute_node_num_ctx(NodeType.COMPARE),
    )

    response = await services.gateway.complete(
        messages=[
            {"role": "system", "content": _COMPARE_SYSTEM},
            {
                "role": "user",
                "content": f"Question: {task}\n\n{candidates_text}",
            },
        ],
        config=cfg,
    )

    return NodeResult(
        output={
            "merged_answer": response.content,
            "candidates_compared": len(candidate_answers),
        },
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
    )
