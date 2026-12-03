"""CRITIQUE node executor.

Applies LLM-driven semantic critique to the best available answer.
Only invoked for high-complexity, high-uncertainty tasks where deterministic
Tier-1 verification is insufficient (per spec §4.6 Tier 3).
"""

from __future__ import annotations

from adaptive_compiler.adapters.llm import LLMConfig, compute_node_num_ctx
from adaptive_compiler.domain.enums import NodeType
from adaptive_compiler.domain.models import ExecutionNode
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors.base import ExecutorServices, NodeResult

_CRITIQUE_SYSTEM = (
    "You are a rigorous quality evaluator. Critique the given answer to the "
    "question. Identify factual errors, logical gaps, unsupported claims, and "
    "missing information. Rate severity as 'low', 'medium', or 'high'.\n"
    "Be concise. If the answer is correct and complete, say so with severity 'low'."
)


async def execute_critique(
    node: ExecutionNode,
    context: ExecutionContext,
    services: ExecutorServices,
) -> NodeResult:
    """LLM semantic critique of the current best answer."""
    task = node.input_payload.get("task", context.profile.raw_task)

    # Find the best available answer.
    answer = ""
    for payload in context.all_outputs().values():
        if isinstance(payload, dict):
            for key in ("merged_answer", "answer"):
                if key in payload and isinstance(payload[key], str):
                    answer = payload[key]

    if not answer:
        return NodeResult(
            output={
                "critique": "No answer available for critique.",
                "severity": "high",
                "actionable": True,
            }
        )

    cfg = LLMConfig(
        temperature=0.0,
        max_tokens=min(node.budget.max_tokens, 512),
        timeout=node.budget.timeout_seconds,
        num_ctx=compute_node_num_ctx(NodeType.CRITIQUE),
    )

    response = await services.gateway.complete(
        messages=[
            {"role": "system", "content": _CRITIQUE_SYSTEM},
            {
                "role": "user",
                "content": f"Question: {task}\n\nAnswer to critique:\n{answer}",
            },
        ],
        config=cfg,
    )

    text = response.content.strip()
    severity = "low"
    if "high" in text.lower():
        severity = "high"
    elif "medium" in text.lower():
        severity = "medium"

    return NodeResult(
        output={
            "critique": text,
            "severity": severity,
            "actionable": severity in ("medium", "high"),
        },
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
    )
