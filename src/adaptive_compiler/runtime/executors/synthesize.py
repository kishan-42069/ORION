"""SYNTHESIZE node executor.

Assembles the final answer from upstream SOLVE/COMPARE outputs and accumulated
evidence. Formats citations from the ExecutionContext evidence store.
Full provenance grounding is implemented in Phase 8 (synthesizer/).
"""

from __future__ import annotations

from adaptive_compiler.adapters.llm import LLMConfig
from adaptive_compiler.domain.models import ExecutionNode
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors.base import ExecutorServices, NodeResult

_SYNTH_SYSTEM = (
    "You are a final answer synthesizer. Given the question, a draft answer, "
    "and optional evidence, produce a clear, concise, and complete final answer. "
    "If evidence is available, cite relevant sources by their evidence IDs in "
    "[id] format. Do not fabricate citations."
)


def _format_citations(context: ExecutionContext) -> tuple[str, list[str]]:
    """Build a citations block and list of chunk_ids from context evidence."""
    chunks = context.evidence[:8]  # cap citation context
    if not chunks:
        return "", []
    lines = ["\nEvidence available for citation:"]
    ids: list[str] = []
    for chunk in chunks:
        cid = chunk.chunk_id[:16]
        lines.append(f"[{cid}]: {chunk.content[:200]}")
        ids.append(cid)
    return "\n".join(lines), ids


async def execute_synthesize(
    node: ExecutionNode,
    context: ExecutionContext,
    services: ExecutorServices,
) -> NodeResult:
    """Produce the final grounded answer with optional citations."""
    task = node.input_payload.get("task", context.profile.raw_task)

    # Find the best upstream draft answer.
    draft = ""
    for payload in context.all_outputs().values():
        if isinstance(payload, dict):
            for key in ("merged_answer", "answer"):
                if key in payload and isinstance(payload[key], str):
                    draft = payload[key]

    citation_block, citation_ids = _format_citations(context)
    has_citations = bool(citation_block)

    user_msg = f"Question: {task}"
    if draft:
        user_msg += f"\n\nDraft answer:\n{draft}"
    if citation_block:
        user_msg += citation_block

    cfg = LLMConfig(
        temperature=0.0,
        max_tokens=node.budget.max_tokens,
        timeout=node.budget.timeout_seconds,
    )

    response = await services.gateway.complete(
        messages=[
            {"role": "system", "content": _SYNTH_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        config=cfg,
    )

    return NodeResult(
        output={
            "final_answer": response.content,
            "citations": citation_ids,
            "has_evidence_grounding": has_citations,
        },
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
    )
