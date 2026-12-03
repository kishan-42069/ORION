"""Tier 3: LLM semantic critique (fallible signal).

Invoked only for high-complexity, high-uncertainty tasks where Tier 1
and Tier 2 are insufficient. Treats LLM verdict as a signal, not ground truth.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from adaptive_compiler.domain.enums import NodeType

from adaptive_compiler.adapters.llm import LLMConfig, LLMGateway, compute_node_num_ctx

# Thresholds for enabling Tier 3.
_COMPLEXITY_THRESHOLD = 0.7
_UNCERTAINTY_THRESHOLD = 0.5

_CRITIQUE_PROMPT = """\
You are a rigorous evaluator. Review the answer below for the given question.

Question: {query}

Answer:
{answer}

Identify any factual inaccuracies, logical gaps, unsupported claims, or
reasoning errors. Be concise. If the answer is correct and complete, say so.

Respond in the JSON format described by the schema.
"""


class CritiqueResult(BaseModel):
    """Structured output of LLM semantic critique."""

    verdict: Literal["pass", "fail", "uncertain"]
    issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    tokens_used: int = 0


async def run_critique(
    answer_text: str,
    query: str,
    llm: LLMGateway,
    complexity_score: float,
    uncertainty_score: float,
) -> CritiqueResult:
    """Run LLM critique only when complexity and uncertainty thresholds are met.

    Returns an instant passing result if thresholds are not met.
    """
    if (
        complexity_score < _COMPLEXITY_THRESHOLD
        or uncertainty_score < _UNCERTAINTY_THRESHOLD
    ):
        return CritiqueResult(verdict="pass", issues=[], suggestions=[], tokens_used=0)

    prompt = _CRITIQUE_PROMPT.format(query=query, answer=answer_text)
    result = await llm.complete_structured(
        schema=CritiqueResult,
        messages=[{"role": "user", "content": prompt}],
        config=LLMConfig(num_ctx=compute_node_num_ctx(NodeType.CRITIQUE)),
    )
    return result
