"""Model-assisted task classifier for ambiguous or complex requests.

Invokes LLMGateway with structured JSON output when fast heuristics are inconclusive.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from adaptive_compiler.adapters.llm import LLMConfig, LLMGateway, compute_node_num_ctx
from adaptive_compiler.domain.enums import NodeType, RetrievalNeed, TaskType


class ClassifierOutput(BaseModel):
    """Structured output emitted by the LLM classifier."""

    task_type: TaskType
    complexity_score: float = Field(ge=0.0, le=1.0)
    uncertainty_score: float = Field(ge=0.0, le=1.0)
    knowledge_freshness_needed: bool = False
    retrieval_need: RetrievalNeed
    rationale: str = Field(min_length=1)


_CLASSIFIER_SYSTEM_PROMPT = """You are an expert AI Task Profiler and Reasoning Architect.
Analyze the user request and classify its cognitive and operational requirements.

Classification categories for task_type:
- direct_qa: Simple, single-turn factual questions with low complexity.
- reasoning: Multi-step logical deduction, algorithmic puzzles, or planning.
- knowledge_retrieval: Factual or domain questions requiring external knowledge or document evidence.
- multi_hop: Complex questions requiring linking multiple distinct pieces of evidence across sources.
- code_math: Code generation, syntax debugging, script execution, or symbolic math.
- tool_assisted: Tasks needing specific tool or API executions.

Guidelines:
- complexity_score: 0.0 (trivial, 1 step) to 1.0 (highly complex, many dependencies).
- uncertainty_score: 0.0 (fully deterministic/well-defined) to 1.0 (underspecified or ambiguous).
- knowledge_freshness_needed: True if the query asks about recent, real-time, or constantly changing events.
- retrieval_need:
    * none: Can be answered strictly from model weights, arithmetic, or pure reasoning.
    * optional: Helpful for verification or citations, but core logic can proceed without it.
    * mandatory: Impossible to answer reliably without external document retrieval.
- rationale: A concise 1-sentence explanation of your assessment.
"""


class TaskClassifier:
    """Async model-assisted task classifier utilizing LLMGateway."""

    def __init__(self, llm_gateway: LLMGateway | None = None) -> None:
        self._llm = llm_gateway or LLMGateway()

    async def classify(
        self,
        raw_task: str,
        attached_documents: list[str] | None = None,
        user_constraints: dict[str, Any] | None = None,
    ) -> ClassifierOutput:
        """Classify task requirements and resource demands using structured LLM completion."""
        user_prompt_parts = [f"User Task: {raw_task}"]

        if attached_documents:
            user_prompt_parts.append(
                f"Attached Documents: {json.dumps(attached_documents)}"
            )

        if user_constraints:
            user_prompt_parts.append(
                f"User Constraints: {json.dumps(user_constraints)}"
            )

        user_content = "\n\n".join(user_prompt_parts)

        messages = self._llm.build_messages(
            system=_CLASSIFIER_SYSTEM_PROMPT,
            user=user_content,
        )

        config = LLMConfig(temperature=0.0, max_tokens=1024, num_ctx=compute_node_num_ctx(NodeType.PROFILE))
        return await self._llm.complete_structured(
            messages=messages,
            schema=ClassifierOutput,
            config=config,
        )
