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


_CLASSIFIER_SYSTEM_PROMPT = (
    "Classify task_type (direct_qa|reasoning|knowledge_retrieval|multi_hop|code_math|tool_assisted), "
    "complexity_score (0-1), uncertainty_score (0-1), knowledge_freshness_needed (bool), "
    "retrieval_need (none|optional|mandatory), and a 1-sentence rationale."
)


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
