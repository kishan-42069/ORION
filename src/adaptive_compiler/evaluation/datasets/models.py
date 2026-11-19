from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from adaptive_compiler.domain.enums import TaskType
from adaptive_compiler.domain.rag_models import EvidenceChunk


class EvalTask(BaseModel):
    task_id: str
    query: str
    task_type: TaskType
    expected_answer: str
    gold_chunk_ids: list[str] = Field(default_factory=list)
    corpus: list[EvidenceChunk] = Field(default_factory=list)
    category: str  # 'factual', 'multi_hop', 'reasoning_math', 'adversarial'
    metadata: dict[str, Any] = Field(default_factory=dict)
