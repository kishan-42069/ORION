"""Core domain models for the Adaptive Reasoning Compiler."""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, Field, field_validator

from adaptive_compiler.domain.enums import (
    NodeStatus,
    NodeType,
    RetrievalNeed,
    TaskType,
)


class Budget(BaseModel):
    """Resource constraints allocated to a task or individual node."""

    max_tokens: int = Field(gt=0)
    max_llm_calls: int = Field(gt=0)
    max_retrieval_rounds: int = Field(ge=0)
    timeout_seconds: float = Field(gt=0.0)


class TaskProfile(BaseModel):
    """Classification and resource allocation produced by the Task Profiler."""

    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    raw_task: str = Field(min_length=1)
    task_type: TaskType
    complexity_score: float = Field(ge=0.0, le=1.0)
    uncertainty_score: float = Field(ge=0.0, le=1.0)
    knowledge_freshness_needed: bool = False
    retrieval_need: RetrievalNeed
    budget_allocation: Budget
    metadata: dict[str, Any] = Field(default_factory=dict)


# Valid node state machine transitions.
_VALID_TRANSITIONS: dict[NodeStatus, set[NodeStatus]] = {
    NodeStatus.PENDING: {NodeStatus.RUNNING, NodeStatus.SKIPPED},
    NodeStatus.RUNNING: {NodeStatus.COMPLETED, NodeStatus.FAILED},
    NodeStatus.COMPLETED: set(),
    NodeStatus.FAILED: set(),
    NodeStatus.SKIPPED: set(),
}


class ExecutionNode(BaseModel):
    """A single computation unit within an ExecutionGraph."""

    node_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    node_type: NodeType
    dependencies: set[str] = Field(default_factory=set)
    status: NodeStatus = NodeStatus.PENDING
    budget: Budget
    input_payload: dict[str, Any] = Field(default_factory=dict)
    output_payload: dict[str, Any] | None = None
    error: str | None = None
    duration_seconds: float | None = None
    token_usage: dict[str, int] = Field(default_factory=dict)

    def transition(self, new_status: NodeStatus) -> ExecutionNode:
        """Return a new node with the updated status after validating the transition."""
        allowed = _VALID_TRANSITIONS[self.status]
        if new_status not in allowed:
            raise ValueError(
                f"Invalid status transition: {self.status} -> {new_status}. "
                f"Allowed: {allowed}"
            )
        return self.model_copy(update={"status": new_status})


class NodeRecord(BaseModel):
    """Immutable record of a single node execution run, stored in the trace."""

    node_id: str
    node_type: NodeType
    status: NodeStatus
    duration_seconds: float | None = None
    token_usage: dict[str, int] = Field(default_factory=dict)
    error: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ExecutionGraphModel(BaseModel):
    """Serializable snapshot of an ExecutionGraph's nodes and dependency edges."""

    nodes: dict[str, ExecutionNode]
    # Maps node_id -> set of node_ids that it depends on
    adjacency: dict[str, set[str]] = Field(default_factory=dict)


class ExecutionTrace(BaseModel):
    """Immutable end-to-end execution record for reproducibility and benchmarking."""

    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task_id: str
    profile: TaskProfile
    graph_snapshot: ExecutionGraphModel
    node_records: list[NodeRecord] = Field(default_factory=list)
    total_prompt_tokens: int = Field(ge=0, default=0)
    total_completion_tokens: int = Field(ge=0, default=0)
    total_tokens: int = Field(ge=0, default=0)
    total_llm_calls: int = Field(ge=0, default=0)
    total_retrieval_rounds: int = Field(ge=0, default=0)
    total_duration_seconds: float = Field(ge=0.0, default=0.0)
    replan_count: int = Field(ge=0, default=0)
    success: bool = False

    @field_validator("total_tokens", "total_llm_calls", "total_retrieval_rounds")
    @classmethod
    def validate_non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("Counts must be non-negative.")
        return v
