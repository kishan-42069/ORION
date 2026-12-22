"""Base types for node executors.

Defines NodeResult (output of every executor) and the ExecutorServices
container that bundles all injectable dependencies in one place.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from adaptive_compiler.adapters.embeddings import EmbeddingAdapter
    from adaptive_compiler.adapters.llm import LLMGateway
    from adaptive_compiler.domain.models import ExecutionNode
    from adaptive_compiler.profiler.service import TaskProfiler
    from adaptive_compiler.rag.controller import RAGController
    from adaptive_compiler.rag.query_planner import QueryPlanner
    from adaptive_compiler.rag.rerank import Reranker
    from adaptive_compiler.runtime.context import ExecutionContext


@dataclass
class NodeResult:
    """Structured output of a single node execution."""

    output: dict[str, Any]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int | None = None
    trace_details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutorServices:
    """All injectable service dependencies for node executors.

    Pass a single instance of this to the engine; it forwards the
    relevant subset to each executor at dispatch time.
    """

    gateway: LLMGateway
    profiler: TaskProfiler | None = None
    query_planner: QueryPlanner | None = None
    rag_controller: RAGController | None = None
    reranker: Reranker | None = None
    embedder: EmbeddingAdapter | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class NodeExecutorProtocol(Protocol):
    """Protocol satisfied by every node executor function."""

    async def __call__(
        self,
        node: ExecutionNode,
        context: ExecutionContext,
        services: ExecutorServices,
    ) -> NodeResult: ...
