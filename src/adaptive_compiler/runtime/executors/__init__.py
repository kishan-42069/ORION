"""Node executor registry for the Adaptive Reasoning Compiler.

Maps each NodeType to its async executor function and provides
a single dispatch entrypoint used by the AsyncExecutionEngine.
"""

from __future__ import annotations

from adaptive_compiler.domain.enums import NodeType
from adaptive_compiler.domain.models import ExecutionNode
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors.base import (
    ExecutorServices,
    NodeExecutorProtocol,
    NodeResult,
)
from adaptive_compiler.runtime.executors.compare import execute_compare
from adaptive_compiler.runtime.executors.critique import execute_critique
from adaptive_compiler.runtime.executors.decompose import execute_decompose
from adaptive_compiler.runtime.executors.profile import execute_profile
from adaptive_compiler.runtime.executors.query_rewrite import execute_query_rewrite
from adaptive_compiler.runtime.executors.replan import execute_replan
from adaptive_compiler.runtime.executors.rerank import execute_rerank
from adaptive_compiler.runtime.executors.retrieve import execute_retrieve
from adaptive_compiler.runtime.executors.solve import execute_solve
from adaptive_compiler.runtime.executors.synthesize import execute_synthesize
from adaptive_compiler.runtime.executors.verify import execute_verify

# Maps NodeType -> executor coroutine function
_REGISTRY: dict[NodeType, NodeExecutorProtocol] = {
    NodeType.PROFILE: execute_profile,
    NodeType.DECOMPOSE: execute_decompose,
    NodeType.QUERY_REWRITE: execute_query_rewrite,
    NodeType.RETRIEVE: execute_retrieve,
    NodeType.RERANK: execute_rerank,
    NodeType.SOLVE: execute_solve,
    NodeType.COMPARE: execute_compare,
    NodeType.VERIFY: execute_verify,
    NodeType.CRITIQUE: execute_critique,
    NodeType.SYNTHESIZE: execute_synthesize,
    NodeType.REPLAN: execute_replan,
}


async def dispatch(
    node: ExecutionNode,
    context: ExecutionContext,
    services: ExecutorServices,
) -> NodeResult:
    """Dispatch a node to its registered executor.

    Records token usage and node completion in the context.
    Raises ValueError for unknown NodeType.
    """
    executor = _REGISTRY.get(node.node_type)
    if executor is None:
        raise ValueError(
            f"No executor registered for NodeType '{node.node_type}'. "
            f"Registered types: {list(_REGISTRY.keys())}"
        )
    return await executor(node, context, services)


__all__ = [
    "ExecutorServices",
    "NodeResult",
    "dispatch",
]
