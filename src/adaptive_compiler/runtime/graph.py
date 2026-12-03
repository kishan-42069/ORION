"""Custom Directed Acyclic Graph engine for the Adaptive Reasoning Compiler.

Uses Python standard-library graphlib.TopologicalSorter as the scheduling
backbone. No external orchestration framework is used.
"""

from __future__ import annotations

import graphlib
from collections.abc import Iterator

from adaptive_compiler.domain.enums import NodeStatus, NodeType
from adaptive_compiler.domain.models import Budget, ExecutionGraphModel, ExecutionNode


class CycleError(Exception):
    """Raised when adding an edge would create a cycle in the DAG."""


class NodeNotFoundError(KeyError):
    """Raised when referencing a node_id that does not exist in the graph."""


class InvalidTransitionError(ValueError):
    """Raised when an invalid node status transition is attempted."""


class DAG:
    """Zero-external-framework Directed Acyclic Graph for task execution.

    Nodes represent computation units; edges encode dependencies (A -> B means
    B depends on A, so A must complete before B runs).
    """

    def __init__(self) -> None:
        # node_id -> ExecutionNode
        self._nodes: dict[str, ExecutionNode] = {}
        # node_id -> set of node_ids it *depends on* (predecessors)
        self._dependencies: dict[str, set[str]] = {}

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def add_node(self, node: ExecutionNode) -> None:
        """Register a node in the graph."""
        if node.node_id in self._nodes:
            raise ValueError(f"Node '{node.node_id}' already exists in the graph.")
        self._nodes[node.node_id] = node
        self._dependencies[node.node_id] = set(node.dependencies)

    def add_edge(self, from_node_id: str, to_node_id: str) -> None:
        """Declare that to_node_id depends on from_node_id.

        Raises CycleError if the edge would introduce a cycle.
        """
        self._require_node(from_node_id)
        self._require_node(to_node_id)

        self._dependencies[to_node_id].add(from_node_id)
        self._nodes[to_node_id] = self._nodes[to_node_id].model_copy(
            update={"dependencies": set(self._dependencies[to_node_id])}
        )
        self._check_for_cycles()

    # ------------------------------------------------------------------
    # Scheduling
    # ------------------------------------------------------------------

    def get_topological_order(self) -> list[str]:
        """Return a valid linear topological ordering of all node IDs."""
        sorter = graphlib.TopologicalSorter(self._dependencies)
        try:
            return list(sorter.static_order())
        except graphlib.CycleError as exc:
            raise CycleError(f"Cycle detected in DAG: {exc}") from exc

    def get_independent_batches(self) -> list[list[str]]:
        """Return nodes grouped into execution tiers for parallel scheduling.

        All nodes in a tier have no dependency on any other node in the same
        tier, so they can safely run concurrently.
        """
        sorter = graphlib.TopologicalSorter(self._dependencies)
        try:
            sorter.prepare()
        except graphlib.CycleError as exc:
            raise CycleError(f"Cycle detected in DAG: {exc}") from exc

        batches: list[list[str]] = []
        while sorter.is_active():
            ready = list(sorter.get_ready())
            if not ready:
                break
            batches.append(ready)
            for node_id in ready:
                sorter.done(node_id)
        return batches

    def ready_nodes(self) -> Iterator[str]:
        """Yield node IDs whose dependencies are all COMPLETED and are still PENDING."""
        for node_id, node in self._nodes.items():
            if node.status != NodeStatus.PENDING:
                continue
            deps_done = all(
                self._nodes[dep].status == NodeStatus.COMPLETED
                for dep in self._dependencies[node_id]
                if dep in self._nodes
            )
            if deps_done:
                yield node_id

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def update_node_status(self, node_id: str, new_status: NodeStatus) -> None:
        """Transition a node to a new status, enforcing the state machine."""
        self._require_node(node_id)
        try:
            self._nodes[node_id] = self._nodes[node_id].transition(new_status)
        except ValueError as exc:
            raise InvalidTransitionError(str(exc)) from exc

    def set_node_output(
        self,
        node_id: str,
        output_payload: dict[str, object],
        duration_seconds: float | None = None,
        token_usage: dict[str, int] | None = None,
    ) -> None:
        """Persist the output payload and execution metadata on a completed node."""
        self._require_node(node_id)
        self._nodes[node_id] = self._nodes[node_id].model_copy(
            update={
                "output_payload": output_payload,
                "duration_seconds": duration_seconds,
                "token_usage": token_usage or {},
            }
        )

    def set_node_error(self, node_id: str, error: str) -> None:
        """Record an error message on a failed node."""
        self._require_node(node_id)
        self._nodes[node_id] = self._nodes[node_id].model_copy(
            update={"error": error}
        )

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def get_node(self, node_id: str) -> ExecutionNode:
        """Return the ExecutionNode for the given node_id."""
        self._require_node(node_id)
        return self._nodes[node_id]

    def all_nodes(self) -> list[ExecutionNode]:
        """Return all nodes in insertion order."""
        return list(self._nodes.values())

    @property
    def nodes(self) -> dict[str, ExecutionNode]:
        """Return a snapshot of all nodes keyed by node_id."""
        return dict(self._nodes)

    def has_node(self, node_id: str) -> bool:
        """Return True if a node with the given ID exists in the DAG."""
        return node_id in self._nodes

    def force_reset_to_pending(self, node_id: str) -> None:
        """Force a node back to PENDING regardless of its current status.

        Used exclusively by the selective replanner to re-queue failed or
        skipped nodes for re-execution without re-creating them.
        """
        self._require_node(node_id)
        self._nodes[node_id] = self._nodes[node_id].model_copy(
            update={"status": NodeStatus.PENDING}
        )

    def is_complete(self) -> bool:
        """Return True if every node has reached a terminal status."""
        terminal = {NodeStatus.COMPLETED, NodeStatus.FAILED, NodeStatus.SKIPPED}
        return all(n.status in terminal for n in self._nodes.values())

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_model(self) -> ExecutionGraphModel:
        """Export the graph to a serialisable Pydantic model."""
        return ExecutionGraphModel(
            nodes=dict(self._nodes),
            adjacency={k: set(v) for k, v in self._dependencies.items()},
        )

    @classmethod
    def from_model(cls, model: ExecutionGraphModel) -> DAG:
        """Reconstruct a DAG from a serialised ExecutionGraphModel."""
        dag: DAG = cls()
        for node in model.nodes.values():
            dag._nodes[node.node_id] = node
            dag._dependencies[node.node_id] = set(
                model.adjacency.get(node.node_id, set())
            )
        dag._check_for_cycles()
        return dag

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------

    def to_mermaid(self) -> str:
        """Export the graph as a Mermaid flowchart (top-down orientation)."""
        lines: list[str] = ["graph TD"]

        for node_id, node in self._nodes.items():
            safe_id = _mermaid_id(node_id)
            label = f"{node.node_type.upper()}\\n{node_id[:8]}"
            lines.append(f'    {safe_id}["{label}"]')

        for node_id, deps in self._dependencies.items():
            to_id = _mermaid_id(node_id)
            for dep in deps:
                from_id = _mermaid_id(dep)
                lines.append(f"    {from_id} --> {to_id}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_node(self, node_id: str) -> None:
        if node_id not in self._nodes:
            raise NodeNotFoundError(f"Node '{node_id}' not found in the graph.")

    def _check_for_cycles(self) -> None:
        """Run a full cycle check using TopologicalSorter; raises CycleError."""
        sorter = graphlib.TopologicalSorter(self._dependencies)
        try:
            sorter.prepare()
        except graphlib.CycleError as exc:
            raise CycleError(f"Adding this edge would create a cycle: {exc}") from exc


def _mermaid_id(node_id: str) -> str:
    """Convert a UUID node_id to a Mermaid-safe identifier (no hyphens)."""
    return "n" + node_id.replace("-", "")


def make_node(
    node_type: NodeType,
    budget_kwargs: dict[str, object] | None = None,
    input_payload: dict[str, object] | None = None,
) -> ExecutionNode:
    """Convenience factory for creating ExecutionNodes with default budgets."""
    defaults: dict[str, object] = {
        "max_tokens": 2048,
        "max_llm_calls": 5,
        "max_retrieval_rounds": 3,
        "timeout_seconds": 60.0,
    }
    if budget_kwargs:
        defaults.update(budget_kwargs)
    return ExecutionNode(
        node_type=node_type,
        budget=Budget(**defaults),  # type: ignore[arg-type]
        input_payload=dict(input_payload) if input_payload else {},
    )
