"""Selective subgraph replanner.

Invalidates the failed node and its transitive descendants, then injects
targeted repair nodes. Caps replanning at MAX_REPLANS cycles per task.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from adaptive_compiler.domain.enums import FailureClass, NodeType
from adaptive_compiler.domain.models import Budget, ExecutionNode
from adaptive_compiler.recovery.diagnostics import DiagnosticReport
from adaptive_compiler.runtime.graph import DAG

MAX_REPLANS: int = 2


@dataclass
class RepairSpec:
    """Describes the DAG surgery required to recover from a failure."""

    invalidate_node_ids: list[str]
    inject_nodes: list[ExecutionNode]
    inject_edges: list[tuple[str, str]]  # (from_node_id, to_node_id)
    replan_count: int


class SelectiveReplanner:
    """Modifies a DAG to recover from a diagnosed node failure."""

    @staticmethod
    def can_replan(replan_count: int) -> bool:
        """Return True if another replanning cycle is permitted."""
        return replan_count < MAX_REPLANS

    @staticmethod
    def get_subgraph_to_invalidate(dag: DAG, failed_node_id: str) -> set[str]:
        """Return the failed node plus all transitive downstream dependents."""
        nodes = dag.nodes
        visited: set[str] = {failed_node_id}
        queue = [failed_node_id]
        while queue:
            current = queue.pop()
            for nid, node in nodes.items():
                if current in node.dependencies and nid not in visited:
                    visited.add(nid)
                    queue.append(nid)
        return visited

    @staticmethod
    def _halved_budget(original: Budget) -> Budget:
        """Return a budget with halved token allowance for timeout recovery."""
        return Budget(
            max_tokens=max(1, original.max_tokens // 2),
            max_llm_calls=max(1, original.max_llm_calls // 2),
            max_retrieval_rounds=original.max_retrieval_rounds,
            timeout_seconds=max(5.0, original.timeout_seconds / 2),
        )

    @staticmethod
    def _default_budget() -> Budget:
        """Minimal budget for injected repair nodes."""
        return Budget(
            max_tokens=512,
            max_llm_calls=2,
            max_retrieval_rounds=1,
            timeout_seconds=30.0,
        )

    def build_repair_spec(
        self,
        dag: DAG,
        diagnostic: DiagnosticReport,
        replan_count: int,
    ) -> RepairSpec:
        """Build a RepairSpec describing which nodes to invalidate and inject."""
        invalidate = list(self.get_subgraph_to_invalidate(dag, diagnostic.node_id))
        nodes = dag.nodes
        failed_node = nodes.get(diagnostic.node_id)

        inject_nodes: list[ExecutionNode] = []
        inject_edges: list[tuple[str, str]] = []

        fc = diagnostic.failure_class

        if fc == FailureClass.EVIDENCE_MISSING:
            # Inject a QUERY_REWRITE node to reformulate the retrieval query.
            repair_id = f"repair_qrewrite_{uuid.uuid4().hex[:8]}"
            # Find a RETRIEVE node in the invalidated set to rewire.
            retrieve_id = next(
                (nid for nid in invalidate if nodes.get(nid) and
                 nodes[nid].node_type == NodeType.RETRIEVE),
                None,
            )
            repair_node = ExecutionNode(
                node_id=repair_id,
                node_type=NodeType.QUERY_REWRITE,
                dependencies=(
                    set()
                    if retrieve_id is None
                    else nodes[retrieve_id].dependencies - {diagnostic.node_id}
                ),
                budget=self._default_budget(),
                input_payload={"repair": True, "failure_class": str(fc)},
            )
            inject_nodes.append(repair_node)
            if retrieve_id:
                inject_edges.append((repair_id, retrieve_id))

        elif fc == FailureClass.SCHEMA_VIOLATION:
            # Inject a new SOLVE node with a schema-enforcement hint.
            repair_id = f"repair_solve_{uuid.uuid4().hex[:8]}"
            deps = list(failed_node.dependencies) if failed_node else []
            repair_node = ExecutionNode(
                node_id=repair_id,
                node_type=NodeType.SOLVE,
                dependencies=set(deps),
                budget=self._default_budget(),
                input_payload={"repair": True, "failure_class": str(fc),
                        "prompt_hint": "Respond with valid JSON matching the schema."},
            )
            inject_nodes.append(repair_node)
            # Wire repair node's output to any downstream nodes of the failed node.
            for nid in invalidate:
                if (
                    nid != diagnostic.node_id
                    and nodes.get(nid)
                    and diagnostic.node_id in nodes[nid].dependencies
                ):
                    inject_edges.append((repair_id, nid))

        elif fc == FailureClass.SYNTAX_ERROR:
            # Inject a new SOLVE node with a code-fixing prompt.
            repair_id = f"repair_solve_{uuid.uuid4().hex[:8]}"
            deps = list(failed_node.dependencies) if failed_node else []
            repair_node = ExecutionNode(
                node_id=repair_id,
                node_type=NodeType.SOLVE,
                dependencies=set(deps),
                budget=self._default_budget(),
                input_payload={"repair": True, "failure_class": str(fc),
                        "prompt_hint": (
                            "Fix the syntax error in the code"
                            " and return valid Python."
                        )},
            )
            inject_nodes.append(repair_node)
            for nid in invalidate:
                if (
                    nid != diagnostic.node_id
                    and nodes.get(nid)
                    and diagnostic.node_id in nodes[nid].dependencies
                ):
                    inject_edges.append((repair_id, nid))

        elif fc == FailureClass.LOGICAL_FALLACY:
            # Inject a CRITIQUE → SOLVE mini-chain.
            crit_id = f"repair_critique_{uuid.uuid4().hex[:8]}"
            solve_id = f"repair_solve_{uuid.uuid4().hex[:8]}"
            deps = list(failed_node.dependencies) if failed_node else []

            crit_node = ExecutionNode(
                node_id=crit_id,
                node_type=NodeType.CRITIQUE,
                dependencies=set(deps),
                budget=self._default_budget(),
                input_payload={"repair": True, "failure_class": str(fc)},
            )
            solve_node = ExecutionNode(
                node_id=solve_id,
                node_type=NodeType.SOLVE,
                dependencies={crit_id},
                budget=self._default_budget(),
                input_payload={"repair": True, "failure_class": str(fc),
                        "prompt_hint": (
                            "Address the logical issues"
                            " identified in the critique."
                        )},
            )
            inject_nodes.extend([crit_node, solve_node])
            inject_edges.append((crit_id, solve_id))

        elif fc == FailureClass.TIMEOUT:
            # Re-inject same node type with halved budget.
            repair_id = f"repair_timeout_{uuid.uuid4().hex[:8]}"
            orig_budget = failed_node.budget if failed_node else self._default_budget()
            orig_type = failed_node.node_type if failed_node else NodeType.SOLVE
            deps = list(failed_node.dependencies) if failed_node else []
            repair_node = ExecutionNode(
                node_id=repair_id,
                node_type=orig_type,
                dependencies=set(deps),
                budget=self._halved_budget(orig_budget),
                input_payload={"repair": True, "failure_class": str(fc)},
            )
            inject_nodes.append(repair_node)
            for nid in invalidate:
                if (
                    nid != diagnostic.node_id
                    and nodes.get(nid)
                    and diagnostic.node_id in nodes[nid].dependencies
                ):
                    inject_edges.append((repair_id, nid))

        else:
            # CONTRADICTORY_EVIDENCE or UNKNOWN — escalate via REPLAN placeholder.
            repair_id = f"repair_replan_{uuid.uuid4().hex[:8]}"
            deps = list(failed_node.dependencies) if failed_node else []
            repair_node = ExecutionNode(
                node_id=repair_id,
                node_type=NodeType.REPLAN,
                dependencies=set(deps),
                budget=self._default_budget(),
                input_payload={"repair": True, "failure_class": str(fc)},
            )
            inject_nodes.append(repair_node)

        return RepairSpec(
            invalidate_node_ids=invalidate,
            inject_nodes=inject_nodes,
            inject_edges=inject_edges,
            replan_count=replan_count + 1,
        )

    @staticmethod
    def apply(dag: DAG, spec: RepairSpec) -> DAG:
        """Apply a RepairSpec to the DAG in-place and return it.

        - Resets invalidated nodes to PENDING so the engine re-executes them.
        - Adds injected nodes and edges.
        - Does NOT touch COMPLETED nodes outside the invalidation set.
        """
        # Reset invalidated nodes to PENDING.
        for nid in spec.invalidate_node_ids:
            if dag.has_node(nid):
                dag.force_reset_to_pending(nid)

        # Inject new nodes.
        for node in spec.inject_nodes:
            dag.add_node(node)

        # Inject new edges.
        for from_id, to_id in spec.inject_edges:
            if dag.has_node(from_id) and dag.has_node(to_id):
                dag.add_edge(from_id, to_id)

        return dag
