"""Unit tests for the custom DAG engine (runtime/graph.py)."""

import pytest

from adaptive_compiler.domain.enums import NodeStatus, NodeType
from adaptive_compiler.runtime.graph import (
    CycleError,
    DAG,
    InvalidTransitionError,
    NodeNotFoundError,
    make_node,
)


class TestDAGConstruction:
    def test_add_single_node(self) -> None:
        dag = DAG()
        node = make_node(NodeType.SOLVE)
        dag.add_node(node)
        assert dag.get_node(node.node_id).node_id == node.node_id

    def test_duplicate_node_rejected(self) -> None:
        dag = DAG()
        node = make_node(NodeType.SOLVE)
        dag.add_node(node)
        with pytest.raises(ValueError, match="already exists"):
            dag.add_node(node)

    def test_edge_to_unknown_node_raises(self) -> None:
        dag = DAG()
        node = make_node(NodeType.PROFILE)
        dag.add_node(node)
        with pytest.raises(NodeNotFoundError):
            dag.add_edge(node.node_id, "nonexistent-node-id")


class TestCycleDetection:
    def test_self_loop_raises_cycle_error(self) -> None:
        dag = DAG()
        a = make_node(NodeType.SOLVE)
        dag.add_node(a)
        with pytest.raises(CycleError):
            dag.add_edge(a.node_id, a.node_id)

    def test_two_node_cycle_raises_cycle_error(self) -> None:
        dag = DAG()
        a = make_node(NodeType.PROFILE)
        b = make_node(NodeType.SOLVE)
        dag.add_node(a)
        dag.add_node(b)
        dag.add_edge(a.node_id, b.node_id)
        with pytest.raises(CycleError):
            dag.add_edge(b.node_id, a.node_id)

    def test_transitive_cycle_raises_cycle_error(self) -> None:
        dag = DAG()
        a = make_node(NodeType.PROFILE)
        b = make_node(NodeType.SOLVE)
        c = make_node(NodeType.SYNTHESIZE)
        dag.add_node(a)
        dag.add_node(b)
        dag.add_node(c)
        dag.add_edge(a.node_id, b.node_id)
        dag.add_edge(b.node_id, c.node_id)
        with pytest.raises(CycleError):
            dag.add_edge(c.node_id, a.node_id)


class TestTopologicalOrdering:
    def test_linear_chain_order(self, linear_dag: DAG) -> None:
        order = linear_dag.get_topological_order()
        assert len(order) == 3
        for i, node_id in enumerate(order):
            node = linear_dag.get_node(node_id)
            for dep in node.dependencies:
                assert order.index(dep) < i

    def test_diamond_dag_order(self) -> None:
        """A -> B, A -> C, B -> D, C -> D (diamond)."""
        dag = DAG()
        a = make_node(NodeType.PROFILE)
        b = make_node(NodeType.SOLVE)
        c = make_node(NodeType.RETRIEVE)
        d = make_node(NodeType.SYNTHESIZE)
        for node in [a, b, c, d]:
            dag.add_node(node)
        dag.add_edge(a.node_id, b.node_id)
        dag.add_edge(a.node_id, c.node_id)
        dag.add_edge(b.node_id, d.node_id)
        dag.add_edge(c.node_id, d.node_id)

        order = dag.get_topological_order()
        assert order.index(a.node_id) < order.index(b.node_id)
        assert order.index(a.node_id) < order.index(c.node_id)
        assert order.index(b.node_id) < order.index(d.node_id)
        assert order.index(c.node_id) < order.index(d.node_id)

    def test_independent_nodes_in_same_batch(self) -> None:
        """Two root nodes with no dependencies should be in the first batch."""
        dag = DAG()
        a = make_node(NodeType.PROFILE)
        b = make_node(NodeType.SOLVE)
        dag.add_node(a)
        dag.add_node(b)

        batches = dag.get_independent_batches()
        assert len(batches) == 1
        assert set(batches[0]) == {a.node_id, b.node_id}

    def test_linear_dag_batches_are_sequential(self, linear_dag: DAG) -> None:
        batches = linear_dag.get_independent_batches()
        assert len(batches) == 3
        for batch in batches:
            assert len(batch) == 1


class TestNodeStatusMachine:
    def test_update_status_pending_to_running(self) -> None:
        dag = DAG()
        node = make_node(NodeType.SOLVE)
        dag.add_node(node)
        dag.update_node_status(node.node_id, NodeStatus.RUNNING)
        assert dag.get_node(node.node_id).status == NodeStatus.RUNNING

    def test_invalid_transition_raises(self) -> None:
        dag = DAG()
        node = make_node(NodeType.SOLVE)
        dag.add_node(node)
        with pytest.raises(InvalidTransitionError):
            dag.update_node_status(node.node_id, NodeStatus.COMPLETED)

    def test_update_status_unknown_node_raises(self) -> None:
        dag = DAG()
        with pytest.raises(NodeNotFoundError):
            dag.update_node_status("does-not-exist", NodeStatus.RUNNING)

    def test_set_node_output(self) -> None:
        dag = DAG()
        node = make_node(NodeType.SOLVE)
        dag.add_node(node)
        dag.update_node_status(node.node_id, NodeStatus.RUNNING)
        dag.set_node_output(node.node_id, {"answer": "42"}, duration_seconds=1.5)
        updated = dag.get_node(node.node_id)
        assert updated.output_payload == {"answer": "42"}
        assert updated.duration_seconds == 1.5

    def test_is_complete_false_when_pending(self, linear_dag: DAG) -> None:
        assert not linear_dag.is_complete()

    def test_is_complete_true_when_all_terminal(self) -> None:
        dag = DAG()
        node = make_node(NodeType.SOLVE)
        dag.add_node(node)
        dag.update_node_status(node.node_id, NodeStatus.RUNNING)
        dag.update_node_status(node.node_id, NodeStatus.COMPLETED)
        assert dag.is_complete()


class TestReadyNodes:
    def test_root_node_is_immediately_ready(self) -> None:
        dag = DAG()
        node = make_node(NodeType.PROFILE)
        dag.add_node(node)
        ready = list(dag.ready_nodes())
        assert node.node_id in ready

    def test_dependent_node_not_ready_until_dep_complete(self, linear_dag: DAG) -> None:
        nodes = linear_dag.all_nodes()
        root = nodes[0]
        linear_dag.update_node_status(root.node_id, NodeStatus.RUNNING)
        linear_dag.update_node_status(root.node_id, NodeStatus.COMPLETED)
        ready = list(linear_dag.ready_nodes())
        assert root.node_id not in ready
        assert len(ready) == 1


class TestSerialization:
    def test_round_trip_to_from_model(self, linear_dag: DAG) -> None:
        model = linear_dag.to_model()
        restored = DAG.from_model(model)
        assert set(n.node_id for n in restored.all_nodes()) == set(
            n.node_id for n in linear_dag.all_nodes()
        )

    def test_serialized_model_contains_all_nodes(self, linear_dag: DAG) -> None:
        model = linear_dag.to_model()
        assert len(model.nodes) == 3

    def test_cycle_in_serialized_model_raises(self) -> None:
        from adaptive_compiler.domain.models import ExecutionGraphModel

        node_a = make_node(NodeType.PROFILE)
        node_b = make_node(NodeType.SOLVE)
        model = ExecutionGraphModel(
            nodes={node_a.node_id: node_a, node_b.node_id: node_b},
            adjacency={
                node_a.node_id: {node_b.node_id},
                node_b.node_id: {node_a.node_id},
            },
        )
        with pytest.raises(CycleError):
            DAG.from_model(model)


class TestMermaidExport:
    def test_mermaid_starts_with_graph_td(self, linear_dag: DAG) -> None:
        output = linear_dag.to_mermaid()
        assert output.startswith("graph TD")

    def test_mermaid_contains_all_node_types(self, linear_dag: DAG) -> None:
        output = linear_dag.to_mermaid()
        assert "PROFILE" in output
        assert "SOLVE" in output
        assert "SYNTHESIZE" in output

    def test_mermaid_contains_edges(self, linear_dag: DAG) -> None:
        output = linear_dag.to_mermaid()
        assert "-->" in output
