"""Unit tests for the Reasoning Compiler (strategies + routing)."""

from __future__ import annotations

import pytest

from adaptive_compiler.domain.enums import (
    NodeStatus,
    NodeType,
    RetrievalNeed,
    TaskType,
)
from adaptive_compiler.domain.models import Budget, TaskProfile
from adaptive_compiler.compiler.compiler import ReasoningCompiler, _route
from adaptive_compiler.compiler.strategies import (
    build_adaptive_rag_path,
    build_direct_path,
    build_hybrid_decomposed_path,
    build_reasoning_chain_path,
)
from adaptive_compiler.runtime.graph import DAG


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_profile(
    task_type: TaskType,
    complexity: float = 0.3,
    retrieval_need: RetrievalNeed = RetrievalNeed.NONE,
    max_tokens: int = 4096,
    max_llm_calls: int = 4,
    max_retrieval_rounds: int = 2,
    timeout_seconds: float = 60.0,
) -> TaskProfile:
    return TaskProfile(
        raw_task="test task",
        task_type=task_type,
        complexity_score=complexity,
        uncertainty_score=0.2,
        retrieval_need=retrieval_need,
        budget_allocation=Budget(
            max_tokens=max_tokens,
            max_llm_calls=max_llm_calls,
            max_retrieval_rounds=max_retrieval_rounds,
            timeout_seconds=timeout_seconds,
        ),
    )


def _node_types(dag: DAG) -> set[NodeType]:
    return {n.node_type for n in dag.all_nodes()}


def _assert_valid_dag(dag: DAG) -> None:
    """Assert the DAG has no cycles, all nodes are PENDING, and all budgets are populated."""
    # Trigger topological sort - will raise CycleError if cycles exist
    order = dag.get_topological_order()
    assert len(order) == len(dag.all_nodes()), "Topological order must include every node"

    for node in dag.all_nodes():
        assert node.status == NodeStatus.PENDING, f"Node {node.node_id} should start as PENDING"
        assert node.budget.max_tokens > 0, f"Node {node.node_id} has zero token budget"
        assert node.budget.timeout_seconds > 0, f"Node {node.node_id} has zero timeout"


# ---------------------------------------------------------------------------
# Strategy 1: Direct Path
# ---------------------------------------------------------------------------

class TestDirectPath:
    def test_produces_valid_dag(self) -> None:
        profile = _make_profile(TaskType.DIRECT_QA, complexity=0.1)
        dag = build_direct_path(profile)
        _assert_valid_dag(dag)

    def test_contains_required_node_types(self) -> None:
        profile = _make_profile(TaskType.DIRECT_QA)
        dag = build_direct_path(profile)
        types = _node_types(dag)
        assert types == {NodeType.SOLVE}
        assert NodeType.CRITIQUE not in types
        assert NodeType.VERIFY not in types
        assert NodeType.SYNTHESIZE not in types

    def test_node_count(self) -> None:
        profile = _make_profile(TaskType.DIRECT_QA)
        dag = build_direct_path(profile)
        assert len(dag.all_nodes()) == 1
        assert dag.all_nodes()[0].input_payload.get("direct") is True

    def test_linear_execution_batches(self) -> None:
        profile = _make_profile(TaskType.DIRECT_QA)
        dag = build_direct_path(profile)
        batches = dag.get_independent_batches()
        assert len(batches) == 1
        assert len(batches[0]) == 1

    def test_no_retrieval_budget(self) -> None:
        profile = _make_profile(TaskType.DIRECT_QA)
        dag = build_direct_path(profile)
        for node in dag.all_nodes():
            assert node.budget.max_retrieval_rounds == 0


# ---------------------------------------------------------------------------
# Strategy 2: Reasoning Chain Path
# ---------------------------------------------------------------------------

class TestReasoningChainPath:
    def test_produces_valid_dag(self) -> None:
        profile = _make_profile(TaskType.REASONING, complexity=0.7)
        dag = build_reasoning_chain_path(profile)
        _assert_valid_dag(dag)

    def test_contains_required_node_types(self) -> None:
        profile = _make_profile(TaskType.REASONING)
        dag = build_reasoning_chain_path(profile)
        types = _node_types(dag)
        assert NodeType.DECOMPOSE in types
        assert NodeType.SOLVE in types
        assert NodeType.COMPARE in types
        assert NodeType.VERIFY in types
        assert NodeType.SYNTHESIZE in types

    def test_parallel_solve_nodes(self) -> None:
        profile = _make_profile(TaskType.REASONING)
        dag = build_reasoning_chain_path(profile)
        batches = dag.get_independent_batches()
        # Find the batch containing SOLVE nodes - should have 2 (parallel subtasks)
        solve_batch_found = any(
            len([nid for nid in batch if dag.get_node(nid).node_type == NodeType.SOLVE]) == 2
            for batch in batches
        )
        assert solve_batch_found, "SOLVE subtask nodes must be in the same parallel batch"

    def test_no_retrieval_rounds(self) -> None:
        profile = _make_profile(TaskType.REASONING)
        dag = build_reasoning_chain_path(profile)
        for node in dag.all_nodes():
            assert node.budget.max_retrieval_rounds == 0


# ---------------------------------------------------------------------------
# Strategy 3: Adaptive RAG Path
# ---------------------------------------------------------------------------

class TestAdaptiveRAGPath:
    def test_produces_valid_dag(self) -> None:
        profile = _make_profile(TaskType.KNOWLEDGE_RETRIEVAL, retrieval_need=RetrievalNeed.MANDATORY)
        dag = build_adaptive_rag_path(profile)
        _assert_valid_dag(dag)

    def test_contains_required_node_types(self) -> None:
        profile = _make_profile(TaskType.KNOWLEDGE_RETRIEVAL, retrieval_need=RetrievalNeed.MANDATORY)
        dag = build_adaptive_rag_path(profile)
        types = _node_types(dag)
        assert NodeType.QUERY_REWRITE in types
        assert NodeType.RETRIEVE in types
        assert NodeType.RERANK in types
        assert NodeType.VERIFY in types
        assert NodeType.SYNTHESIZE in types
        assert NodeType.CRITIQUE in types

    def test_retrieve_node_has_retrieval_rounds(self) -> None:
        profile = _make_profile(TaskType.KNOWLEDGE_RETRIEVAL, retrieval_need=RetrievalNeed.MANDATORY, max_retrieval_rounds=3)
        dag = build_adaptive_rag_path(profile)
        retrieve_nodes = [n for n in dag.all_nodes() if n.node_type == NodeType.RETRIEVE]
        assert len(retrieve_nodes) == 1
        assert retrieve_nodes[0].budget.max_retrieval_rounds >= 1

    def test_node_count(self) -> None:
        profile = _make_profile(TaskType.KNOWLEDGE_RETRIEVAL, retrieval_need=RetrievalNeed.MANDATORY)
        dag = build_adaptive_rag_path(profile)
        assert len(dag.all_nodes()) == 7


# ---------------------------------------------------------------------------
# Strategy 4: Hybrid Decomposed Path
# ---------------------------------------------------------------------------

class TestHybridDecomposedPath:
    def test_produces_valid_dag(self) -> None:
        profile = _make_profile(TaskType.MULTI_HOP, complexity=0.8, retrieval_need=RetrievalNeed.MANDATORY)
        dag = build_hybrid_decomposed_path(profile)
        _assert_valid_dag(dag)

    def test_contains_required_node_types(self) -> None:
        profile = _make_profile(TaskType.MULTI_HOP, retrieval_need=RetrievalNeed.MANDATORY)
        dag = build_hybrid_decomposed_path(profile)
        types = _node_types(dag)
        assert NodeType.DECOMPOSE in types
        assert NodeType.QUERY_REWRITE in types
        assert NodeType.RETRIEVE in types
        assert NodeType.SOLVE in types
        assert NodeType.SYNTHESIZE in types

    def test_parallel_branches_after_decompose(self) -> None:
        profile = _make_profile(TaskType.MULTI_HOP, retrieval_need=RetrievalNeed.MANDATORY)
        dag = build_hybrid_decomposed_path(profile)
        batches = dag.get_independent_batches()
        # After DECOMPOSE, QUERY_REWRITE and SOLVE should be in the same parallel batch
        parallel_batch = None
        for batch in batches:
            types_in_batch = {dag.get_node(nid).node_type for nid in batch}
            if NodeType.QUERY_REWRITE in types_in_batch and NodeType.SOLVE in types_in_batch:
                parallel_batch = batch
                break
        assert parallel_batch is not None, "QUERY_REWRITE and SOLVE must run in parallel"

    def test_synthesize_converges_both_branches(self) -> None:
        profile = _make_profile(TaskType.MULTI_HOP, retrieval_need=RetrievalNeed.MANDATORY)
        dag = build_hybrid_decomposed_path(profile)
        synth_nodes = [n for n in dag.all_nodes() if n.node_type == NodeType.SYNTHESIZE]
        assert len(synth_nodes) == 1
        # SYNTHESIZE must depend on at least 2 upstream nodes (convergence)
        assert len(synth_nodes[0].dependencies) >= 2


# ---------------------------------------------------------------------------
# Compiler Routing Logic
# ---------------------------------------------------------------------------

class TestReasoningCompilerRouting:
    def test_direct_qa_routes_to_direct_path(self) -> None:
        profile = _make_profile(TaskType.DIRECT_QA, complexity=0.1, retrieval_need=RetrievalNeed.NONE)
        dag = _route(profile)
        types = _node_types(dag)
        assert NodeType.DECOMPOSE not in types
        assert NodeType.RETRIEVE not in types
        assert NodeType.SOLVE in types

    def test_reasoning_routes_to_reasoning_chain(self) -> None:
        profile = _make_profile(TaskType.REASONING, complexity=0.7, retrieval_need=RetrievalNeed.NONE)
        dag = _route(profile)
        types = _node_types(dag)
        assert NodeType.DECOMPOSE in types

    def test_code_math_routes_to_reasoning_chain(self) -> None:
        profile = _make_profile(TaskType.CODE_MATH, complexity=0.5, retrieval_need=RetrievalNeed.NONE)
        dag = _route(profile)
        types = _node_types(dag)
        assert NodeType.DECOMPOSE in types

    def test_knowledge_retrieval_routes_to_rag(self) -> None:
        profile = _make_profile(TaskType.KNOWLEDGE_RETRIEVAL, retrieval_need=RetrievalNeed.MANDATORY)
        dag = _route(profile)
        types = _node_types(dag)
        assert NodeType.RETRIEVE in types
        assert NodeType.RERANK in types

    def test_mandatory_retrieval_always_routes_to_rag(self) -> None:
        # Even a DIRECT_QA with MANDATORY retrieval should go to RAG path
        profile = _make_profile(TaskType.DIRECT_QA, complexity=0.1, retrieval_need=RetrievalNeed.MANDATORY)
        dag = _route(profile)
        types = _node_types(dag)
        assert NodeType.RETRIEVE in types

    def test_multi_hop_routes_to_hybrid(self) -> None:
        profile = _make_profile(TaskType.MULTI_HOP, complexity=0.8, retrieval_need=RetrievalNeed.MANDATORY)
        dag = _route(profile)
        types = _node_types(dag)
        assert NodeType.DECOMPOSE in types
        assert NodeType.RETRIEVE in types
        assert NodeType.SOLVE in types

    def test_compiler_class_matches_route_function(self) -> None:
        compiler = ReasoningCompiler()
        profile = _make_profile(TaskType.MULTI_HOP, complexity=0.8, retrieval_need=RetrievalNeed.MANDATORY)
        dag_from_compiler = compiler.compile(profile)
        dag_from_route = _route(profile)
        # Both should produce the same topology (same node types)
        assert _node_types(dag_from_compiler) == _node_types(dag_from_route)

    def test_all_compiled_dags_are_acyclic(self) -> None:
        profiles = [
            _make_profile(TaskType.DIRECT_QA, 0.1, RetrievalNeed.NONE),
            _make_profile(TaskType.REASONING, 0.7, RetrievalNeed.NONE),
            _make_profile(TaskType.CODE_MATH, 0.5, RetrievalNeed.NONE),
            _make_profile(TaskType.KNOWLEDGE_RETRIEVAL, 0.6, RetrievalNeed.MANDATORY),
            _make_profile(TaskType.MULTI_HOP, 0.8, RetrievalNeed.MANDATORY),
            _make_profile(TaskType.TOOL_ASSISTED, 0.7, RetrievalNeed.OPTIONAL),
        ]
        compiler = ReasoningCompiler()
        for profile in profiles:
            dag = compiler.compile(profile)
            _assert_valid_dag(dag)

    def test_direct_route_metadata_overrides_to_single_solve(self) -> None:
        profile = _make_profile(TaskType.CODE_MATH, complexity=0.1, retrieval_need=RetrievalNeed.NONE)
        profile = profile.model_copy(update={"metadata": {"route": "DIRECT"}})
        dag = _route(profile)
        assert _node_types(dag) == {NodeType.SOLVE}

    def test_reasoning_fast_route_compiles_two_node_graph(self) -> None:
        profile = _make_profile(TaskType.REASONING, complexity=0.45, retrieval_need=RetrievalNeed.NONE)
        profile = profile.model_copy(update={"metadata": {"route": "REASONING_FAST"}})
        dag = _route(profile)
        nodes = dag.all_nodes()
        assert len(nodes) == 2
        assert _node_types(dag) == {NodeType.SOLVE, NodeType.VERIFY}
        verify_node = next(n for n in nodes if n.node_type == NodeType.VERIFY)
        assert verify_node.input_payload.get("deterministic_only") is True
        assert verify_node.input_payload.get("max_retries") == 1

    def test_rag_fast_route_compiles_four_node_graph(self) -> None:
        profile = _make_profile(TaskType.KNOWLEDGE_RETRIEVAL, complexity=0.5, retrieval_need=RetrievalNeed.MANDATORY)
        profile = profile.model_copy(update={"metadata": {"route": "RAG_FAST"}})
        dag = _route(profile)
        nodes = dag.all_nodes()
        assert len(nodes) == 4
        assert _node_types(dag) == {
            NodeType.QUERY_REWRITE,
            NodeType.RETRIEVE,
            NodeType.VERIFY,
            NodeType.SYNTHESIZE,
        }

    def test_hybrid_decomposed_respects_high_timeout_budget(self) -> None:
        profile = _make_profile(
            TaskType.MULTI_HOP,
            complexity=0.8,
            retrieval_need=RetrievalNeed.MANDATORY,
            timeout_seconds=180.0,
        )
        dag = _route(profile)
        for node in dag.all_nodes():
            assert node.budget.timeout_seconds == 180.0
