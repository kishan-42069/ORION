"""Shared test fixtures for the adaptive_compiler test suite."""

import pytest

from adaptive_compiler.domain.enums import NodeType, RetrievalNeed, TaskType
from adaptive_compiler.domain.models import Budget, ExecutionNode, TaskProfile
from adaptive_compiler.runtime.graph import DAG, make_node


@pytest.fixture()
def default_budget() -> Budget:
    return Budget(
        max_tokens=2048,
        max_llm_calls=5,
        max_retrieval_rounds=3,
        timeout_seconds=60.0,
    )


@pytest.fixture()
def simple_profile(default_budget: Budget) -> TaskProfile:
    return TaskProfile(
        raw_task="What is the capital of France?",
        task_type=TaskType.DIRECT_QA,
        complexity_score=0.1,
        uncertainty_score=0.05,
        retrieval_need=RetrievalNeed.NONE,
        budget_allocation=default_budget,
    )


@pytest.fixture()
def linear_dag() -> DAG:
    """A -> B -> C linear chain."""
    dag = DAG()
    a = make_node(NodeType.PROFILE)
    b = make_node(NodeType.SOLVE)
    c = make_node(NodeType.SYNTHESIZE)
    dag.add_node(a)
    dag.add_node(b)
    dag.add_node(c)
    dag.add_edge(a.node_id, b.node_id)
    dag.add_edge(b.node_id, c.node_id)
    return dag
